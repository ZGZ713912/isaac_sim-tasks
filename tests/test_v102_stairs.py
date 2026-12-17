"""Pure-CPU unit tests for V102 zero-scuff multi-step stair locomotion stack."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from wheeled_tasks.wheelbipe_port.distill import DaggerConfig, DaggerDistiller
from wheeled_tasks.wheelbipe_port.elevation_map import EgocentricElevationMap, ElevationMapConfig
from wheeled_tasks.wheelbipe_port.perceptive_curriculum import patch_mesh
from wheeled_tasks.wheelbipe_port.perceptive_networks import PerceptiveActorCritic, PerceptiveObsLayout
from wheeled_tasks.wheelbipe_port.perceptive_tof import (
    PerceptiveToFConfig, measure_noisy_ranges, realism_preset, register_tof_frame,
)
from wheeled_tasks.wheelbipe_port.stair_rewards import (
    StairRewardComputer, StairRewardConfig, StairStepSignals,
    body_roll_pitch_from_gravity, detect_riser_scuff,
)
from wheeled_tasks.wheelbipe_port.stair_terrain import (
    STAIRS_DOWN, STAIRS_UP, V102_TERRAIN_KINDS, StairShape, StairTerrainBank, build_stair_profile,
)


ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "contracts/wheelbipe_stair_v102.json").read_text())


def _ray_triangle_intersect(origin: np.ndarray, direction: np.ndarray,
                            v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> float:
    e1 = v1 - v0
    e2 = v2 - v0
    p = np.cross(direction, e2)
    det = float(np.dot(e1, p))
    if abs(det) < 1e-9:
        return math.inf
    inv_det = 1.0 / det
    tvec = origin - v0
    u = float(np.dot(tvec, p)) * inv_det
    if u < -1e-6 or u > 1.0 + 1e-6:
        return math.inf
    q = np.cross(tvec, e1)
    v = float(np.dot(direction, q)) * inv_det
    if v < -1e-6 or u + v > 1.0 + 1e-6:
        return math.inf
    t = float(np.dot(e2, q)) * inv_det
    return t if t > 0.0 else math.inf


def test_stair_terrain_bank_geometry_edges_and_raycaster_parity():
    bank = StairTerrainBank(SPEC, "cpu", seed=102)
    assert bank.kinds == V102_TERRAIN_KINDS
    assert len(bank.kinds) == 8
    # Highest level stairs reach ~22 cm per step (with +-6% jitter).
    hi_up = int(bank.lookup[STAIRS_UP, bank.levels - 1, 0])
    hi_dn = int(bank.lookup[STAIRS_DOWN, bank.levels - 1, 0])
    assert bank.patches[hi_up].difficulty == pytest.approx(0.22, abs=1e-4)
    assert bank.patches[hi_dn].difficulty == pytest.approx(0.22, abs=1e-4)
    assert 5 <= int(bank.edge_count[hi_up].item()) <= 8
    assert bank.mean_slope_rad[hi_up] > 0.35
    assert bank.mean_slope_rad[hi_dn] < -0.35

    # Verify step_index_at, next_edge, nearest_edge_distance, and signed edge targets.
    pids = torch.tensor([hi_up, hi_dn])
    ex0 = float(bank.edges_x[hi_up, 0].item())
    ex1 = float(bank.edges_x[hi_up, 1].item())
    wx = torch.tensor([[ex0 - 0.10, ex1 + 0.06], [ex0 + 0.05, ex1 + 0.10]], dtype=torch.float32)
    steps = bank.step_index_at(pids, wx, margin_m=0.02)
    assert steps[0].tolist() == [0, 2]
    assert steps[1, 0].item() >= 1
    nxt_x, nxt_rise, exists = bank.next_edge(pids, wx)
    assert exists.all()
    assert nxt_x[0, 0].item() == pytest.approx(ex0, abs=1e-5)
    assert nxt_rise[0, 0].item() > 0.15
    assert nxt_rise[1, 0].item() < -0.15
    targets = bank.query_edge_targets(pids, wx)
    assert targets[0, 2] > 0.1 and targets[1, 2] < -0.1 and targets[:, 3].all()

    # Verify analytic raycaster matches triangle mesh on both stairs_up and stairs_down.
    cfg = PerceptiveToFConfig(pitch_down_deg=0.0)
    rays = torch.from_numpy(cfg.rays()).reshape(-1, 3)
    lens = torch.tensor(cfg.position_m, dtype=torch.float32)
    for pid, z0 in ((hi_up, 0.0), (hi_dn, bank.patches[hi_dn].rise_m)):
        patch = bank.patches[pid]
        verts, faces = patch_mesh(patch, bank.width_m, include_floor=False)
        base_pos = torch.tensor([[-0.75, 0.02, z0 + 0.375]], dtype=torch.float32)
        base_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        analytic = bank.raycaster.cast_rays(
            torch.tensor([pid]), base_pos, base_quat, rays, lens, cfg.near_m, cfg.far_m
        )[0].numpy()
        orig_np = (base_pos[0] + lens).numpy()
        rays_np = rays.numpy()
        for r_idx in range(0, 64, 4):
            ref = math.inf
            for f in faces:
                hit = _ray_triangle_intersect(orig_np, rays_np[r_idx], verts[f[0]], verts[f[1]], verts[f[2]])
                if cfg.near_m <= hit <= cfg.far_m and hit < ref:
                    ref = hit
            if math.isfinite(ref):
                assert analytic[r_idx] == pytest.approx(ref, abs=1e-3), f"Mismatch on {patch.kind} ray {r_idx}"


def test_tof_realism_distance_edge_noise_zone_dropout_and_per_env_lens():
    cfg = realism_preset("stair_full")
    assert cfg.zone_dropout > 0.0 and cfg.distance_noise_ratio > 0.0
    assert cfg.edge_noise_m > 0.0 and cfg.pos_error_m > 0.0

    # Construct depth frame with a crisp step edge between rows 3 and 4.
    radial = torch.full((16, 8, 8), 1.0)
    radial[:, :4, :] = 1.6
    gen = torch.Generator().manual_seed(77)
    noisy = measure_noisy_ranges(radial, cfg, gen)
    finite = torch.isfinite(noisy)
    # Zone dropout drops some zones (~5%), while majority remain valid.
    assert 0.85 < finite.float().mean().item() < 0.995
    # Edge rows (3 and 4) have larger variance than interior rows (0 and 7).
    err = (noisy - radial).abs()
    edge_err = err[:, 3:5, :][finite[:, 3:5, :]].mean().item()
    inner_err = err[:, 6:8, :][finite[:, 6:8, :]].mean().item()
    assert edge_err > inner_err

    # Per-env lens position [B, 3] works in AnalyticProfileRaycaster.
    bank = StairTerrainBank(SPEC, "cpu")
    pid = torch.tensor([int(bank.lookup[STAIRS_UP, 5, 0]), int(bank.lookup[STAIRS_UP, 5, 0])])
    bp = torch.tensor([[-0.7, 0.0, 0.37], [-0.7, 0.0, 0.37]])
    bq = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    lens_pair = torch.tensor([[0.267, 0.0, -0.123], [0.277, 0.0, -0.123]])
    rays = torch.from_numpy(cfg.rays()).reshape(-1, 3)
    d = bank.raycaster.cast_rays(pid, bp, bq, rays, lens_pair, cfg.near_m, cfg.far_m)
    valid = torch.isfinite(d[0]) & torch.isfinite(d[1])
    assert valid.any()
    assert (d[0, valid] - d[1, valid]).abs().mean().item() > 0.005


def test_elevation_map_yaw_anchored_zero_diffusion_and_blind_zone_retention():
    map_cfg = ElevationMapConfig.from_contract(SPEC)
    emap = EgocentricElevationMap(1, "cpu", map_cfg)
    # Deposit a sharp 0.20 m stair plateau at x in [0.70, 1.40], y in [-0.40, 0.40].
    xs = torch.linspace(0.70, 1.40, 18)
    ys = torch.linspace(-0.40, 0.40, 21)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    pts = torch.stack((gx, gy), dim=-1).reshape(1, -1, 2)
    z = torch.full((1, pts.shape[1]), 0.20)
    val = torch.ones((1, pts.shape[1]), dtype=torch.bool)
    emap.update_points(pts, z, val)

    # Walk forward 0.75 m slowly (0.30 m/s for 2.5 s = 125 policy steps) WITH continuous +-8 deg yaw wobble!
    dt = 0.02
    vx = 0.30
    yaw_prev = 0.0
    for step in range(125):
        yaw = 0.14 * math.sin(2.0 * math.pi * step / 40.0)
        dyaw = yaw - yaw_prev
        yaw_prev = yaw
        emap.predict_motion(torch.tensor([vx * dt]), torch.zeros(1), torch.tensor([dyaw]), dt)

    # Even with ZERO new ToF frames for 2.5 s of slow walking + +-8 deg yaw wobble,
    # under-wheel blind zone retains crisp height and stays far more certain than legacy per-step warp!
    u_under = float(emap.under_wheel_uncertainty((0.05, 0.25))[0].item())
    assert u_under < 0.35, f"Expected blind-zone under-wheel uncertainty < 0.35, got {u_under:.3f}"
    prof = emap.sample_wheel_profiles()[0]  # [2, P, 3]
    in_step = (emap.profile_x >= 0.05) & (emap.profile_x <= 0.35)
    h_pred = prof[:, in_step, 0] * map_cfg.height_scale_m
    assert float(h_pred.mean().item()) == pytest.approx(0.20, abs=0.01)

    # Compare against legacy per-step yaw warp + no blind-zone retention: anchored map is strictly better.
    legacy_cfg = ElevationMapConfig(**{
        **{f.name: getattr(map_cfg, f.name) for f in ElevationMapConfig.__dataclass_fields__.values()},
        "reanchor_yaw_rad": 0.001,
        "blind_zone_half_life_scale": 1.0,
    })
    emap_old = EgocentricElevationMap(1, "cpu", legacy_cfg)
    emap_old.update_points(pts, z, val)
    yaw_prev = 0.0
    for step in range(125):
        yaw = 0.14 * math.sin(2.0 * math.pi * step / 40.0)
        dyaw = yaw - yaw_prev
        yaw_prev = yaw
        emap_old.predict_motion(torch.tensor([vx * dt]), torch.zeros(1), torch.tensor([dyaw]), dt)
    u_old = float(emap_old.under_wheel_uncertainty((0.05, 0.25))[0].item())
    assert u_under < u_old - 0.15, f"Expected anchored map ({u_under:.3f}) << legacy ({u_old:.3f})"

    # Verify flatten_height ablation zeroes height channel while preserving shape and confidence.
    flat_obs = emap.flatten_observation(flatten_height=True)
    raw_obs = emap.flatten_observation(flatten_height=False)
    assert flat_obs.shape == raw_obs.shape
    flat_grid = emap.as_tensor(flatten_height=True)
    assert float(flat_grid[:, 0].abs().max().item()) == 0.0
    assert float(flat_grid[:, 1].max().item()) > 0.5


def _make_signals(b: int = 4, **overrides) -> StairStepSignals:
    z = torch.zeros(b)
    bf = torch.zeros(b, dtype=torch.bool)
    bt = torch.ones(b, dtype=torch.bool)
    grav = torch.tensor([[0.0, 0.0, -1.0]]).expand(b, 3).clone()
    defaults = dict(
        is_flat=bf.clone(),
        is_flat_jump=bf.clone(),
        is_stairs_up=bt.clone(),
        is_stairs_down=bf.clone(),
        is_step_up=bf.clone(),
        is_step_down=bf.clone(),
        is_slope=bf.clone(),
        jump_permit=bt.clone(),
        must_stop=bf.clone(),
        base_vel_b=torch.tensor([[0.35, 0.0, 0.0]]).expand(b, 3).clone(),
        base_vel_w=torch.tensor([[0.35, 0.0, 0.0]]).expand(b, 3).clone(),
        base_ang_vel_b=torch.zeros(b, 3),
        heading_w=z.clone(),
        projected_gravity_b=grav,
        target_speed=torch.full((b,), 0.35),
        yaw_cmd=z.clone(),
        target_height=torch.full((b,), 0.375),
        dx_world=torch.full((b,), 0.007),
        base_z_local=torch.full((b,), 0.375),
        ground_z_under_wheels=torch.zeros(b, 2),
        wheel_xyz=torch.tensor([[[-0.02, 0.22, 0.06], [-0.02, -0.22, 0.06]]]).expand(b, 2, 3).clone(),
        wheel_bottom_z=torch.zeros(b, 2),
        wheel_extent_x=torch.full((b, 2), 0.06),
        wheel_force_w=torch.tensor([[[0.0, 0.0, 100.0], [0.0, 0.0, 100.0]]]).expand(b, 2, 3).clone(),
        wheel_body_x=torch.zeros(b, 2),
        next_edge_x=torch.zeros(b, 2),
        next_edge_z0=torch.zeros(b, 2),
        next_edge_z1=torch.full((b, 2), 0.20),
        next_edge_exists=torch.ones(b, 2, dtype=torch.bool),
        nearest_edge_dist=torch.full((b, 2), 0.12),
        mean_slope_rad=torch.full((b,), 0.55),
        forbidden_force_max=z.clone(),
        leg_support_force_max=z.clone(),
        both_air_s=z.clone(),
        action_delta_sq=z.clone(),
        torque_sq=z.clone(),
        joint_acc_sq=z.clone(),
        step_advance_clean=z.clone(),
        step_advance_scuffed=z.clone(),
        flat_jump_air_delta=z.clone(),
        ev_stair_complete=bf.clone(),
        ev_step_up_complete=bf.clone(),
        ev_flat_jump_complete=bf.clone(),
        ev_safe_stop=bf.clone(),
        ev_terminated=bf.clone(),
        exploded=bf.clone(),
        step_dt=0.02,
    )
    defaults.update(overrides)
    return StairStepSignals(**defaults)


def test_stair_rewards_scuff_clearance_alternating_double_flight_and_leg_support():
    cfg_clean = StairRewardConfig.from_contract(SPEC, allow_leg_support=False)
    comp = StairRewardComputer(cfg_clean)

    # Env 0: clean alternating swing (L wheel lifted +0.23m & swung forward +0.11m, R stance loaded)
    # Env 1: riser scuff (L wheel hits 0.20m riser with F_x = -35 N below lip)
    # Env 2: prolonged double flight (both_air_s = 0.16s)
    # Env 3: flat_jump airborne (double_flight must NOT penalize flat_jump!)
    s = _make_signals(4)
    s.is_stairs_up[3] = False
    s.is_flat_jump[3] = True
    # Env 0: left wheel swinging cleanly above 0.20 m lip with +3 cm clearance & forward reach
    s.wheel_xyz[0, 0, 0] = -0.02
    s.wheel_bottom_z[0, 0] = 0.235
    s.wheel_force_w[0, 0, 2] = 0.0
    s.wheel_body_x[0, 0] = 0.11
    s.wheel_body_x[0, 1] = -0.02
    # Env 1: left wheel scraping riser face
    s.wheel_xyz[1, 0, 0] = -0.04
    s.wheel_bottom_z[1, 0] = 0.10
    s.wheel_force_w[1, 0, 0] = -35.0
    s.wheel_force_w[1, 0, 2] = 5.0
    # Env 2 & 3: prolonged double flight
    s.both_air_s[2] = 0.16
    s.both_air_s[3] = 0.16

    terms, diag = comp.compute(s)
    assert set(SPEC["reward_weights"]).issubset(set(terms))
    assert all(v.isfinite().all() for v in terms.values())
    # Env 0 gets strong positive swing_clearance and alternating_step, zero scuff.
    assert terms["swing_clearance"][0] > 0.4
    assert terms["alternating_step"][0] > 0.8
    assert not diag["riser_scuff"][0].any()
    # Env 1 triggers both riser_contact and wheel_stumble.
    assert diag["riser_scuff"][1, 0].item() is True
    assert terms["riser_contact"][1] == pytest.approx(0.5)
    assert terms["wheel_stumble"][1] > 0.2
    # Env 2 penalized for double_flight, Env 3 (flat_jump) is NOT penalized!
    assert terms["double_flight"][2] > 0.9
    assert terms["double_flight"][3] == 0.0

    # Test --allow-leg-support soft impact bound.
    cfg_leg = StairRewardConfig.from_contract(SPEC, allow_leg_support=True)
    comp_leg = StairRewardComputer(cfg_leg)
    s_leg = _make_signals(2, leg_support_force_max=torch.tensor([80.0, 270.0]))
    t_leg, _ = comp_leg.compute(s_leg)
    assert t_leg["leg_support_impact"][0] == 0.0
    assert t_leg["leg_support_impact"][1] == pytest.approx(1.0)


def test_dagger_distiller_updates_recurrent_student():
    map_cfg = ElevationMapConfig.from_contract(SPEC)
    layout = PerceptiveObsLayout(arch="dual_gru", map_cfg=map_cfg, tof_history_frames=8, num_terrains=len(V102_TERRAIN_KINDS))
    student = PerceptiveActorCritic(layout, num_actions=6, init_noise_std=0.5, min_std=0.05, max_std=0.80)
    teacher = PerceptiveActorCritic(layout, num_actions=6, init_noise_std=0.5, min_std=0.05, max_std=0.80)
    distiller = DaggerDistiller(student, teacher, DaggerConfig(beta_start=0.5, beta_end=0.0, beta_decay_updates=10))

    obs = torch.randn(4, layout.actor_dim)
    cobs = torch.randn(4, layout.critic_dim)
    cobs[:, -2:] = torch.randint(0, 2, (4, 2)).float()
    env_act, target_act = distiller.rollout_action(obs, obs)
    assert env_act.shape == (4, 6) and target_act.shape == (4, 6)

    # Recurrent [T=5, B=4, D] update step.
    seq_obs = torch.randn(5, 4, layout.actor_dim)
    seq_act = torch.randn(5, 4, 6)
    seq_cobs = torch.randn(5, 4, layout.critic_dim)
    seq_cobs[..., -2:] = torch.randint(0, 2, (5, 4, 2)).float()
    masks = torch.ones(5, 4, dtype=torch.bool)
    metrics = distiller.update_batch(seq_obs, seq_act, seq_cobs, masks=masks)
    assert math.isfinite(metrics["DAgger/action_mse"])
    assert math.isfinite(metrics["DAgger/total_loss"])
    assert distiller.update_count == 1


@pytest.mark.parametrize("arch", ("dual_gru", "map_mlp"))
def test_v102_ppo_rollout_and_update_compat(arch):
    import importlib.metadata
    from tensordict import TensorDict
    from wheeled_tasks.wheelbipe_port.perceptive_networks import build_perceptive_ppo

    rsl_ver = importlib.metadata.version("rsl-rl-lib")
    map_cfg = ElevationMapConfig.from_contract(SPEC)
    layout = PerceptiveObsLayout(arch=arch, map_cfg=map_cfg, tof_history_frames=8, num_terrains=len(V102_TERRAIN_KINDS))
    policy = PerceptiveActorCritic(layout, num_actions=6, init_noise_std=0.5, min_std=0.05, max_std=0.80)
    ppo_cfg = dict(SPEC["ppo"], epochs=2, mini_batches=2, steps_per_env=8)
    alg = build_perceptive_ppo(policy, ppo_cfg, "cpu", total_iterations=10)
    num_envs = 8
    if rsl_ver.startswith("2."):
        alg.init_storage("rl", num_envs, 8, [layout.actor_dim], [layout.critic_dim], [6])
    else:
        init_td = TensorDict({"policy": torch.zeros(num_envs, layout.actor_dim), "critic": torch.zeros(num_envs, layout.critic_dim)}, batch_size=[num_envs])
        alg.init_storage("rl", num_envs, 8, init_td, [6])

    for step in range(8):
        obs = torch.randn(num_envs, layout.actor_dim)
        cobs = torch.randn(num_envs, layout.critic_dim)
        cobs[:, -2:] = torch.randint(0, 2, (num_envs, 2)).float()
        with torch.inference_mode():
            if rsl_ver.startswith("2."):
                alg.act(obs, cobs)
            else:
                td = TensorDict({"policy": obs, "critic": cobs}, batch_size=[num_envs])
                alg.act(td)
            dones = torch.zeros(num_envs, dtype=torch.bool)
            if step == 4:
                dones[0] = True
            if rsl_ver.startswith("2."):
                alg.process_env_step(torch.randn(num_envs), dones, {})
            else:
                alg.process_env_step(td, torch.randn(num_envs), dones, {})
    with torch.inference_mode():
        if rsl_ver.startswith("2."):
            alg.compute_returns(torch.randn(num_envs, layout.critic_dim))
        else:
            alg.compute_returns(TensorDict({"policy": torch.randn(num_envs, layout.actor_dim), "critic": torch.randn(num_envs, layout.critic_dim)}, batch_size=[num_envs]))
    losses = alg.update()
    assert set(losses) == {"value_function", "surrogate", "entropy"}
    assert all(math.isfinite(v) for v in losses.values())
    assert "Aux/profile_rmse_m" in alg.last_aux_metrics

