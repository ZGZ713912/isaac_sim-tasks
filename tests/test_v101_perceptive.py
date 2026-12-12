"""Pure-CPU unit tests for V101 perceptive locomotion stack (ToF, elevation map, networks, PPO, curriculum)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from wheeled_tasks.wheelbipe_port.elevation_map import EgocentricElevationMap, ElevationMapConfig
from wheeled_tasks.wheelbipe_port.perceptive_curriculum import (
    FLAT, STEP_UP, TERRAIN_KINDS, GameCurriculum, NumericalSafetyGuard, TerrainBank,
    corridor_motion_factors, patch_mesh,
)
from wheeled_tasks.wheelbipe_port.perceptive_networks import (
    ARCH_NAMES, PerceptiveActorCritic, PerceptiveObsLayout, build_perceptive_ppo,
)
from wheeled_tasks.wheelbipe_port.perceptive_tof import (
    AnalyticProfileRaycaster, AsyncToFTransport, PerceptiveToFConfig,
    measure_noisy_ranges, realism_preset, register_tof_frame,
)


ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "contracts/wheelbipe_perceptive_v101.json").read_text())


def _ray_triangle_intersect(origin: np.ndarray, direction: np.ndarray,
                            v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> float:
    """Moller-Trumbore reference intersector for verifying AnalyticProfileRaycaster."""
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


def test_upward_pitched_15hz_1ms_tof_config_and_presets():
    cfg = PerceptiveToFConfig()
    assert cfg.rows == 8 and cfg.columns == 8
    assert cfg.rate_hz == pytest.approx(15.0)
    assert cfg.delay_s == pytest.approx(0.001)
    assert cfg.pitch_down_deg < 0.0  # Upward-tilted default.
    rays = cfg.rays()
    assert rays.shape == (8, 8, 3)
    np.testing.assert_allclose(np.linalg.norm(rays, axis=-1), 1.0, atol=1e-6)
    # Top row aims noticeably upward, bottom row still aims downward to see ground ahead.
    assert (rays[0, :, 2] > 0.25).all()
    assert (rays[-1, :, 2] < -0.10).all()
    # Wide upward pitch range supported via CLI override.
    up20 = PerceptiveToFConfig(pitch_down_deg=-20.0)
    assert up20.rays()[0, 3, 2] > rays[0, 3, 2]
    for stage in ("ideal", "rate15", "noisy", "full", "fast4x4", "delayed300ms"):
        p = realism_preset(stage, cfg)
        assert p.rays().shape == (p.rows, p.columns, 3)


def test_async_15hz_1ms_transport_delivery_and_reset():
    cfg = PerceptiveToFConfig(rate_hz=15.0, delay_s=0.001, dropout=0.0, randomize_phase=False, history_frames=16)
    tr = AsyncToFTransport(2, "cpu", cfg, seed=7)
    tr.reset(torch.tensor([0, 1]))
    pose = torch.zeros(2, 7)
    pose[:, 3] = 0.305
    pose[:, 6] = -1.0
    valid = torch.ones(2, dtype=torch.bool)

    # Simulate 1.2 s at 200 Hz physics (5 ms steps). 15 Hz should deliver ~18 frames per env.
    dt = 0.005
    for step in range(240):
        t = torch.full((2,), step * dt)
        due = tr.due_mask(t)
        if due.any():
            depth = torch.full((2, 8, 8), 0.5 + 0.01 * step)
            tr.enqueue(due, t, depth, pose, pose, valid)
        tr.deliver(t)

    # 1.2 s * 15 Hz = 18 exposures; with 1 ms delay all exposed by t <= 1.190 s are delivered.
    assert 17 <= int(tr.received[0]) <= 19
    assert tr.history_times[0, 0] > tr.history_times[0, 1] > 0.0
    # Full 16-frame history spans > 0.95 s at 15 Hz!
    span_s = float((tr.history_times[0, 0] - tr.history_times[0, -1]).item())
    assert span_s > 0.95
    assert float(tr.newest_age(torch.tensor([239 * dt, 239 * dt]))[0].item()) < 0.075

    # Reset lane 1 only and verify lane 0 history is untouched.
    tr.reset(torch.tensor([1]))
    assert tr.received[1] == 0 and tr.received[0] >= 17
    assert torch.isinf(tr.history[1]).all()


def test_analytic_raycaster_matches_triangle_mesh():
    bank = TerrainBank(SPEC, "cpu")
    cfg = PerceptiveToFConfig(pitch_down_deg=5.0)
    rays = torch.from_numpy(cfg.rays()).reshape(-1, 3)
    lens = torch.tensor(cfg.position_m, dtype=torch.float32)

    for kind in ("flat", "slope_up", "slope_down", "step_down", "step_up"):
        kidx = TERRAIN_KINDS.index(kind)
        pid = int(bank.lookup[kidx, 6])
        patch = bank.patches[pid]
        verts, faces = patch_mesh(patch, bank.width_m, include_floor=True)
        z0 = patch.rise_m if kind in ("slope_down", "step_down") else 0.0
        base_pos = torch.tensor([[-0.9, 0.05, z0 + 0.305]], dtype=torch.float32)
        base_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        analytic = bank.raycaster.cast_rays(
            torch.tensor([pid]), base_pos, base_quat, rays, lens, cfg.near_m, cfg.far_m
        )[0].numpy()

        origin_np = (base_pos[0] + lens).numpy()
        rays_np = rays.numpy()
        for r_idx in range(0, 64, 5):
            ref = math.inf
            for f in faces:
                hit = _ray_triangle_intersect(origin_np, rays_np[r_idx], verts[f[0]], verts[f[1]], verts[f[2]])
                if cfg.near_m <= hit <= cfg.far_m and hit < ref:
                    ref = hit
            if math.isfinite(ref) or math.isfinite(analytic[r_idx]):
                assert analytic[r_idx] == pytest.approx(ref, abs=1e-3), f"Mismatch on {kind} ray {r_idx}"


def test_elevation_map_motion_accuracy_and_under_wheel_memory():
    """Drive 1.0 m/s toward a 20 cm step with 15 Hz upward-pitched ToF; verify map retains step under wheels."""
    bank = TerrainBank(SPEC, "cpu")
    step_pid = int(bank.lookup[TERRAIN_KINDS.index("step_up"), 8])  # ~0.217 m step
    step_rise = bank.patches[step_pid].rise_m
    cfg = PerceptiveToFConfig(pitch_down_deg=-6.0, rate_hz=15.0, delay_s=0.001, noise_m=0.0, dropout=0.0, randomize_phase=False)
    map_cfg = ElevationMapConfig.from_contract(SPEC)
    emap = EgocentricElevationMap(1, "cpu", map_cfg)
    tr = AsyncToFTransport(1, "cpu", cfg, seed=1)
    tr.reset(torch.tensor([0]))

    rays_flat = torch.from_numpy(cfg.rays()).reshape(-1, 3)
    rays_grid = torch.from_numpy(cfg.rays())
    lens = torch.tensor(cfg.position_m, dtype=torch.float32)
    gravity = torch.tensor([[0.0, 0.0, -1.0]])
    quat_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

    # Robot moves from x = -1.75 m to x = -0.15 m at 1.0 m/s over 1.6 s.
    dt = 0.005
    vx = 1.0
    x_pos = -1.75
    for step in range(320):
        t = torch.tensor([step * dt])
        x_pos = -1.75 + vx * (step * dt)
        odom = torch.tensor([[x_pos, 0.0, 0.0]])
        base_pos = torch.tensor([[x_pos, 0.0, 0.305]])
        due = tr.due_mask(t)
        if due.any():
            radial = bank.raycaster.cast_rays(
                torch.tensor([step_pid]), base_pos, quat_id, rays_flat, lens, cfg.near_m, cfg.far_m
            ).reshape(1, 8, 8)
            meas = measure_noisy_ranges(radial, cfg)
            pose = torch.cat((odom, torch.tensor([[0.305]]), gravity), dim=-1)
            tr.enqueue(due, t, meas, pose, pose, torch.ones(1, dtype=torch.bool))
        tr.deliver(t)
        if step % 4 == 0 and step > 0:
            emap.predict_motion(torch.tensor([vx * 0.02]), torch.zeros(1), torch.zeros(1), 0.02)
            fresh = tr.consume_fresh()
            if fresh.any():
                xy, z, val = register_tof_frame(tr.history[:, 0], rays_grid, lens, tr.pose_history[:, 0], odom, gravity)
                emap.update_points(xy, z, val, env_mask=fresh, point_age_s=tr.newest_age(t))

    # At x = -0.155 m, the ground right under the robot (x_body in [-0.15, 0.0]) was seen earlier and shifted in!
    prof = emap.sample_wheel_profiles()[0]  # [2, P, 3]
    conf = prof[:, :, 1]
    known_mask = conf > 0.1
    assert known_mask.float().mean().item() > 0.25
    # Verify known cells on flat approach floor (x_body < 0.10) have height RMS < 1.5 cm!
    pred_h_m = prof[:, :, 0] * map_cfg.height_scale_m
    near_floor = known_mask & (emap.profile_x[None, :] < 0.08)
    assert near_floor.any(), "Expected remembered terrain right under/ahead of wheels"
    rmse_m = float(pred_h_m[near_floor].square().mean().sqrt().item())
    assert rmse_m < 0.015, f"Floor elevation RMSE {rmse_m:.4f} m exceeded 1.5 cm"
    # Verify riser face around x_body ~= +0.15 m is captured above floor!
    assert float(emap.height.max().item()) > 0.5 * step_rise
    # Verify ray clearing decays a stale floating phantom cell ahead without erasing the real deck!
    phantom_ix = int((0.80 + float(emap.sub_xy[0, 0].item()) - map_cfg.x_min_m) / map_cfg.resolution_m)
    phantom_iy = map_cfg.ny // 2
    emap.height[0, phantom_ix, phantom_iy] = 0.25
    emap.confidence[0, phantom_ix, phantom_iy] = 0.9
    ray_orig = torch.tensor([[0.27, 0.0, 0.18]], dtype=torch.float32)
    far_floor_xy = torch.tensor([[[1.60, 0.0]]], dtype=torch.float32)
    far_floor_z = torch.tensor([[0.0]], dtype=torch.float32)
    emap.update_points(far_floor_xy, far_floor_z, torch.ones((1, 1), dtype=torch.bool), ray_origin=ray_orig)
    assert float(emap.confidence[0, phantom_ix, phantom_iy].item()) < 0.3

    # Verify perturbation (drop + shift) works cleanly with device-local generator.
    gen = torch.Generator(device="cpu").manual_seed(9)
    pert = emap.inject_map_perturbation(dropout_prob=0.25, shift_cells=1, generator=gen)
    assert pert.shape == (1, map_cfg.map_dim + map_cfg.profile_dim) and pert.isfinite().all()


def test_signed_edge_targets_distinguish_up_and_down():
    bank = TerrainBank(SPEC, "cpu")
    wx = torch.zeros((4, 2), dtype=torch.float32)
    pids = torch.tensor([
        int(bank.lookup[TERRAIN_KINDS.index("step_up"), 5]),
        int(bank.lookup[TERRAIN_KINDS.index("step_down"), 5]),
        int(bank.lookup[TERRAIN_KINDS.index("slope_up"), 5]),
        int(bank.lookup[TERRAIN_KINDS.index("slope_down"), 5]),
    ])
    targets = bank.query_edge_targets(pids, wx)
    assert targets[0, 2] > 0.05 and targets[2, 2] > 0.05
    assert targets[1, 2] < -0.05 and targets[3, 2] < -0.05


@pytest.mark.parametrize("arch", ARCH_NAMES)
def test_all_architectures_forward_backward_aux_and_onnx(arch):
    map_cfg = ElevationMapConfig.from_contract(SPEC)
    layout = PerceptiveObsLayout(arch=arch, map_cfg=map_cfg)
    policy = PerceptiveActorCritic(layout, num_actions=6, init_noise_std=0.5, min_std=0.05, max_std=0.80)
    obs = torch.randn(4, layout.actor_dim)
    critic_obs = torch.randn(4, layout.critic_dim)
    critic_obs[:, -2:] = torch.randint(0, 2, (4, 2)).float()

    # Rollout step + reset.
    with torch.no_grad():
        a = policy.act(obs)
        v = policy.evaluate(critic_obs)
    assert a.shape == (4, 6) and v.shape == (4, 1)
    assert a.isfinite().all() and v.isfinite().all()
    policy.reset(torch.tensor([True, False, False, True]))

    # Training pass with gradients through actor, critic, and auxiliary head.
    policy.reset()
    a_train = policy.act(obs)
    aux_loss, aux_metrics = policy.compute_aux_loss(critic_obs)
    assert aux_loss.isfinite() and "Aux/profile_rmse_m" in aux_metrics
    loss = a_train.square().mean() + policy.evaluate(critic_obs).square().mean() + aux_loss
    loss.backward()
    has_extero_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in policy.extero_enc.parameters()
    )
    assert has_extero_grad

    # Std clamping guard.
    with torch.no_grad():
        policy.log_std.fill_(5.0)
    policy.clamp_std()
    assert float(policy.log_std.exp().max().item()) <= 0.8001

    # ONNX wrapper parity with act_inference.
    wrapper = policy.onnx_wrapper()
    with torch.no_grad():
        policy.reset()
        ref_act = policy.act_inference(obs)
        if policy.is_recurrent:
            h0 = torch.zeros(1, 4, policy.gru_hidden_dim)
            out_w, h1 = wrapper(obs, h0)
            assert out_w.shape == (4, 6) and h1.shape == (1, 4, policy.gru_hidden_dim)
            torch.testing.assert_close(out_w, ref_act, atol=1e-5, rtol=1e-5)
        else:
            out_w = wrapper(obs)
            assert out_w.shape == (4, 6)
            torch.testing.assert_close(out_w, ref_act, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("arch", ARCH_NAMES)
def test_perceptive_ppo_full_rollout_and_update(arch):
    pytest.importorskip("rsl_rl")
    map_cfg = ElevationMapConfig.from_contract(SPEC)
    layout = PerceptiveObsLayout(arch=arch, map_cfg=map_cfg, tof_history_frames=8)
    policy = PerceptiveActorCritic(layout, num_actions=6, init_noise_std=0.5, min_std=0.05, max_std=0.80)
    ppo_cfg = dict(SPEC["ppo"], epochs=2, mini_batches=2, steps_per_env=8)
    alg = build_perceptive_ppo(policy, ppo_cfg, "cpu", total_iterations=10)
    num_envs = 8
    alg.init_storage("rl", num_envs, 8, [layout.actor_dim], [layout.critic_dim], [6])

    for step in range(8):
        obs = torch.randn(num_envs, layout.actor_dim)
        cobs = torch.randn(num_envs, layout.critic_dim)
        cobs[:, -2:] = torch.randint(0, 2, (num_envs, 2)).float()
        with torch.inference_mode():
            alg.act(obs, cobs)
            dones = torch.zeros(num_envs, dtype=torch.bool)
            if step == 4:
                dones[0] = True
            alg.process_env_step(torch.randn(num_envs), dones, {})
    with torch.inference_mode():
        alg.compute_returns(torch.randn(num_envs, layout.critic_dim))
    losses = alg.update()
    assert set(losses) == {"value_function", "surrogate", "entropy"}
    assert all(math.isfinite(v) for v in losses.values())
    assert "Aux/profile_rmse_m" in alg.last_aux_metrics
    assert float(policy.log_std.exp().max().item()) <= 0.8001
    assert alg.min_learning_rate <= alg.learning_rate <= alg.max_learning_rate


def test_corridor_motion_factors_block_spin_reward_hack():
    corridor = torch.tensor([True, True, False])
    heading = torch.tensor([0.05, 1.55, 1.55])
    wz = torch.tensor([-0.075, 4.5, 0.3])
    yaw_cmd = torch.tensor([0.0, 0.0, 0.3])
    align, heading_factor, spin_pen = corridor_motion_factors(corridor, heading, wz, yaw_cmd)
    assert align[0] > 0.99 and align[1] < 0.05 and align[2] == 1.0
    assert heading_factor[0] > 0.95 and heading_factor[1] < 1e-4 and heading_factor[2] > 0.99
    assert spin_pen[0] == 0.0 and spin_pen[1] > 0.8 and spin_pen[2] == 0.0


def test_game_curriculum_and_safety_guard():
    cur = GameCurriculum(6, TERRAIN_KINDS, levels=5, device="cpu", seed=3)
    assert (cur.level == 0).all()
    ids = torch.arange(6)
    cur.update(ids, promote=torch.tensor([1, 1, 0, 0, 1, 0], dtype=torch.bool),
               demote=torch.tensor([0, 0, 1, 0, 0, 1], dtype=torch.bool))
    assert cur.level.tolist() == [1, 1, 0, 0, 1, 0]
    for _ in range(5):
        cur.update(torch.tensor([0]), promote=torch.tensor([True]), demote=torch.tensor([False]))
    assert 0 <= int(cur.level[0]) < 5 and int(cur.max_reached[0]) == 4

    guard = NumericalSafetyGuard(SPEC)
    ok = guard.check(torch.zeros(3, 6), torch.zeros(3, 2), torch.zeros(3, 3), torch.zeros(3, 6), torch.zeros(3, 3))
    assert not ok.any()
    rot = torch.zeros(3, 6)
    rot[1, 0] = 500.0
    gap = torch.zeros(3, 6)
    gap[2, 0] = 0.20
    bad = guard.check(rot, torch.zeros(3, 2), torch.zeros(3, 3), gap, torch.zeros(3, 3))
    assert bad.tolist() == [False, True, True]
    assert guard.total_explosions == 2
