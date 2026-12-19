"""Pure-CPU unit tests for V102 depth-camera (640x480@30Hz) + StairDepthCNN + V31 rewards."""
from __future__ import annotations

import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from wheeled_tasks.wheelbipe_port.depth_stair_net import DepthStairObsLayout, StairDepthActorCritic
from wheeled_tasks.wheelbipe_port.perceptive_curriculum import patch_mesh
from wheeled_tasks.wheelbipe_port.perceptive_depth import (
    AsyncDepthTransport, PerceptiveDepthConfig, depth_realism_preset, measure_noisy_depth,
)
from wheeled_tasks.wheelbipe_port.perceptive_networks import build_perceptive_ppo
from wheeled_tasks.wheelbipe_port.stair_rewards import (
    StairRewardComputer, StairRewardConfig, StairStepSignals,
)
from wheeled_tasks.wheelbipe_port.stair_terrain import (
    STAIRS_DOWN, STAIRS_UP, V102_TERRAIN_KINDS, StairTerrainBank,
)


ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "contracts/wheelbipe_stair_v102.json").read_text())


def _ray_triangle_intersect(origin, direction, v0, v1, v2) -> float:
    e1, e2 = v1 - v0, v2 - v0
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


def test_v31_plant_profile_and_depth_camera_config():
    assert SPEC["plant_profile"] == "foundation-jump-v31"
    cfg = PerceptiveDepthConfig()
    assert cfg.raw_width == 640 and cfg.raw_height == 480
    assert cfg.rate_hz == pytest.approx(30.0)
    assert cfg.pitch_down_deg == pytest.approx(20.0)
    assert cfg.position_m[0] == pytest.approx(0.109489, abs=1e-4)
    rays = cfg.rays()
    assert rays.shape == (cfg.rows, cfg.columns, 3)
    np.testing.assert_allclose(np.linalg.norm(rays, axis=-1), 1.0, atol=1e-6)
    # Bottom ray pitches steeply downward (~-53.95 deg), top ray slightly upward (~+13.95 deg).
    assert rays[-1, 0, 2] < -0.70
    assert rays[0, 0, 2] > 0.15


def test_async_30hz_depth_transport_and_stereo_edge_noise():
    cfg = depth_realism_preset("full")
    tr = AsyncDepthTransport(2, "cpu", cfg, seed=3)
    tr.reset(torch.tensor([0, 1]))
    dt = 0.005
    for step in range(200):
        t = torch.full((2,), step * dt)
        due = tr.due_mask(t)
        if due.any():
            depth = torch.full((2, cfg.rows, cfg.columns), 1.2)
            tr.enqueue(due, t, depth)
        tr.deliver(t)
    # 1.0 s @ 30 Hz with ~45 ms delay delivers ~25-30 frames.
    assert 20 <= int(tr.received[0]) <= 31

    radial = torch.full((8, cfg.rows, cfg.columns), 1.0)
    radial[:, :cfg.rows // 2, :] = 1.8
    gen = torch.Generator().manual_seed(11)
    noisy = measure_noisy_depth(radial, cfg, gen)
    mid = cfg.rows // 2
    valid_edge = torch.isfinite(noisy[:, mid - 1:mid + 1, :]).float().mean().item()
    valid_inner = torch.isfinite(noisy[:, mid + 5:mid + 10, :]).float().mean().item()
    assert valid_edge < valid_inner - 0.10


def test_stair_terrain_chunked_raycast_matches_mesh():
    bank = StairTerrainBank(SPEC, "cpu", seed=102)
    hi_up = int(bank.lookup[STAIRS_UP, bank.levels - 1, 0])
    hi_dn = int(bank.lookup[STAIRS_DOWN, bank.levels - 1, 0])
    cfg = PerceptiveDepthConfig()
    rays = torch.from_numpy(cfg.rays()).reshape(-1, 3)
    lens = torch.tensor(cfg.position_m, dtype=torch.float32)
    for pid, z0 in ((hi_up, 0.0), (hi_dn, bank.patches[hi_dn].rise_m)):
        patch = bank.patches[pid]
        verts, faces = patch_mesh(patch, bank.width_m, include_floor=False)
        bp = torch.tensor([[-0.75, 0.0, z0 + 0.375]], dtype=torch.float32)
        bq = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        analytic = bank.raycaster.cast_rays(torch.tensor([pid]), bp, bq, rays, lens, cfg.near_m, cfg.far_m, chunk_size=512)[0].numpy()
        orig_np = (bp[0] + lens).numpy()
        rays_np = rays.numpy()
        for r_idx in range(0, len(rays_np), 193):
            ref = math.inf
            for f in faces:
                hit = _ray_triangle_intersect(orig_np, rays_np[r_idx], verts[f[0]], verts[f[1]], verts[f[2]])
                if cfg.near_m <= hit <= cfg.far_m and hit < ref:
                    ref = hit
            if math.isfinite(ref):
                assert analytic[r_idx] == pytest.approx(ref, abs=1e-3)


def test_depth_stair_cnn_gru_forward_aux_onnx_and_ppo():
    layout = DepthStairObsLayout(depth_rows=64, depth_cols=48, aux_profile_points=32, num_terrains=len(V102_TERRAIN_KINDS))
    policy = StairDepthActorCritic(layout, num_actions=6, init_noise_std=0.5, min_std=0.05, max_std=0.80)
    obs = torch.rand(4, layout.actor_dim)
    cobs = torch.randn(4, layout.critic_dim)
    cobs[:, -2:] = torch.randint(0, 2, (4, 2)).float()

    policy.reset()
    a = policy.act(obs)
    aux_loss, aux_m = policy.compute_aux_loss(cobs)
    assert a.shape == (4, 6) and aux_loss.isfinite() and "Aux/profile_rmse_m" in aux_m
    (a.square().mean() + policy.evaluate(cobs).square().mean() + aux_loss).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.depth_cnn.parameters())

    wrapper = policy.onnx_wrapper()
    with torch.no_grad():
        policy.reset()
        ref = policy.act_inference(obs)
        h0 = torch.zeros(1, 4, policy.gru_hidden_dim)
        out_w, h1 = wrapper(obs, h0)
        assert h1.shape == h0.shape
        torch.testing.assert_close(out_w, ref, atol=1e-5, rtol=1e-5)

    rsl_ver = importlib.metadata.version("rsl-rl-lib")
    policy.reset()
    ppo_cfg = dict(SPEC["ppo"], epochs=2, mini_batches=2, steps_per_env=6)
    alg = build_perceptive_ppo(policy, ppo_cfg, "cpu", total_iterations=5)
    n = 8
    if rsl_ver.startswith("2."):
        alg.init_storage("rl", n, 6, [layout.actor_dim], [layout.critic_dim], [6])
    else:
        from tensordict import TensorDict
        td0 = TensorDict({"policy": torch.zeros(n, layout.actor_dim), "critic": torch.zeros(n, layout.critic_dim)}, batch_size=[n])
        alg.init_storage("rl", n, 6, td0, [6])
    for step in range(6):
        o = torch.rand(n, layout.actor_dim)
        c = torch.randn(n, layout.critic_dim)
        c[:, -2:] = torch.randint(0, 2, (n, 2)).float()
        with torch.inference_mode():
            dones = torch.zeros(n, dtype=torch.bool)
            if step == 2:
                dones[0] = True  # Split one trajectory inside a PPO rollout.
            if rsl_ver.startswith("2."):
                alg.act(o, c)
                alg.process_env_step(torch.randn(n), dones, {})
            else:
                from tensordict import TensorDict
                td = TensorDict({"policy": o, "critic": c}, batch_size=[n])
                alg.act(td)
                alg.process_env_step(td, torch.randn(n), dones, {})
    with torch.inference_mode():
        if rsl_ver.startswith("2."):
            alg.compute_returns(torch.randn(n, layout.critic_dim))
        else:
            from tensordict import TensorDict
            alg.compute_returns(TensorDict({"policy": torch.rand(n, layout.actor_dim), "critic": torch.randn(n, layout.critic_dim)}, batch_size=[n]))
    losses = alg.update()
    assert all(math.isfinite(v) for v in losses.values())


def test_anti_farming_motion_gate_and_soft_scuff_curriculum():
    cfg = StairRewardConfig.from_contract(SPEC)
    comp = StairRewardComputer(cfg)
    b = 2
    z = torch.zeros(b)
    bf = torch.zeros(b, dtype=torch.bool)
    bt = torch.ones(b, dtype=torch.bool)
    grav = torch.tensor([[0.0, 0.0, -1.0]]).expand(b, 3).clone()
    # Env 0: standing still (vx=0.0) while target_speed=0.40 -> gated down to 0.15!
    # Env 1: moving forward (vx=0.40) while target_speed=0.40 -> full attitude & base_height (1.0)!
    s = StairStepSignals(
        is_flat=bf.clone(), is_flat_jump=bf.clone(), is_stairs_up=bt.clone(), is_stairs_down=bf.clone(),
        is_step_up=bf.clone(), is_step_down=bf.clone(), is_slope=bf.clone(),
        jump_permit=bt.clone(), must_stop=bf.clone(),
        base_vel_b=torch.tensor([[0.0, 0.0, 0.0], [0.40, 0.0, 0.0]]),
        base_vel_w=torch.tensor([[0.0, 0.0, 0.0], [0.40, 0.0, 0.0]]),
        base_ang_vel_b=torch.zeros(b, 3), heading_w=z.clone(), projected_gravity_b=grav,
        target_speed=torch.full((b,), 0.40), yaw_cmd=z.clone(), target_height=torch.full((b,), 0.375),
        dx_world=torch.tensor([0.0, 0.008]), base_z_local=torch.full((b,), 0.375),
        ground_z_under_wheels=torch.zeros(b, 2),
        wheel_xyz=torch.tensor([[[-0.04, 0.22, 0.06], [-0.04, -0.22, 0.06]]]).expand(b, 2, 3).clone(),
        wheel_bottom_z=torch.full((b, 2), 0.10), wheel_extent_x=torch.full((b, 2), 0.06),
        wheel_force_w=torch.tensor([[[-35.0, 0.0, 5.0], [0.0, 0.0, 100.0]]]).expand(b, 2, 3).clone(),
        wheel_body_x=torch.zeros(b, 2), next_edge_x=torch.zeros(b, 2),
        next_edge_z0=torch.zeros(b, 2), next_edge_z1=torch.full((b, 2), 0.20),
        next_edge_exists=torch.ones(b, 2, dtype=torch.bool), nearest_edge_dist=torch.full((b, 2), 0.10),
        mean_slope_rad=torch.full((b,), 0.50), forbidden_force_max=z.clone(), leg_support_force_max=z.clone(),
        both_air_s=z.clone(), action_delta_sq=z.clone(), torque_sq=z.clone(), joint_acc_sq=z.clone(),
        step_advance_clean=z.clone(), step_advance_scuffed=z.clone(), flat_jump_air_delta=z.clone(),
        ev_stair_complete=bf.clone(), ev_step_up_complete=bf.clone(), ev_flat_jump_complete=bf.clone(),
        ev_safe_stop=bf.clone(), ev_terminated=bf.clone(), exploded=bf.clone(),
        step_dt=0.02, scuff_curriculum_scale=0.25,
    )
    terms, _ = comp.compute(s)
    assert terms["attitude"][0].item() == pytest.approx(0.15, abs=0.02)
    assert terms["attitude"][1].item() == pytest.approx(1.0, abs=0.02)
    assert terms["base_height"][0].item() == pytest.approx(0.15, abs=0.02)
    assert terms["base_height"][1].item() == pytest.approx(1.0, abs=0.02)
    # Soft-scuff scale = 0.25 scales riser_contact (0.5 -> 0.125).
    assert terms["riser_contact"][0].item() == pytest.approx(0.125, abs=1e-4)
