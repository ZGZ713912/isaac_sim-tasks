"""CPU fidelity tests for the 200 Hz RMCS Bmi088Ekf + 2-stage LPF + lever-arm twin."""
from copy import deepcopy
import math
from pathlib import Path

import pytest
import torch

from wheeled_tasks.wheelbipe_port import real2sim
from wheeled_tasks.wheelbipe_port.ekf_observation import GRAVITY_MPS2, EkfImuObservation

ROOT = Path(__file__).resolve().parents[1]
V28_CONTRACT = "configs/real2sim/v37_plant.json"


def _zero_noise_nominal_spec():
    spec = deepcopy(real2sim.load(V28_CONTRACT, ROOT))
    # Use canonical RMCS EKF reference constants for deterministic fidelity checks.
    spec["imu_ekf"]["ekf_measurement_noise"] = {"nominal": 0.5, "range": [0.25, 1.0]}
    spec["imu_ekf"]["gyro_filter_stages"] = 2
    spec["imu_ekf"]["gyro_filter_tau_ms"] = {"nominal": 0.5, "range": [0.0, 2.0]}
    spec["imu_ekf"]["observation_delay_ms"] = {"nominal": 2.75, "range": [1.5, 4.0]}
    spec["imu_ekf"]["sensor_position_body_m"] = [0.0, 0.0, -0.124]
    spec["imu_ekf"]["gyro_white_noise_rad_s"] = {"nominal": 0.0, "range": [0.0, 0.0]}
    spec["imu_ekf"]["accel_white_noise_g"] = {"nominal": 0.0, "range": [0.0, 0.0]}
    return spec


def test_ekf_matches_rmcs_linear_accel_pitch_drift_and_chi2_gating():
    spec = _zero_noise_nominal_spec()
    dt = 0.005
    ekf = EkfImuObservation(spec, 2, "cpu", dt, 0.0)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
    mount = quat.clone()
    bias = torch.zeros(2, 3)
    omega = torch.zeros(2, 3)
    grav = torch.tensor([[0.0, 0.0, -1.0]]).repeat(2, 1)

    # Seed at rest (tick 0).
    vel = torch.zeros(2, 3)
    ekf.update(quat, vel, omega, grav, mount, bias)
    # Env 0 accelerates at +2.0 m/s^2 for 1.35 s (0 -> 2.7 m/s, below 2.40 m/s^2 gate);
    # Env 1 drops in freefall at -g (0 g specific force -> chi2 >> 3.0 -> gate rejects).
    steps = int(round(1.35 / dt))
    for k in range(1, steps + 1):
        vel = torch.tensor([[2.0 * k * dt, 0.0, 0.0], [0.0, 0.0, -GRAVITY_MPS2 * k * dt]])
        ekf.update(quat, vel, omega, grav, mount, bias)
        assert bool(ekf.last_gate_accept[0]) is True
        assert bool(ekf.last_gate_accept[1]) is False

    # Env 0 matches RMCS 1 kHz C++ steady-state pitch error (~6.61 deg) closely.
    _, obs_grav = ekf.observe()
    pitch_err_0 = math.degrees(math.atan2(-float(obs_grav[0, 0]), -float(obs_grav[0, 2])))
    assert 6.2 <= pitch_err_0 <= 7.0
    # Env 1 rejected 0 g freefall accel and held true vertical gravity.
    assert float(ekf.last_gravity_error_deg[1]) < 0.1

    # Landing impact spike (+3.5 g upward accel -> 4.5 g specific force) is gate-rejected.
    vel_impact = vel.clone()
    vel_impact[0, 2] += 3.5 * GRAVITY_MPS2 * dt
    ekf.update(quat, vel_impact, omega, grav, mount, bias)
    assert bool(ekf.last_gate_accept[0]) is False


def test_ekf_gyro_2stage_lpf_and_observation_delay_phase_lag_at_10hz():
    spec = _zero_noise_nominal_spec()
    dt = 0.005
    ekf = EkfImuObservation(spec, 1, "cpu", dt, 0.0)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    mount = quat.clone()
    bias = torch.zeros(1, 3)
    vel = torch.zeros(1, 3)
    grav = torch.tensor([[0.0, 0.0, -1.0]])

    freq = 10.0
    n = 200
    t = torch.arange(n) * dt
    ref = torch.sin(2.0 * math.pi * freq * t)
    out = []
    for k in range(n):
        omega = torch.tensor([[0.0, float(ref[k]), 0.0]])
        ekf.update(quat, vel, omega, grav, mount, bias)
        g, _ = ekf.observe()
        out.append(float(g[0, 1]))
    out_t = torch.tensor(out[100:])
    t_tail = t[100:]
    c = float((out_t * torch.cos(2.0 * math.pi * freq * t_tail)).mean() * 2.0)
    s = float((out_t * torch.sin(2.0 * math.pi * freq * t_tail)).mean() * 2.0)
    phase_deg = math.degrees(math.atan2(-c, s))
    lag_ms = phase_deg / (360.0 * freq) * 1000.0
    # Nominal 2-stage tau=0.5 ms (~0.98 ms, matching RMCS 1-stage tau=1.0 ms) + 2.75 ms obs delay = ~3.73 ms.
    assert 3.3 <= lag_ms <= 4.2
    assert math.hypot(c, s) < 0.995

    # Explicit 2-stage tau=2.0 ms + 2.0 ms obs delay still matches legacy ~5.84 ms lag.
    spec_2ms = deepcopy(spec)
    spec_2ms["imu_ekf"]["gyro_filter_tau_ms"] = {"nominal": 2.0, "range": [2.0, 2.0]}
    spec_2ms["imu_ekf"]["observation_delay_ms"] = {"nominal": 2.0, "range": [2.0, 2.0]}
    ekf_2 = EkfImuObservation(spec_2ms, 1, "cpu", dt, 0.0)
    out2 = []
    for k in range(n):
        ekf_2.update(quat, vel, torch.tensor([[0.0, float(ref[k]), 0.0]]), grav, mount, bias)
        g, _ = ekf_2.observe()
        out2.append(float(g[0, 1]))
    out2_t = torch.tensor(out2[100:])
    c2 = float((out2_t * torch.cos(2.0 * math.pi * freq * t_tail)).mean() * 2.0)
    s2 = float((out2_t * torch.sin(2.0 * math.pi * freq * t_tail)).mean() * 2.0)
    lag2_ms = math.degrees(math.atan2(-c2, s2)) / (360.0 * freq) * 1000.0
    assert 5.4 <= lag2_ms <= 6.3


def test_ekf_spin_lever_arm_centripetal_drift_and_reset_isolation():
    spec = _zero_noise_nominal_spec()
    dt = 0.005
    ekf = EkfImuObservation(spec, 2, "cpu", dt, 0.0)
    # Inject a 2 cm X lever-arm mismatch on env 0 only (matching CoM/IMU offset).
    ekf.r_true[0, 0] = 0.02
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
    mount = quat.clone()
    bias = torch.zeros(2, 3)
    vel = torch.zeros(2, 3)
    grav = torch.tensor([[0.0, 0.0, -1.0]]).repeat(2, 1)
    omega_spin = torch.tensor([[0.0, 0.0, 10.4719755]]).repeat(2, 1)

    peak_err_0 = 0.0
    peak_err_1 = 0.0
    for _ in range(int(round(3.0 / dt))):
        ekf.update(quat, vel, omega_spin, grav, mount, bias)
        peak_err_0 = max(peak_err_0, float(ekf.last_gravity_error_deg[0]))
        peak_err_1 = max(peak_err_1, float(ekf.last_gravity_error_deg[1]))
    # Env 0 sees rotating centripetal tilt bias from 2 cm offset (peak ~1.38 deg); env 1 stays exact.
    assert 1.1 <= peak_err_0 <= 1.8
    assert peak_err_1 < 0.05

    # Reset env 0 with a huge velocity jump: no acceleration spike, env 0 returns to 0 deg error.
    ekf.bias_drift[0] = 0.02
    ekf.reset(torch.tensor([0]))
    vel_jump = torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    ekf.update(quat, vel_jump, torch.zeros(2, 3), grav, mount, bias)
    assert float(ekf.bias_drift[0].abs().max()) == pytest.approx(0.0, abs=1e-4)
    assert float(ekf.last_gravity_error_deg[0]) < 0.05
    obs_g, obs_grav = ekf.observe()
    assert torch.isfinite(obs_g).all() and torch.isfinite(obs_grav).all()


def test_ekf_randomized_lanes_span_bounds_and_keep_unit_gravity():
    spec = real2sim.load(V28_CONTRACT, ROOT)
    torch.manual_seed(28)
    # Match WheelbipePortEnv's (num_envs, 1) amplitude tensor shape (25% nominal, 75% randomized).
    amp = (torch.arange(256)[:, None] >= 64).float()
    ekf = EkfImuObservation(spec, 256, "cpu", 0.005, amp)
    assert ekf.q_proc.shape == (256,) and ekf.r_meas.shape == (256,) and ekf.p.shape == (256,)
    assert float(ekf.gyro_tau_ms.min()) >= 0.0 - 1e-5 and float(ekf.gyro_tau_ms.max()) <= 4.0 + 1e-5
    assert float(ekf.gyro_tau_ms[:64].mean()) == pytest.approx(
        spec["imu_ekf"]["gyro_filter_tau_ms"]["nominal"], abs=1e-6
    )
    assert float(ekf.obs_delay_ms.min()) >= 1.5 - 1e-5 and float(ekf.obs_delay_ms.max()) <= 8.0 + 1e-5
    assert float(ekf.obs_delay_ms[:64].mean()) == pytest.approx(
        spec["imu_ekf"]["observation_delay_ms"]["nominal"], abs=1e-6
    )
    r_lo, r_hi = spec["imu_ekf"]["ekf_measurement_noise"]["range"]
    assert float(ekf.r_meas.min()) >= r_lo - 1e-5 and float(ekf.r_meas.max()) <= r_hi + 1e-5
    assert float(ekf.r_meas[:64].mean()) == pytest.approx(
        spec["imu_ekf"]["ekf_measurement_noise"]["nominal"], abs=1e-6
    )
    assert bool((ekf.accel_bias_g > 0.0).any()) and bool((ekf.accel_bias_g < 0.0).any())
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(256, 1)
    grav = torch.tensor([[0.0, 0.0, -1.0]]).repeat(256, 1)
    for _ in range(10):
        ekf.update(quat, torch.zeros(256, 3), torch.randn(256, 3) * 0.5, grav, quat, torch.zeros(256, 3))
    g, gr = ekf.observe()
    assert g.shape == (256, 3) and gr.shape == (256, 3)
    assert torch.isfinite(g).all() and torch.isfinite(gr).all()
    torch.testing.assert_close(gr.norm(dim=-1), torch.ones(256), atol=1e-5, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph requires a GPU")
def test_cuda_graph_matches_eager_through_partial_and_full_resets():
    spec = _zero_noise_nominal_spec()
    eager = EkfImuObservation(spec, 8, "cuda:0", .005, 0.)
    replay = EkfImuObservation(spec, 8, "cuda:0", .005, 0.)
    replay.enable_cuda_graph()
    quat = torch.zeros(8, 4, device="cuda:0")
    quat[:, 0] = 1.
    gravity = torch.zeros(8, 3, device="cuda:0")
    gravity[:, 2] = -1.
    bias = torch.zeros(8, 3, device="cuda:0")
    fields = ("pending", "p", "z_hat", "history_gyro", "history_gravity", "first_derivative",
              "alpha_filt", "last_gate_accept", "last_gravity_error_deg")
    for tick in range(24):
        if tick in (7, 13):
            ids = torch.tensor([1, 4], device="cuda:0") if tick == 7 else torch.arange(8, device="cuda:0")
            eager.reset(ids)
            replay.reset(ids)
        velocity = torch.full((8, 3), tick*.001, device="cuda:0")
        omega = torch.full((8, 3), tick*.01, device="cuda:0")
        inputs = (quat, velocity, omega, gravity, quat, bias)
        if tick == 7:
            eager.seed_pending(*inputs)
            replay.seed_pending(*inputs)
        eager.update(*inputs)
        replay.update(*inputs)
        for name in fields:
            torch.testing.assert_close(getattr(replay, name), getattr(eager, name))
        torch.testing.assert_close(replay.observe(), eager.observe())
