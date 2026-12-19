"""Verify V30 plant overlay, DM8009 high-speed envelope, reward guards, and MuJoCo parity."""
import pytest
import torch

from wheeled_tasks.wheelbipe_port.pitch_transfer import sample_transfer, transfer_effort, validate_transfer
from wheeled_tasks.wheelbipe_port.training_profile import (
    REAL2SIM_V29_PROFILE, REAL2SIM_V30_PROFILE, specification,
)


def stress_config():
    return {
        "extension_rate_rad_s": [4.0, 5.5],
        "full_load_bw": 0.5,
        "peak_fraction": 0.16,
        "rear_fraction": 0.75,
        "start_s": 0.095,
        "end_s": 0.50,
    }


def test_v30_removes_artificial_gain_flip_and_keeps_measured_upgrades():
    from wheeled_tasks.wheelbipe_port import real2sim

    old, new = map(specification, (REAL2SIM_V29_PROFILE, REAL2SIM_V30_PROFILE))
    assert new["base_profile"] == REAL2SIM_V29_PROFILE
    # Priority 1: artificial hip/knee gain flip removed from formal V30 training.
    assert "jump_pitch_transfer" not in new
    assert {key for key in old.keys() | new.keys() if old.get(key) != new.get(key)} == {
        "base_profile", "schema", "status", "changes",
        "real2sim", "imu_alignment_overrides", "level", "jump",
        "spin_curriculum", "reward_overrides", "parameter_overrides", "stability_rewards"}
    assert new["jump"]["active_sequence"]["v30_guards"] == {
        "min_push_duration_s": 0.025,
        "min_side_load_bw": 0.12,
        "min_side_impulse_ns": 1.0,
        "max_push_start_s": 0.45,
        "defer_buffer_bonus": True,
        "separate_curriculum_success": True,
        "push_horizontal_tracking_scale": 0.25,
    }
    assert "v30_guards" not in old["jump"]["active_sequence"]
    assert new["spin_curriculum"] == {
        "ramp": [7000, 19000],
        "max_rad_s": 15.707963267948966,
        "min_fraction": 0.4,
        "ang_vel_z_square_clamp": 16.0,
    }
    assert old["spin_curriculum"]["ramp"] == [7000, 14500]
    assert old["spin_curriculum"]["ang_vel_z_square_clamp"] == 4.0
    assert new["reward_overrides"]["track_ang_vel_z"] == 2.0
    assert new["reward_overrides"]["track_ang_vel_z_square"] == -2.0
    assert new["parameter_overrides"]["ang_vel_err_constraint"] == 2.0
    assert new["parameter_overrides"]["lin_vel_xy_sigma"] == old["parameter_overrides"]["lin_vel_xy_sigma"]
    assert new["stability_rewards"]["spin_wide_sigma_rad_s"] == 2.0
    assert new["stability_rewards"]["reward_weights"]["spin_wide_tracking"] == 2.0
    assert old["stability_rewards"]["spin_wide_sigma_rad_s"] == 3.5
    assert specification(REAL2SIM_V30_PROFILE, 10000)["spin_curriculum"]["ramp"] == [2800, 7600]
    old_r2s = real2sim.load(old["real2sim"])
    new_r2s = real2sim.load(new["real2sim"])
    assert old_r2s["wheel_response"]["model_path"] == "model/wheelbipe_port_v202/wheel_response_v210.json"
    assert new_r2s["wheel_response"]["model_path"] == "model/wheelbipe_port_v202/wheel_response_v30.json"
    assert old_r2s["chassis_calibration"]["base_com_offset_m"] == [-0.02, 0.0, 0.0]
    assert new_r2s["chassis_calibration"]["base_com_offset_m"] == [-0.003, 0.0, 0.0]
    assert new_r2s["chassis_calibration"]["target_total_mass_kg"] == 23.0
    assert new["imu_alignment_overrides"]["fixed_degrees"] == [0.8, 1.5, 0.26666666666666666]
    assert new["level"]["roll_deadband_deg"] == 1.0
    assert old["level"]["roll_deadband_deg"] == 1.5
    assert new["roll_gain_regularization"] == old["roll_gain_regularization"]
    assert new_r2s["gas_spring_plant"]["force_scale_delta_range"] == [-0.1, 0.1]
    assert new_r2s["gas_spring_plant"]["force_offset_range_n"] == [-25.0, 25.0]
    assert "leg_high_speed_envelope" not in old_r2s
    assert new_r2s["leg_high_speed_envelope"]["model"] == "motoring_linear_droop_v1"
    assert new_r2s["leg_high_speed_envelope"]["apply_stage"] == "post_lag"
    assert new_r2s["leg_high_speed_envelope"]["zero_load_torque_nm"]["nominal"] == 40.2
    assert new_r2s["leg_high_speed_envelope"]["slope_nm_per_rad_s"]["nominal"] == 1.63
    amp = torch.ones(256, 1)
    amp[::4] = 0.
    sc, off = real2sim.sample_spring_force_params(new_r2s, 256, amp, torch.device("cpu"))
    base_sc = torch.tensor(new_r2s["gas_spring_plant"]["force_scale"])
    torch.testing.assert_close(sc[::4], base_sc.expand(64, -1))
    assert not off[::4].any()
    assert (sc - base_sc).abs().max() <= 0.1 + 1e-6
    assert off.abs().max() <= 25.0 + 1e-6
    assert (sc[:, 0] - base_sc[0] - (sc[:, 1] - base_sc[1])).abs().max() > 0.05
    assert specification(REAL2SIM_V30_PROFILE, 10000)["total_updates"] == 10000


def test_dm8009_high_speed_envelope_motoring_and_regen():
    import numpy as np
    from wheeled_tasks.wheelbipe_port import real2sim
    from wheeled_tasks.wheelbipe_port.mujoco_real2sim import apply_high_speed_envelope_np, load_unified_params

    spec = specification(REAL2SIM_V30_PROFILE)
    r2s = real2sim.load(spec["real2sim"])
    amp = torch.zeros(4, 1)
    env = real2sim.LegHighSpeedEnvelope(r2s, 4, torch.device("cpu"), amp)
    torque = torch.tensor([
        [40.0, 40.0, 40.0, 40.0],    # motoring at 0, 5, 10, 12 rad/s
        [-40.0, -40.0, -40.0, -40.0], # braking/regen at +0, +5, +10, +12 rad/s
        [20.0, -20.0, 20.0, -20.0],  # below cap
        [40.0, -40.0, 40.0, -40.0],  # extreme speed 30 rad/s
    ])
    vel = torch.tensor([
        [0.0, 5.0, 10.0, 12.0],
        [0.0, 5.0, 10.0, 12.0],
        [5.0, -5.0, 0.0, 10.0],
        [30.0, -30.0, -30.0, 30.0],
    ])
    out = env.apply(torque, vel)
    expected_mot = torch.clamp(40.2 - 1.63 * vel[0].abs(), 0.0, 40.0)
    torch.testing.assert_close(out[0], expected_mot)
    # Braking retains full +/-40 Nm cap.
    torch.testing.assert_close(out[1], torque[1])
    # Below-cap commands pass through untouched.
    torch.testing.assert_close(out[2], torque[2])
    # Above zero-torque speed motoring drops to 0, braking stays at +/-40.
    torch.testing.assert_close(out[3], torch.tensor([0.0, 0.0, 40.0, -40.0]))

    # Randomized batch keeps nominal lanes exact and enforces w_min >= 18 rad/s.
    amp_r = torch.ones(256, 1)
    amp_r[::4] = 0.
    env_r = real2sim.LegHighSpeedEnvelope(r2s, 256, torch.device("cpu"), amp_r)
    assert torch.allclose(env_r.zero_load_torque_nm[::4], torch.tensor(40.2))
    assert torch.allclose(env_r.slope_nm_per_rad_s[::4], torch.tensor(1.63))
    w0 = env_r.zero_load_torque_nm / env_r.slope_nm_per_rad_s
    assert float(w0.min()) >= 18.0 - 1e-4

    # Unified MuJoCo NumPy helper matches PyTorch exactly.
    params = load_unified_params(REAL2SIM_V30_PROFILE)
    np_out = apply_high_speed_envelope_np(
        torque.numpy(), vel.numpy(), params["leg_plant"]["high_speed_envelope"])
    np.testing.assert_allclose(np_out, out.numpy(), atol=1e-5)
    assert params["chassis_calibration"]["target_total_mass_kg"] == 23.0
    assert params["chassis_calibration"]["base_com_offset_m"] == [-0.003, 0.0, 0.0]


def test_v30_guards_close_reward_loopholes():
    from test_wheelbipe_active_jump_v29 import setup
    from test_wheelbipe_jump_v8 import tick

    def run_synthetic(start, force_pair, push_ticks, rebound=False, reach_height=False):
        s, o, l = setup(name=REAL2SIM_V30_PROFILE)
        s.handover_active.zero_()
        orig = o.observe

        def observe(*args, **kwargs):
            wf = args[5]
            if float(wf[0, 0]) == 150.0:
                wf[:] = torch.tensor(force_pair)
            return orig(*args, **kwargs)

        o.observe = observe
        i = 0
        tot = {}

        def step(**kw):
            nonlocal i
            if i % 4 == 0:
                o.begin_interval()
            age = s.delay + start + i * 0.005
            tick(s, o, age=age, **kw)
            if i % 4 == 3:
                wheel = torch.zeros(100, 2, 3)
                wheel[:, :, 2] = -kw.get("length", 0.38)
                terms = o.reward_terms(
                    age, torch.full((100,), kw.get("height", 0.5)),
                    torch.full((100,), kw["vz"]), wheel, 0.02)
                for k, val in terms.items():
                    tot[k] = tot.get(k, 0.0) + float(val[l].mean()) * 0.02
            i += 1

        for _ in range(push_ticks):
            step(clear=0.0, force=300.0, vz=2.0, speed=7.0)
        for k in range(8):
            step(com_z=0.42 + k * 0.005, vz=2.0 - k * 0.05)
        for k in range(27):
            step(length=0.23, com_z=0.50 + k * 0.004, height=0.59, vz=1.5 - k * 0.05)
        if reach_height:
            step(vz=0.0, length=0.20, height=0.70, com_z=0.70, clear=0.38)
        else:
            step(vz=0.0, length=0.23, height=0.63, com_z=0.62, clear=0.30)
        for _ in range(10):
            step(vz=-0.5, length=0.23, clear=0.08, height=0.52)
        for _ in range(8):
            step(vz=-1.0, length=0.34, clear=0.04, height=0.49)
        for k in range(62):
            if rebound and 4 <= k < 7:
                step(vz=0.5, length=0.30, height=0.35, force=0.0, clear=0.03)
            else:
                step(vz=0.0, length=0.34 if k == 0 else 0.30, height=0.305, force=230.0, clear=0.0)
        return o, l, tot

    # 1. Single 5 ms physics tick cannot unlock valid push-off.
    o1, l1, _ = run_synthetic(0.39, [150.0, 150.0], push_ticks=1)
    assert not bool(o1.sequence.values["supported_launch"][l1].any())
    assert not bool(o1.succeeded[l1].any())

    # 2. Single-side weak support (297/3 N) cannot unlock push-off.
    o2, l2, _ = run_synthetic(0.39, [297.0, 3.0], push_ticks=8)
    assert not bool(o2.sequence.values["supported_launch"][l2].any())
    assert not bool(o2.succeeded[l2].any())

    # 3. Delayed push-off (530 ms > 450 ms max_push_start_s) cannot pass launch gate.
    o3, l3, _ = run_synthetic(0.53, [150.0, 150.0], push_ticks=8)
    assert not bool(o3.sequence.values["supported_launch"][l3].any())
    assert not bool(o3.succeeded[l3].any())

    # 4. Legitimate bilateral push (8 ticks = 40 ms >= 25 ms, >0.12 BW/side, >1.0 N*s/side) passes basic!
    o4, l4, tot4 = run_synthetic(0.39, [150.0, 150.0], push_ticks=8, rebound=False, reach_height=False)
    assert bool(o4.sequence.values["supported_launch"][l4].all())
    assert bool(o4.sequence.values["buffer_paid"][l4].all())
    assert bool(o4.succeeded[l4].all())
    # High-jump curriculum is cleanly separated from basic success!
    assert not bool(o4.sequence.values["height_reached"][l4].any())
    o4.sequence.record_outcomes(o4, torch.ones(100, dtype=torch.bool), torch.zeros(100, dtype=torch.bool))
    metrics = o4.sequence.metrics()
    assert float(metrics["JumpSequence/jump/basic_success_fraction"]) == pytest.approx(1.0)
    assert float(metrics["JumpSequence/jump/curriculum_success_fraction"]) == pytest.approx(0.0)

    # 5. Rebound inside buffer window blocks deferred buffer_bonus payment!
    o5, l5, tot5 = run_synthetic(0.39, [150.0, 150.0], push_ticks=8, rebound=True)
    assert bool(o5.sequence.values["rebounded"][l5].all())
    assert not bool(o5.sequence.values["buffer_paid"][l5].any())
    assert tot5["jump_milestones"] < tot4["jump_milestones"] - 0.5


@pytest.mark.parametrize("key,value", [
    ("peak_fraction", .17), ("rear_fraction", 1.), ("start_s", -.1),
    ("end_s", .7), ("extension_rate_rad_s", [4., 4.]), ("full_load_bw", float("nan"))])
def test_invalid_transfer(key, value):
    with pytest.raises(ValueError):
        validate_transfer({**stress_config(), key: value})


def test_signed_sampling_preserves_nominal_and_global_rng():
    amplitude = torch.ones(1024, 1)
    amplitude[::4] = 0.
    state = torch.get_rng_state()
    draw = sample_transfer(stress_config(), amplitude, 173)
    assert torch.equal(state, torch.get_rng_state())
    assert torch.equal(draw, sample_transfer(stress_config(), amplitude, 173))
    assert not draw[::4].any()
    assert -.16 <= draw.min() < -.14 and .14 < draw.max() <= .16


def test_bilateral_support_and_load_transfer_limits():
    effort = torch.tensor([[-30., 30., 30., -30.]]).repeat(10, 1)
    velocity = torch.zeros_like(effort)
    velocity[1] = effort[1] / 5.
    support = torch.full((10, 2), 100.)
    support[2:4] = torch.tensor([[0., 0.], [100., 0.]])
    elapsed = torch.full((10,), .38)
    elapsed[4:6] = torch.tensor([.05, .50])
    fraction = torch.full((10,), .16)
    fraction[6] = 0.
    strength = torch.ones_like(effort)
    strength[7] = torch.tensor([1.16, .84, 1.16, .84])
    effort[8] = 40.
    effort[9] = 0.
    result = transfer_effort(stress_config(), effort, velocity, support, torch.full((10,), 230.),
                             elapsed, fraction, strength, .16)
    torch.testing.assert_close(result[0], effort[0] * strength[7])
    torch.testing.assert_close(result[1], effort[1] * strength[7].flip(0))
    assert torch.equal(result[2:8], effort[2:8])
    assert result.abs().max() <= 40. and not result[9].any()
