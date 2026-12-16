"""CPU regressions for V28 full-curriculum real2sim, dual-gain PD, tuck/jump, and stability shaping."""
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil

import pytest
import torch

from wheeled_tasks.chassis.full_robot_v202 import FullRobotV202
from wheeled_tasks.chassis.gas_spring_compensation import GasSpringCompensation
from wheeled_tasks.wheelbipe_port import real2sim
from wheeled_tasks.wheelbipe_port.control import JumpPdScheduler, validate_jump_pd_schedule
from wheeled_tasks.wheelbipe_port.mixed_curriculum import JumpObserver, TaskSchedule, reward_names
from wheeled_tasks.wheelbipe_port.model import BUNDLE
from wheeled_tasks.wheelbipe_port.stability_rewards import stability_reward_terms, validate_stability_rewards
from wheeled_tasks.wheelbipe_port.training_profile import (
    REAL2SIM_V25_PROFILE, REAL2SIM_V28_PROFILE, configure_profile, phase_for_update, specification,
)
from test_wheelbipe_foundation_profile import fake_cfg

ROOT = Path(__file__).resolve().parents[1]
V28_CONTRACT = "contracts/wheelbipe_real2sim_v28.json"


def test_v28_real2sim_contract_joint_fit_timing_and_ekf():
    spec = real2sim.load(V28_CONTRACT, ROOT)
    assert spec["schema"] == real2sim.V28_COUPLED_SCHEMA
    assert spec["physics_dt_s"] == pytest.approx(0.005)
    model = spec["coupled_leg_model"]
    source = json.loads((ROOT / "model/leg_joint_20261214/bench_source.json").read_text())
    for key in (
        "armature_kg_m2", "static_friction_nm", "dynamic_friction_nm", "viscous_friction_nm_s_per_rad",
        "spring_force_scale", "spring_slider_friction_n", "spring_slider_damping_n_s_per_m",
        "spring_correction_knots_m", "spring_correction_n",
    ):
        assert model[key] == source[key]

    eff = real2sim.loaded_torque_efficiency_nominal(spec, "cpu")
    torch.testing.assert_close(eff, torch.ones(1, 6))
    assert spec["chassis_calibration"]["target_total_mass_kg"] == pytest.approx(23.0)
    assert spec["chassis_calibration"]["base_com_offset_m"] == [-0.02, 0.0, 0.0]
    assert spec["ground_friction_range"] == [0.2, 0.55]

    p = spec["leg_feedback"]["real_parameters"]
    assert p["feedback_age_ms"] == {"nominal": 1.5, "range": [0.5, 5.0]}
    assert p["actuation_delay_ms"] == {"nominal": 1.5, "range": [0.5, 12.0]}
    assert p["torque_time_constant_ms"] == {"nominal": [2.5, 2.5, 2.5, 2.5], "range": [1.0, 7.0]}
    assert p["policy_action_delay_ms"] == {"nominal": 5.0, "range": [0.0, 20.0]}
    assert spec["wheel_ground_dynamics"]["extra_actuation_delay_ms"] == {"nominal": 2.0, "range": [0.0, 12.0]}
    assert spec["wheel_ground_dynamics"]["torque_deadband_nm"] == {"nominal": 0.15, "range": [0.05, 0.25]}
    assert spec["imu_ekf"]["enabled"] is True
    assert spec["imu_ekf"]["model"] == "bmi088_ekf_200hz_v1"
    assert spec["imu_ekf"]["gyro_filter_stages"] == 2
    assert spec["imu_ekf"]["gyro_filter_tau_ms"] == {"nominal": 0.5, "range": [0.0, 4.0]}
    assert spec["imu_ekf"]["observation_delay_ms"] == {"nominal": 2.75, "range": [1.5, 8.0]}
    assert spec["imu_ekf"]["ekf_process_noise"] == {"nominal": 0.0002, "range": [0.0001, 0.0006]}
    assert spec["imu_ekf"]["ekf_measurement_noise"] == {"nominal": 0.5, "range": [0.25, 4.0]}
    assert spec["imu_ekf"]["sensor_position_body_m"] == [0.0, 0.0, -0.124]


@pytest.mark.parametrize("tamper", ["symmetrize_true", "bad_imu_ekf_model", "bad_imu_ekf_delay"])
def test_v28_real2sim_rejects_invalid_joint_fit_or_ekf(tmp_path, tamper):
    shutil.copytree(ROOT / "model/leg_joint_20261214", tmp_path / "model/leg_joint_20261214")
    shutil.copytree(ROOT / "model/gas_spring_20261112", tmp_path / "model/gas_spring_20261112")
    shutil.copytree(ROOT / "model/wheelbipe_port_v202", tmp_path / "model/wheelbipe_port_v202")
    shutil.copytree(ROOT / "model/wheel_leg_v2.0.2/friction_v1/isaac", tmp_path / "model/wheel_leg_v2.0.2/friction_v1/isaac")
    (tmp_path / "contracts").mkdir()

    contract = json.loads((ROOT / V28_CONTRACT).read_text())
    if tamper == "symmetrize_true":
        contract["symmetrize_coupled_plant"] = True
    elif tamper == "bad_imu_ekf_model":
        contract["imu_ekf"]["model"] = "unknown_ekf"
    elif tamper == "bad_imu_ekf_delay":
        contract["imu_ekf"]["observation_delay_ms"] = {"nominal": 2.0, "range": [0.5, 25.0]}
    (tmp_path / V28_CONTRACT).write_text(json.dumps(contract))
    with pytest.raises(ValueError):
        real2sim.load(V28_CONTRACT, tmp_path)


def test_v28_joint_fit_spring_force_matches_bench_curve():
    spec = real2sim.load(V28_CONTRACT, ROOT)
    gas = spec["gas_spring_plant"]
    cfg = json.loads((BUNDLE / "runtime.json").read_text())["v5_control"]["gas_spring_compensation"]
    cfg.update(model_file=gas["model_path"], model_sha256=gas["model_sha256"])
    plant = GasSpringCompensation(cfg, root=ROOT, device="cpu")
    force = real2sim.JointFitSpringForce(spec["coupled_leg_model"], "cpu")
    x = torch.tensor([[0.0, 0.0], [0.036451597, 0.051868858], [0.08, 0.08]])
    expected = torch.tensor([[252.76715, 270.08860], [397.65759, 473.04867], [638.83816, 663.57445]])
    actual = force(plant, x, torch.tensor(gas["force_scale"]), torch.tensor(gas["force_offset_n"]))
    torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.0)


def test_v28_jump_pd_scheduler_smooth_ramp_reset_and_v5_control():
    v28 = specification(REAL2SIM_V28_PROFILE)
    schedule_cfg = validate_jump_pd_schedule(v28["control"]["jump_pd_schedule"])
    sched = JumpPdScheduler((40.0, 45.0), (1.8, 1.8), schedule_cfg, 2, "cpu", 0.005)
    kp0, kd0 = sched.current_gains()
    torch.testing.assert_close(kp0[0, 0], torch.tensor([40.0, 45.0]))
    torch.testing.assert_close(kd0[0, 0], torch.tensor([1.8, 1.8]))

    # Ramp env 0 up for 10 ticks (0.05 s = half of 0.10 s ramp_up_s); env 1 stays inactive.
    mask = torch.tensor([True, False])
    for _ in range(10):
        kp_mid, kd_mid = sched.step(mask)
    assert float(sched.blend[0]) == pytest.approx(0.5, abs=1e-5)
    assert float(sched.blend[1]) == pytest.approx(0.0, abs=1e-5)
    torch.testing.assert_close(kp_mid[0, 0], torch.tensor([52.5, 52.5]))
    torch.testing.assert_close(kd_mid[0, 0], torch.tensor([2.0, 1.8]))
    torch.testing.assert_close(kp_mid[1, 0], torch.tensor([40.0, 45.0]))

    # Finish ramp-up in 10 more ticks -> full jump gains (65, 60) / (2.2, 1.8).
    for _ in range(10):
        kp_hi, kd_hi = sched.step(mask)
    assert float(sched.blend[0]) == pytest.approx(1.0)
    torch.testing.assert_close(kp_hi[0, 0], torch.tensor([65.0, 60.0]))
    torch.testing.assert_close(kd_hi[0, 0], torch.tensor([2.2, 1.8]))

    # Verify V5Control applies per-env gains cleanly without altering default settings.
    ctrl, _ = FullRobotV202().components(2, "cpu")
    ctrl.set_leg_pd_gains((40.0, 45.0), (1.8, 1.8))
    q = ctrl.nominal[None].repeat(2, 1)
    dq = torch.zeros_like(q)
    legs = q[:, [0, 1, 3, 4]] + 0.1
    wheels = torch.zeros(2, 2)
    tau = ctrl.motor_efforts(q, dq, legs, wheels, apply_gas_compensation=False, leg_kp=kp_hi, leg_kd=kd_hi)
    # Env 0 has (65, 60)*0.1 = (6.5, 6.0); Env 1 has (40, 45)*0.1 = (4.0, 4.5).
    torch.testing.assert_close(tau[0, [0, 1, 3, 4]], torch.tensor([6.5, 6.0, 6.5, 6.0]))
    torch.testing.assert_close(tau[1, [0, 1, 3, 4]], torch.tensor([4.0, 4.5, 4.0, 4.5]))

    # Ramp down 20 ticks (0.10 s = half of 0.20 s ramp_down_s), then reset env 0.
    for _ in range(20):
        sched.step(torch.tensor([False, False]))
    assert float(sched.blend[0]) == pytest.approx(0.5, abs=1e-5)
    sched.reset(torch.tensor([0]))
    assert float(sched.blend[0]) == pytest.approx(0.0)


def test_v28_profile_parameters_scaling_and_v25_untouched():
    v25 = specification(REAL2SIM_V25_PROFILE)
    v28 = specification(REAL2SIM_V28_PROFILE)
    assert v25["total_updates"] == 20000
    assert v28["total_updates"] == 25000
    assert v28["tasks"] == v25["tasks"]
    assert v28["task_fractions"] == v25["task_fractions"]
    assert v25["control"]["leg_kp_nm_per_rad"] == {"hip": 65.0, "knee": 60.0}
    assert v28["control"]["leg_kp_nm_per_rad"] == {"hip": 40.0, "knee": 45.0}
    assert v28["control"]["jump_pd_schedule"]["leg_kp_nm_per_rad"] == {"hip": 65.0, "knee": 60.0}
    assert v25["control"]["tuck_spring_compensation"]["gain"] == pytest.approx(0.75)
    assert v28["control"]["tuck_spring_compensation"]["gain"] == pytest.approx(0.90)
    assert v28["control"]["tuck_spring_compensation"]["cap_nm"] == pytest.approx(18.0)

    # 5-phase schedule with restored smooth u=1800 height [0.26, 0.38] and 2.7 m/s at u=12000.
    assert [p["start_update"] for p in v28["phases"]] == [0, 1800, 5000, 9000, 12000]
    assert v28["phases"][1]["height_range_m"] == [0.26, 0.38]
    assert v28["phases"][2]["height_range_m"] == [0.23, 0.42]
    assert v28["phases"][-1]["vx_max_m_s"] == pytest.approx(2.7)

    # Jump & tuck contract checks.
    j = v28["jump"]
    assert j["release_height_m"] == pytest.approx(0.39)
    assert j["apex_start_m"] == [0.47, 0.50]
    assert j["apex_final_m"] == [0.49, 0.55]
    assert j["tuck_target_delta_m"] == pytest.approx(0.17)
    assert j["minimum_bilateral_tuck_delta_m"] == pytest.approx(0.11)
    assert j["air_tuck_scale"] == pytest.approx(6.0)
    assert j["landing_extension_delta_m"] == pytest.approx(0.04)
    assert j["air_alignment_x_offset_m"] == pytest.approx(-0.02)
    assert j["pre_jump_height_range_m"] == [0.25, 0.36]
    assert j["sequence_objective"]["minimum_flight_com_rise_m"] == pytest.approx(0.08)
    assert j["moving_jump"]["maximum_vx_m_s"] == pytest.approx(2.0)
    assert j["moving_jump"]["fraction"] == pytest.approx(0.65)
    assert j["moving_jump"]["speed_range_m_s"] == [0.5, 2.0]

    # Course scaling scales every V28 milestone consistently.
    scaled = specification(REAL2SIM_V28_PROFILE, 2500)
    assert scaled["total_updates"] == 2500
    assert [p["start_update"] for p in scaled["phases"]] == [0, 180, 500, 900, 1200]
    assert scaled["spin_curriculum"]["ramp"] == [700, 1450]
    assert scaled["jump"]["moving_jump"]["start_update"] == 300
    assert scaled["jump"]["moving_jump"]["full_update"] == 1100
    assert scaled["jump"]["pre_jump_height_start_update"] == 180

    # configure_profile registers dual PD, real2sim v28, and all 4 stability rewards.
    cfg = fake_cfg()
    configure_profile(cfg, REAL2SIM_V28_PROFILE)
    assert cfg.port_real2sim["schema"] == real2sim.V28_COUPLED_SCHEMA
    assert cfg.port_leg_kp == (40.0, 45.0)
    assert cfg.port_leg_kd == (1.8, 1.8)
    assert cfg.port_jump_pd_schedule["leg_kp_nm_per_rad"] == {"hip": 65.0, "knee": 60.0}
    assert cfg.port_tuck_spring_compensation["gain"] == pytest.approx(0.90)
    for name in (
        "still_pitch_rate", "straight_yaw_hold", "spin_wide_tracking", "jump_pitch_rate",
        "roll_rate_ringing", "leg_diff_action_rate",
    ):
        assert name in reward_names(v28)
        assert name in cfg.rewards
    assert "roll_damping" not in v25 and "roll_gain_regularization" not in v25
    assert "roll_gain_regularization" in v28


def test_v28_moving_height_wave_spin_ramp_pre_jump_height_and_moving_jump():
    v28 = specification(REAL2SIM_V28_PROFILE)
    schedule = TaskSchedule(512, "cpu", 107, v28)

    # Pre-jump height: at u=0 (<1800) stays 0.305; at u=5000 spans [0.25, 0.36].
    jump_mask = schedule.mask("jump")
    air_mask = schedule.mask("airborne")
    schedule.reset(torch.arange(512), 0)
    assert torch.allclose(schedule.pre_jump_height[jump_mask], torch.full((int(jump_mask.sum()),), 0.305))

    schedule.reset(torch.arange(512), 5000)
    pre_h = schedule.pre_jump_height[jump_mask]
    assert float(pre_h.min()) >= 0.25 - 1e-6 and float(pre_h.max()) <= 0.36 + 1e-6
    assert float(pre_h.std()) > 0.02
    assert torch.allclose(schedule.pre_jump_height[air_mask], torch.full((int(air_mask.sum()),), 0.305))

    # Crouch reference is C0 continuous at t=0 from pre_jump_height -> crouch_height_m=0.25.
    ref0 = schedule.reference(schedule.delay)
    torch.testing.assert_close(ref0["height"][jump_mask], pre_h, atol=1e-5, rtol=0.0)
    ref_crouch_end = schedule.reference(schedule.delay + v28["jump"]["crouch_seconds"])
    torch.testing.assert_close(
        ref_crouch_end["height"][jump_mask],
        torch.full_like(pre_h, v28["jump"]["crouch_height_m"]),
        atol=1e-4, rtol=0.0,
    )

    # Moving & spinning height waves (~40% active in [0.20, 0.35] Hz).
    motion_mask = schedule.mask("forward") | schedule.mask("reverse") | schedule.mask("turn")
    spin_mask = schedule.mask("spin")
    assert 0.25 < float(schedule.wave_active[motion_mask].float().mean()) < 0.55
    assert 0.20 < float(schedule.wave_active[spin_mask].float().mean()) < 0.60
    assert not bool(schedule.wave_active[schedule.mask("stand") | jump_mask | air_mask].any())
    active_freqs = schedule.wave_freq_hz[schedule.wave_active]
    assert float(active_freqs.min()) >= 0.20 - 1e-6 and float(active_freqs.max()) <= 0.35 + 1e-6

    ph5000 = dict(phase_for_update(5000, v28), completed_update=5000)
    _, h_t0 = schedule.update_commands(torch.zeros(512), ph5000)
    _, h_t1 = schedule.update_commands(torch.full((512,), 0.8), ph5000)
    wave_envs = schedule.wave_active & motion_mask
    assert float((h_t1[wave_envs] - h_t0[wave_envs]).abs().mean()) > 0.02
    assert float(h_t1[wave_envs].min()) >= 0.23 - 1e-5 and float(h_t1[wave_envs].max()) <= 0.42 + 1e-5

    # Spin ramp from u=7000 to u=14500 up to 3.5*pi.
    def max_spin_at(update):
        schedule.next_sample.zero_()
        ph = dict(phase_for_update(update, v28), completed_update=update)
        cmd, _ = schedule.update_commands(torch.zeros(512), ph)
        return float(cmd[spin_mask, 2].abs().max())

    assert max_spin_at(7000) <= math.pi + 1e-4
    assert math.pi < max_spin_at(10750) < 3.5 * math.pi
    assert 3.0 * math.pi < max_spin_at(14500) <= 3.5 * math.pi + 1e-4

    # High-speed moving jumps at u=12000: ~65% moving in [0.5, 2.0] m/s.
    schedule.reset(torch.arange(512), 12000)
    ph12000 = dict(phase_for_update(12000, v28), completed_update=12000)
    cmd12, _ = schedule.update_commands(torch.zeros(512), ph12000)
    jvx = cmd12[jump_mask, 0].abs()
    moving_frac = float((jvx > 1e-4).float().mean())
    assert 0.55 <= moving_frac <= 0.75
    assert float(jvx[jvx > 1e-4].min()) >= 0.5 - 1e-5
    assert float(jvx.max()) <= 2.0 + 1e-5 and float(jvx.max()) > 1.5


def test_v28_air_alignment_com_offset_and_stability_rewards():
    v28 = specification(REAL2SIM_V28_PROFILE)
    schedule = TaskSchedule(64, "cpu", 7, v28)
    obs = JumpObserver(schedule, 0.005, torch.full((64,), 23.0))
    obs.flown.fill_(True)
    obs.landed.zero_()
    age = schedule.delay + 0.65
    height = torch.full((64,), 0.48)
    vz = torch.zeros(64)

    wheel_zero = torch.zeros(64, 2, 3)
    wheel_zero[:, :, 2] = -0.25
    wheel_com = wheel_zero.clone()
    wheel_com[:, :, 0] = -0.02

    obs.reward_terms(age, height, vz, wheel_zero, 0.02)
    align_zero = obs.last_air_alignment.clone()
    obs.reward_terms(age, height, vz, wheel_com, 0.02)
    align_com = obs.last_air_alignment.clone()
    jmask = schedule.mask("jump")
    assert float(align_com[jmask].mean()) > float(align_zero[jmask].mean())
    assert float(align_com[jmask].mean()) == pytest.approx(1.0, abs=1e-5)

    # Validate stability_reward_terms across 5 synthetic lanes.
    stab_cfg = validate_stability_rewards(v28["stability_rewards"])
    age_s = torch.full((5,), 1.0)
    command = torch.tensor([
        [0.0, 0.0, 0.0],    # 0: stand still
        [2.7, 0.0, 0.0],    # 1: high-speed straight
        [2.7, 0.0, 1.0],    # 2: turning (straight_yaw_hold must be 0)
        [0.0, 0.0, 10.5],   # 3: 100 rpm spin
        [1.5, 0.0, 0.0],    # 4: jump push/flight
    ])
    body_omega = torch.tensor([
        [0.0, 1.0, 0.0],    # 0: pitching while standing
        [0.0, 0.0, 0.3],    # 1: yaw drift at 2.7 m/s
        [0.0, 0.0, 1.0],    # 2: intentional turn
        [0.0, 0.0, 7.0],    # 3: 3.5 rad/s below 10.5 rad/s spin target
        [0.0, -2.0, 0.0],   # 4: pitching backward in jump
    ])
    pitch_deg = torch.tensor([0.0, 0.0, 0.0, 0.0, 6.0])
    terms = stability_reward_terms(
        stab_cfg,
        age=age_s,
        command=command,
        body_omega=body_omega,
        pitch_deg=pitch_deg,
        stand_or_height_mask=torch.tensor([True, False, False, False, False]),
        spin_mask=torch.tensor([False, False, False, True, False]),
        jump_push_flight_mask=torch.tensor([False, False, False, False, True]),
        jump_active_mask=torch.tensor([False, False, False, False, True]),
    )
    assert float(terms["still_pitch_rate"][0]) == pytest.approx(1.0)
    assert float(terms["still_pitch_rate"][1:].abs().max()) == 0.0
    assert float(terms["straight_yaw_hold"][1]) == pytest.approx(4.0)
    assert float(terms["straight_yaw_hold"][2]) == 0.0
    assert float(terms["spin_wide_tracking"][3]) == pytest.approx(math.exp(-1.0), abs=1e-5)
    assert float(terms["spin_wide_tracking"][0]) == 0.0
    # Backward jump pitch (wy=-2 -> 2*4=8, pitch=6 deg -> ((6-2)/4)^2=1 -> total 9).
    assert float(terms["jump_pitch_rate"][4]) == pytest.approx(9.0)
    # Forward pitch at same magnitude (+2 rad/s, -6 deg) gets strictly smaller cost (4 < 9).
    terms_fwd = stability_reward_terms(
        stab_cfg,
        age=age_s,
        command=command,
        body_omega=torch.tensor([[0.0, 0.0, 0.0]] * 4 + [[0.0, 2.0, 0.0]]),
        pitch_deg=torch.tensor([0.0, 0.0, 0.0, 0.0, -6.0]),
        stand_or_height_mask=torch.tensor([True, False, False, False, False]),
        spin_mask=torch.tensor([False, False, False, True, False]),
        jump_push_flight_mask=torch.tensor([False, False, False, False, True]),
        jump_active_mask=torch.tensor([False, False, False, False, True]),
    )
    assert float(terms_fwd["jump_pitch_rate"][4]) == pytest.approx(4.0)


def test_v28_roll_damping_bandpass_diff_action_and_gating():
    from wheeled_tasks.wheelbipe_port.roll_damping import RollDampingObjectives

    v28 = specification(REAL2SIM_V28_PROFILE)
    obj = RollDampingObjectives(v28["roll_damping"], 3, 0.005, 0.02, "cpu")
    signs = torch.tensor([1.0, -1.0])
    cmd = torch.zeros(3, 3)
    height = torch.full((3,), 0.305)
    fz = torch.full((3, 2), 110.0)
    # Env 0: symmetric squat + 9.5 Hz omega_x; Env 1: anti-symmetric roll + 0.5 Hz omega_x; Env 2: jump (ready=False).
    ready = torch.tensor([True, True, False])
    tick = 0
    ring_tail = torch.zeros(3)
    diff_tail = torch.zeros(3)
    for step in range(40):
        a = 0.5 if step % 2 == 0 else -0.5
        raw = torch.tensor([
            [a, a * 0.6, -a, -a * 0.6],   # symmetric: l_sign*a - r_sign*(-a) == 0
            [a, a * 0.6, a, a * 0.6],     # anti-symmetric: l_sign*a - r_sign*(+a) == 2a
            [a, a * 0.6, a, a * 0.6],     # gated off by ready=False
        ])
        obj.begin_interval(cmd, height, raw, signs)
        for _ in range(4):
            t = tick * 0.005
            wx = torch.tensor([
                math.sin(2.0 * math.pi * 9.5 * t),
                math.sin(2.0 * math.pi * 0.5 * t),
                math.sin(2.0 * math.pi * 9.5 * t),
            ])
            obj.observe(wx, fz, ready)
            tick += 1
        terms = obj.reward_terms()
        if step >= 20:
            ring_tail += terms["roll_rate_ringing"]
            diff_tail += terms["leg_diff_action_rate"]
        obj.record(torch.ones(3, dtype=torch.bool))

    # Symmetric env 0 has strictly zero differential action cost; env 1 is positive; gated env 2 is zero.
    assert float(diff_tail[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(diff_tail[1]) > 5.0
    assert float(diff_tail[2]) == 0.0
    # 9.5 Hz ringing on env 0 dominates 0.5 Hz drift on env 1; gated env 2 is zero.
    assert float(ring_tail[0]) > 10.0 * float(ring_tail[1])
    assert float(ring_tail[2]) == 0.0

    # First step immediately after reset produces zero differential action cost.
    obj.reset(torch.tensor([1]))
    obj.begin_interval(cmd, height, torch.ones(3, 4), signs)
    assert float(obj.diff_cost[1]) == 0.0
    metrics = obj.take_metrics()
    assert float(metrics["RollDamping/eligible_feedback_samples"]) > 0.0
    assert float(metrics["RollDamping/5.5-14Hz/roll_rate_rms"]) > 0.2


def test_v28_roll_gain_regularization_coexists_with_ppo_and_advantage():
    from importlib.metadata import PackageNotFoundError, version
    try:
        installed = version("rsl-rl-lib")
    except PackageNotFoundError:
        installed = None
    if installed != "2.3.3":
        pytest.skip("Native V28 PPO runs with pinned RSL-RL 2.3.3")
    from rsl_rl.algorithms import PPO
    from rsl_rl.modules import ActorCritic
    import torch.nn as nn
    from wheeled_tasks.wheelbipe_port.advantage import attach_task_advantage_normalization
    from wheeled_tasks.wheelbipe_port.roll_gain_regularization import attach_roll_gain_regularization

    v28 = specification(REAL2SIM_V28_PROFILE)
    tasks = ("stand", "jump")
    roles = torch.tensor([0, 0, 0, 1], dtype=torch.long)

    def make_linear_ppo(leg_weight: float):
        policy = ActorCritic(175, 10, 6, actor_hidden_dims=[8], critic_hidden_dims=[8])
        lin = nn.Linear(175, 6, bias=False)
        with torch.no_grad():
            lin.weight.zero_()
            lin.weight[:4, 4] = leg_weight
        policy.actor = nn.Sequential(lin)
        ppo = PPO(
            policy, num_learning_epochs=1, num_mini_batches=1, gamma=0.99, lam=0.95,
            learning_rate=1e-2, value_loss_coef=0.0, entropy_coef=0.0,
        )
        ppo.init_storage("rl", 4, 4, [175], [10], [6])
        return ppo

    # Case 1: gain above target (0.8 * 0.5 = 0.40 > 0.12) -> exact loss, only actor weight changes.
    torch.manual_seed(0)
    ppo = make_linear_ppo(0.8)
    attach_task_advantage_normalization(ppo, roles, tasks, v28["advantage_normalization"])
    cfg = deepcopy(v28["roll_gain_regularization"])
    cfg["ordinary_tasks"] = ["stand"]
    cfg["batch_size"] = 16
    native_step = ppo.optimizer.step
    metrics = attach_roll_gain_regularization(ppo, roles, tasks, cfg)
    assert type(ppo) is PPO

    st = ppo.storage
    with torch.inference_mode():
        st.observations.zero_()
        st.observations[:, :, 9] = -1.0   # upright
        st.observations[:, :, 28] = 1.0   # ordinary mode
        st.observations[0, 0, 28] = 0.0   # excluded: jump mode
        st.observations[1, 0, 9] = -0.5   # excluded: tilted > 20 deg
        st.dones.fill_(1)
        st.step = 4
        ppo.compute_returns(torch.zeros(4, 10))
        # Zero out PPO advantages so only the regularizer drives actor.weight[:, 4].
        st.advantages.zero_()
        ppo.policy.update_distribution(st.observations)
        st.actions_log_prob.copy_(ppo.policy.get_actions_log_prob(st.actions).unsqueeze(-1))
        st.mu.copy_(ppo.policy.action_mean)
        st.sigma.copy_(ppo.policy.action_std)
    w_before = ppo.policy.actor[0].weight[:, 4].detach().clone()
    critic_before = [p.detach().clone() for p in ppo.policy.critic.parameters()]
    std_before = ppo.policy.std.detach().clone()
    ppo.update()
    assert ppo.optimizer.step == native_step
    # 3 stand envs * 4 steps - 2 excluded = 10 eligible samples (env 3 is jump).
    assert metrics["RollGainReg/eligible_samples"] == pytest.approx(10.0)
    assert metrics["RollGainReg/leg_gain_rms"] == pytest.approx(0.40, abs=1e-4)
    assert metrics["RollGainReg/wheel_gain_rms"] == pytest.approx(0.0, abs=1e-6)
    expected_loss = 0.05 * (0.40 ** 2 - 0.12 ** 2)
    assert metrics["RollGainReg/loss"] == pytest.approx(expected_loss, abs=1e-5)
    # Regularizer shrank the excessive omega_x -> leg slope while leaving critic & std untouched.
    w_after = ppo.policy.actor[0].weight[:, 4].detach()
    assert torch.isfinite(w_after).all()
    assert float(w_after[:4].abs().mean()) < float(w_before[:4].abs().mean())
    for p_before, p_after in zip(critic_before, ppo.policy.critic.parameters(), strict=True):
        torch.testing.assert_close(p_after.detach(), p_before)
    torch.testing.assert_close(ppo.policy.std.detach(), std_before)

    # Case 2: zero actor gain (delta == 0) -> zero loss, finite weights, no NaN gradient.
    ppo_zero = make_linear_ppo(0.0)
    metrics_zero = attach_roll_gain_regularization(ppo_zero, roles, tasks, cfg)
    stz = ppo_zero.storage
    with torch.inference_mode():
        stz.observations.zero_()
        stz.observations[:, :, 9] = -1.0
        stz.observations[:, :, 28] = 1.0
        stz.step = 4
        stz.advantages.zero_()
        ppo_zero.policy.update_distribution(stz.observations)
        stz.actions_log_prob.copy_(ppo_zero.policy.get_actions_log_prob(stz.actions).unsqueeze(-1))
        stz.mu.copy_(ppo_zero.policy.action_mean)
        stz.sigma.copy_(ppo_zero.policy.action_std)
    w_zero_before = ppo_zero.policy.actor[0].weight.detach().clone()
    ppo_zero.update()
    assert metrics_zero["RollGainReg/loss"] == 0.0
    torch.testing.assert_close(ppo_zero.policy.actor[0].weight.detach(), w_zero_before)

    # Case 3: asymmetric LH-only wx gain, high gy gain, and static bias above vs below deadband.
    from wheeled_tasks.wheelbipe_port.roll_gain_regularization import _build_mirror_maps
    op, osgn, ap, asgn = _build_mirror_maps(5, 35, torch.device("cpu"))
    x_rand = torch.randn(8, 175)
    xm = x_rand.index_select(1, op) * osgn
    torch.testing.assert_close(xm.index_select(1, op) * osgn, x_rand)
    a_rand = torch.randn(8, 6)
    am = a_rand.index_select(1, ap) * asgn
    torch.testing.assert_close(am.index_select(1, ap) * asgn, a_rand)

    def make_biased_ppo(lh_w: float, gy_w: float, lh_bias: float):
        policy = ActorCritic(175, 10, 6, actor_hidden_dims=[8], critic_hidden_dims=[8])
        lin = nn.Linear(175, 6, bias=True)
        with torch.no_grad():
            lin.weight.zero_()
            lin.bias.zero_()
            lin.weight[0, 4] = lh_w       # LH only -> asymmetric wx
            lin.weight[:4, 8] = gy_w      # constant gravity_y on newest frame
            lin.bias[0] = lh_bias         # static LH bias
        policy.actor = nn.Sequential(lin)
        p = PPO(policy, num_learning_epochs=1, num_mini_batches=1, gamma=0.99, lam=0.95,
                learning_rate=1e-2, value_loss_coef=0.0, entropy_coef=0.0)
        p.init_storage("rl", 4, 4, [175], [10], [6])
        return p

    def fill_standing(p):
        s = p.storage
        with torch.inference_mode():
            s.observations.zero_()
            s.observations[:, :, 9] = -1.0
            s.observations[:, :, 28] = 1.0
            s.step = 4
            s.advantages.zero_()
            p.policy.update_distribution(s.observations)
            s.actions_log_prob.copy_(p.policy.get_actions_log_prob(s.actions).unsqueeze(-1))
            s.mu.copy_(p.policy.action_mean)
            s.sigma.copy_(p.policy.action_std)

    # Small static bias (0.03 < 0.08 deadband) produces zero loss (free for real gas-spring trim).
    p_trim = make_biased_ppo(0.0, 0.0, 0.03)
    m_trim = attach_roll_gain_regularization(p_trim, roles, tasks, cfg)
    fill_standing(p_trim)
    p_trim.update()
    assert m_trim["RollGainReg/loss"] == 0.0

    # Large LH-only wx gain (0.40), gy gain (2.0 > 1.0), and static bias (0.20 > 0.08) all trigger & shrink.
    p_asym = make_biased_ppo(0.8, 2.0, 0.20)
    m_asym = attach_roll_gain_regularization(p_asym, roles, tasks, cfg)
    fill_standing(p_asym)
    wb = p_asym.policy.actor[0].weight.detach().clone()
    bb = p_asym.policy.actor[0].bias.detach().clone()
    p_asym.update()
    assert m_asym["RollGainReg/leg_gain_max_axis"] == pytest.approx(0.40, abs=1e-4)
    assert m_asym["RollGainReg/lr_diff_gain_rms"] == pytest.approx(0.40 / math.sqrt(2.0), abs=1e-4)
    assert m_asym["RollGainReg/gy_leg_gain_rms"] == pytest.approx(2.0, abs=1e-4)
    assert m_asym["RollGainReg/static_lr_asym_rms"] == pytest.approx(0.20 / math.sqrt(2.0), abs=1e-4)
    assert m_asym["RollGainReg/loss"] > 0.01
    assert float(p_asym.policy.actor[0].weight[0, 4].abs()) < float(wb[0, 4].abs())
    assert float(p_asym.policy.actor[0].weight[:4, 8].abs().mean()) < float(wb[:4, 8].abs().mean())
    assert float(p_asym.policy.actor[0].bias[0].abs()) < float(bb[0].abs())


def test_v28_per_side_leg_delay_and_relaxed_roll_reward():
    torch.manual_seed(12)
    s28 = real2sim.load(V28_CONTRACT, ROOT)
    s25 = real2sim.load("contracts/wheelbipe_real2sim_v25.json", ROOT)
    assert s28["leg_feedback"]["real_parameters"]["per_side_delay"] is True
    assert not s25["leg_feedback"]["real_parameters"].get("per_side_delay", False)

    t25 = real2sim.LegFeedbackTiming(s25, 16, "cpu", 0.005, torch.ones(16, 1))
    assert t25.age_ms.shape == (16, 1) and t25.act_ms.shape == (16, 1)

    t28_nom = real2sim.LegFeedbackTiming(s28, 16, "cpu", 0.005, torch.zeros(16, 1))
    assert t28_nom.age_ms.shape == (16, 4) and t28_nom.act_ms.shape == (16, 4)
    torch.testing.assert_close(t28_nom.age_ms, torch.full((16, 4), 1.5))
    torch.testing.assert_close(t28_nom.act_ms, torch.full((16, 4), 1.5))

    t28 = real2sim.LegFeedbackTiming(s28, 64, "cpu", 0.005, torch.ones(64, 1))
    torch.testing.assert_close(t28.age_ms[:, 0], t28.age_ms[:, 1])
    torch.testing.assert_close(t28.age_ms[:, 2], t28.age_ms[:, 3])
    torch.testing.assert_close(t28.act_ms[:, 0], t28.act_ms[:, 1])
    torch.testing.assert_close(t28.act_ms[:, 2], t28.act_ms[:, 3])
    assert float((t28.age_ms[:, 0] - t28.age_ms[:, 2]).abs().mean()) > 0.5
    assert float((t28.act_ms[:, 0] - t28.act_ms[:, 2]).abs().mean()) > 1.0

    # Verify independent L (0 tick) vs R (2 ticks) torque interpolation without cross-talk.
    t_one = real2sim.LegFeedbackTiming(s28, 1, "cpu", 0.005, torch.zeros(1, 1))
    t_one.actuation_ticks = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
    t_one.torque_decay = None
    out1 = t_one.actuate(torch.tensor([[10.0, 10.0, 20.0, 20.0]]))
    torch.testing.assert_close(out1, torch.tensor([[10.0, 10.0, 0.0, 0.0]]))
    t_one.actuate(torch.tensor([[0.0, 0.0, 0.0, 0.0]]))
    out3 = t_one.actuate(torch.tensor([[0.0, 0.0, 0.0, 0.0]]))
    torch.testing.assert_close(out3, torch.tensor([[0.0, 0.0, 20.0, 20.0]]))

    # Verify V28 roll-angle reward stiffness stays relaxed near V23 (< 1500 / rad^2 vs V25 3282).
    v28 = specification(REAL2SIM_V28_PROFILE)
    assert v28["reward_overrides"]["flat_orientation_x_exp"] == pytest.approx(1.0)
    assert v28["terrain_reward_weights"]["level_roll"] == pytest.approx(-0.6)
    assert v28["level"]["roll_deadband_deg"] == pytest.approx(1.5)
    assert v28["level"]["roll_scale_deg"] == pytest.approx(2.0)
    k_roll = 64.0 + 200.0 * 1.0 + 2.0 * 0.6 / (math.radians(2.0) ** 2)
    assert 1000.0 < k_roll < 1500.0


def test_v28_delay_sweep_helpers():
    import importlib.util
    import numpy as np

    script = ROOT / "scripts/evaluate_wheelbipe_delay_sweep.py"
    spec = importlib.util.spec_from_file_location("eval_delay_sweep", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.parse_delay_list("15, 0, 10, 10") == [0, 10, 15]
    cases = mod.build_delay_cases([0, 10], ["cmd", "torque", "imu", "all"])
    assert len(cases) == 5 and cases[0]["name"] == "nominal_0ms"
    assert cases[-1] == dict(name="all_10ms", channel="all", extra_ms=10, cmd_ms=10, torque_ms=10, imu_ms=10)

    fs = 200.0
    t = np.arange(int(fs * 10.0)) / fs
    sig_in = 1.4 * np.sin(2.0 * np.pi * 9.5 * t)
    rms_in, pk_in = mod.hann_band_rms_and_peak(sig_in, fs, (8.0, 12.0))
    assert rms_in == pytest.approx(1.4 / math.sqrt(2.0), rel=0.02)
    assert pk_in == pytest.approx(9.5, abs=0.15)
    rms_out, _ = mod.hann_band_rms_and_peak(1.4 * np.sin(2.0 * np.pi * 2.0 * t), fs, (8.0, 12.0))
    assert rms_out < 0.01

    # Linear policy responding strictly to newest-frame omega_x (slot 4, scale 0.5) with gain 0.40 on legs.
    def linear_policy(obs):
        wx = obs[:, 4] / 0.5
        out = np.zeros((obs.shape[0], 6), dtype=np.float32)
        out[:, :4] = (0.40 * wx)[:, None]
        out[:, 4:6] = (0.20 * wx)[:, None]
        return out

    res = mod.measure_open_loop_wx_gain(linear_policy, mod.default_standing_base_frame())
    for key in ("0.1", "1", "2"):
        assert res["by_amplitude"][key]["leg_rms_gain"] == pytest.approx(0.40, rel=0.02)
        assert res["by_amplitude"][key]["wheel_rms_gain"] == pytest.approx(0.20, rel=0.02)

