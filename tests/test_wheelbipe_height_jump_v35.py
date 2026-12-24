"""V35 height-invariant jump curriculum, adaptive crouch reference, and crouch-before-push guards."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from wheeled_tasks.wheelbipe_port.jump_objectives import JumpPhysics
from wheeled_tasks.wheelbipe_port.mixed_curriculum import (
    JumpObserver, TaskSchedule, reward_names, validate,
)
from wheeled_tasks.wheelbipe_port.scenario_evaluation import scenario_grid, scenario_override
from wheeled_tasks.wheelbipe_port.training_profile import (
    REAL2SIM_V34_PROFILE, REAL2SIM_V35_PROFILE, specification,
)


def test_v35_contract_inheritance_scaling_and_validation():
    v34 = specification(REAL2SIM_V34_PROFILE)
    v35 = specification(REAL2SIM_V35_PROFILE)
    validate(v34)
    validate(v35)
    for key in ("task_fractions", "control", "real2sim", "high_jump", "fast_forward_jump",
                "gimbal_scan", "spin_course", "body_ringing", "pitch_wheel_gain_regularization"):
        assert v35[key] == v34[key]
    assert v34["bump"]["reflex_reward"].get("mode", "forward_swing") == "forward_swing"
    assert "scaled_during_window" not in v34["bump"]
    assert "no_fork" in v34["bump"]["suppressed_during_window"]
    assert v35["bump"]["reflex_reward"]["mode"] == "active_suspension"
    assert v35["bump"]["reflex_reward"]["lift_bonus"] > v35["bump"]["reflex_reward"]["mount_bonus"]
    assert v35["bump"]["scaled_during_window"] == {"no_fork": 0.35, "no_fork_square": 0.35}
    assert "no_fork" not in v35["bump"]["suppressed_during_window"]
    assert "no_fork_square" not in v35["bump"]["suppressed_during_window"]
    assert "leg_diff_action_rate" in v35["bump"]["suppressed_during_window"]
    assert v35["bump"]["success"] == {"max_tilt_deg": 6.5, "min_speed_ratio": 0.55, "max_height_dev_m": 0.04}
    assert v35["terrain_reward_weights"]["bump_level"] == pytest.approx(-0.4)
    assert v35["terrain_reward_weights"]["bump_body_vz"] == pytest.approx(-3.0)
    assert v34["terrain_reward_weights"]["bump_level"] == pytest.approx(-0.25)
    assert v34["terrain_reward_weights"]["bump_body_vz"] == pytest.approx(-2.0)
    assert v34["step_down"]["support_recovery"].get("mode", "legacy") == "legacy"
    assert v35["step_down"]["support_recovery"]["mode"] == "active_suspension"
    assert v35["step_down"]["window_after_landing_s"] == pytest.approx(0.7)
    assert v35["step_down"]["calm"]["tilt_deg"] == pytest.approx(4.5)
    assert v35["step_down"]["success"]["max_window_tilt_deg"] == pytest.approx(8.0)
    assert v35["terrain_reward_weights"]["step_down_body_height"] == pytest.approx(-2.2)
    assert v35["terrain_reward_weights"]["step_down_leg_reach"] == pytest.approx(-2.2)
    assert v35["terrain_reward_weights"]["step_down_vertical_speed"] == pytest.approx(-1.0)
    assert v35["terrain_reward_weights"]["step_down_level"] == pytest.approx(-2.0)
    assert v34["terrain_reward_weights"]["step_down_body_height"] == pytest.approx(-1.0)
    assert v34["terrain_reward_weights"]["step_down_leg_reach"] == pytest.approx(-1.5)
    assert v34["terrain_reward_weights"]["step_down_vertical_speed"] == pytest.approx(-0.35)
    assert v34["jump"]["pre_jump_height_range_m"] == [0.25, 0.36]
    assert "crouch_profile" not in v34["jump"]
    assert "crouch_course" not in v34["jump"]["active_sequence"]
    assert "jump_crouch_stability" not in reward_names(v34)

    j = v35["jump"]
    assert j["pre_jump_height_range_m"] == [0.23, 0.42]
    assert j["pre_jump_height_start_update"] == 1800
    assert j["pre_jump_height_full_update"] == 7500
    assert j["pre_jump_reset_to_height"] is True
    assert j["outcome_seconds"] == pytest.approx(4.7)
    assert j["crouch_profile"]["extra_seconds_per_m"] == pytest.approx(1.75)
    assert "jump_crouch_stability" in reward_names(v35)

    half = specification(REAL2SIM_V35_PROFILE, 12500)
    assert half["jump"]["pre_jump_height_start_update"] == 900
    assert half["jump"]["pre_jump_height_full_update"] == 3750
    assert half["jump"]["active_sequence"]["air_course"]["strict_push_ramp"] == [4000, 7000]

    bad = specification(REAL2SIM_V35_PROFILE)
    bad["jump"]["pre_jump_height_range_m"] = [0.20, 0.46]
    with pytest.raises(ValueError, match="pre_jump_height_range_m"):
        validate(bad)

    bad_bump_mode = specification(REAL2SIM_V35_PROFILE)
    bad_bump_mode["bump"]["reflex_reward"]["mode"] = "unknown_mode"
    with pytest.raises(ValueError, match="bump.reflex_reward"):
        validate(bad_bump_mode)

    bad_bump_scale = specification(REAL2SIM_V35_PROFILE)
    bad_bump_scale["bump"]["scaled_during_window"]["no_fork"] = 1.5
    with pytest.raises(ValueError, match="bump.scaled_during_window"):
        validate(bad_bump_scale)

    bad_sd_mode = specification(REAL2SIM_V35_PROFILE)
    bad_sd_mode["step_down"]["support_recovery"]["mode"] = "bad_mode"
    with pytest.raises(ValueError, match="step-down support"):
        validate(bad_sd_mode)

    bad_sd_drop = specification(REAL2SIM_V35_PROFILE)
    bad_sd_drop["step_down"]["support_recovery"]["premature_drop_multiplier"] = 0.5
    with pytest.raises(ValueError, match="active_suspension"):
        validate(bad_sd_drop)


def test_v35_pre_jump_height_ramp_sampling_and_adaptive_crouch_reference():
    spec = specification(REAL2SIM_V35_PROFILE)
    s = TaskSchedule(2048, "cpu", 107, spec)
    ids = torch.arange(len(s.role))
    jump = s.mask("jump")

    # Early updates stay at nominal 0.305 m before ramp opens.
    s.reset(ids, 1799)
    assert torch.allclose(s.pre_jump_height[jump], torch.full((int(jump.sum()),), 0.305))

    # Full ramp covers [0.23, 0.42] with explicit high-stance and preset focus.
    s.reset(ids, 7500)
    pre_h = s.pre_jump_height[jump]
    assert pre_h.min().item() == pytest.approx(0.23, abs=1e-4)
    assert pre_h.max().item() == pytest.approx(0.42, abs=1e-4)
    assert (pre_h >= 0.35).float().mean().item() >= 0.35
    assert ((pre_h - 0.42).abs() < 1e-5).any()
    assert ((pre_h - 0.23).abs() < 1e-5).any()

    # Verify height-adaptive crouch duration, C0 continuity, peak acceleration, and handover shift.
    test_heights = torch.tensor([0.23, 0.25, 0.305, 0.36, 0.39, 0.42])
    j_ids = jump.nonzero().flatten()[:len(test_heights)]
    s.pre_jump_height[j_ids] = test_heights
    s.delay[j_ids] = 1.0
    s.apex[j_ids] = 0.55
    s.handover_active[j_ids] = False

    crouch_h, crouch_s = s.crouch_timing()
    assert torch.allclose(crouch_h[j_ids], torch.tensor([0.23, 0.25, 0.25, 0.25, 0.25, 0.25]))
    expected_s = torch.tensor([0.35, 0.35, 0.35, 0.35 + 0.055 * 1.75, 0.35 + 0.085 * 1.75, 0.35 + 0.115 * 1.75])
    assert torch.allclose(crouch_s[j_ids], expected_s, atol=1e-5)

    # Cubic peak downward acceleration a_max = 6 * dh / T^2 must stay <= 3.5 m/s^2 (~0.36 g) at all heights.
    dh = (test_heights - crouch_h[j_ids]).clamp_min(0.)
    a_peak = 6. * dh / crouch_s[j_ids].square()
    assert (a_peak <= 3.5).all()

    # Reference is C0 continuous at t=0 and t=crouch_s across all heights.
    ref0 = s.reference(s.delay)
    assert torch.allclose(ref0["height"][j_ids], test_heights, atol=1e-5)
    ref_end_crouch = s.reference(s.delay + crouch_s - 1e-5)
    ref_start_push = s.reference(s.delay + crouch_s + 1e-5)
    assert torch.allclose(ref_end_crouch["height"][j_ids], crouch_h[j_ids], atol=1e-4)
    assert torch.allclose(ref_start_push["height"][j_ids], crouch_h[j_ids], atol=1e-4)
    assert ref_start_push["push"][j_ids].all()

    # Post-jump handover duration automatically shifts by extra crouch time for high stances.
    spec_ho = specification(REAL2SIM_V35_PROFILE)
    spec_ho["jump"]["post_jump_handover"]["fraction"] = 1.0
    spec_ho["jump"]["post_jump_handover"]["request_duration_range_s"] = [1.5, 1.5]
    s_ho = TaskSchedule(256, "cpu", 107, spec_ho)
    s_ho.reset(torch.arange(256), 10000)
    ho_j = s_ho.mask("jump")
    _, cs_ho = s_ho.crouch_timing()
    expected_ho = 1.5 + (cs_ho[ho_j] - 0.35).clamp_min(0.)
    assert torch.allclose(s_ho.handover_duration[ho_j], expected_ho, atol=1e-5)


def test_v35_crouch_course_blocks_premature_push_rewards_loaded_crouch_and_gates_late():
    spec = specification(REAL2SIM_V35_PROFILE)
    s = TaskSchedule(32, "cpu", 107, spec)
    ids = torch.arange(len(s.role))
    jump = s.mask("jump")
    assert jump.any()
    mass = torch.full_like(s.height, 23.)
    o = JumpObserver(s, .005, mass)
    z = torch.zeros_like(s.height)
    gravity = torch.stack((z, z, z - 1.), 1)
    legs = torch.full((len(z), 2), .36)

    def run_high_jump(update, *, do_crouch, unload_during_crouch=False, push_early=False):
        s.reset(ids, update)
        s.pre_jump_height[jump] = 0.42
        s.delay[jump] = 1.0
        s.apex[jump] = 0.55
        s.handover_active[:] = False
        o.reset(ids)
        _, crouch_s = s.crouch_timing()
        tc = float(crouch_s[jump][0])  # ~0.55125 s
        crouch_stab_total = torch.zeros_like(z)
        milestone_total = torch.zeros_like(z)
        push_total = torch.zeros_like(z)
        release_total = torch.zeros_like(z)

        # Phase 1: Crouch interval (0..tc-0.08s = ~0.47s -> 90 ticks)
        for step in range(90):
            o.begin_interval()
            age = s.delay + step * .005
            frac = step / 89.
            h_now = (0.42 - 0.17 * frac) if do_crouch else 0.42
            vz_now = z + (0.6 if push_early else (-0.35 if do_crouch else 0.0))
            side_f = 0.08 * 23. * 9.81 if unload_during_crouch else 0.40 * 23. * 9.81
            fz = torch.full((len(z), 2), side_f)
            physics = JumpPhysics(z + h_now, vz_now, fz, torch.full((len(z), 4), 25.),
                                  torch.full((len(z), 4), 5.), z + h_now - .12,
                                  pitch_rate=z, wheel_body_x=torch.zeros(len(z), 2),
                                  pitch_momentum=z, forward_speed=z)
            o.observe(age, z + h_now, torch.stack((z, z, vz_now), 1), gravity,
                      torch.zeros(len(z), 2), fz, z, leg_lengths=legs, physics=physics)
            v = o.sequence.values
            crouch_stab_total += v["interval_crouch_stability"]
            milestone_total += v["interval_milestones"]
            push_total += v["interval_push_payment"]

        if push_early:
            return dict(push_early_total=push_total[jump].mean().item(),
                        push_duration=o.sequence.values["push_duration"][jump].mean().item())

        # Phase 2: Push starting around t = tc - 0.03 s (~0.52 s, well past legacy 0.45 s limit!)
        for step in range(16):
            o.begin_interval()
            age = s.delay + (tc - 0.03) + step * .005
            h_now = (0.25 if do_crouch else 0.42) + 0.008 * step
            vz_now = z + 0.10 * (step + 1)
            fz = torch.full((len(z), 2), 360.)
            physics = JumpPhysics(z + h_now, vz_now, fz, torch.full((len(z), 4), 32.),
                                  torch.full((len(z), 4), 6.), z + h_now - .12,
                                  pitch_rate=z, wheel_body_x=torch.zeros(len(z), 2),
                                  pitch_momentum=z, forward_speed=z)
            o.observe(age, z + h_now, torch.stack((z, z, vz_now), 1), gravity,
                      torch.zeros(len(z), 2), fz, z, leg_lengths=legs, physics=physics)
            push_total += o.sequence.values["interval_push_payment"]

        # Phase 3: Liftoff confirmation (10 ticks in air)
        for step in range(10):
            o.begin_interval()
            age = s.delay + (tc + 0.055) + step * .005
            vz_now = z + 1.5
            physics = JumpPhysics(z + 0.45, vz_now, torch.zeros(len(z), 2), torch.zeros(len(z), 4),
                                  torch.zeros(len(z), 4), z + 0.25, pitch_rate=z,
                                  wheel_body_x=torch.zeros(len(z), 2), pitch_momentum=z, forward_speed=z)
            o.observe(age, z + 0.45, torch.stack((z, z, vz_now), 1), gravity,
                      torch.full((len(z), 2), .10), torch.zeros(len(z), 2), z,
                      leg_lengths=legs, physics=physics)
            release_total += o.sequence.values["interval_release_bonus"]
            push_total += o.sequence.values["interval_push_payment"]

        v = o.sequence.values
        o.sequence.record_outcomes(o, jump, torch.zeros_like(jump))
        logs = o.sequence.metrics()
        return dict(
            flown=bool(o.flown[jump].all()),
            crouch_progress=v["crouch_progress"][jump].mean().item(),
            crouch_min_h=v["crouch_min_height"][jump].mean().item(),
            crouch_min_load=v["crouch_min_load_bw"][jump].mean().item(),
            milestone=milestone_total[jump].mean().item(),
            crouch_stab=crouch_stab_total[jump].mean().item(),
            push=push_total[jump].mean().item(),
            release=release_total[jump].mean().item(),
            logs=logs,
        )

    # 1) Premature push during crouch earns zero push payment and zero push_duration.
    early = run_high_jump(14000, do_crouch=False, push_early=True)
    assert early["push_early_total"] == 0.
    assert early["push_duration"] == 0.

    # 2) Loaded full crouch from 0.42 m -> push at ~0.52 s (> legacy 0.45 s) confirms flight & full rewards.
    good = run_high_jump(14000, do_crouch=True, unload_during_crouch=False)
    assert good["flown"] is True
    assert good["crouch_progress"] == pytest.approx(1.0)
    assert good["crouch_min_h"] == pytest.approx(0.25, abs=0.005)
    assert good["milestone"] == pytest.approx(1.0)
    assert good["crouch_stab"] == pytest.approx(0.0)
    assert good["logs"]["JumpSequence/jump/high_stance_flown_fraction"].item() == pytest.approx(1.0)
    assert good["logs"]["JumpSequence/jump/high_stance_crouch_progress_mean"].item() == pytest.approx(1.0)

    # 3) Free-fall unloading during crouch is penalized via jump_crouch_stability.
    unloaded = run_high_jump(14000, do_crouch=True, unload_during_crouch=True)
    assert unloaded["crouch_stab"] < -0.5
    assert unloaded["crouch_min_load"] < 0.12

    # 4) Late stage (u=14000, strict=1): skipping crouch cuts release bonus to 25%.
    skipped_late = run_high_jump(14000, do_crouch=False)
    assert skipped_late["crouch_progress"] == pytest.approx(0.0)
    assert skipped_late["milestone"] == pytest.approx(0.0)
    assert skipped_late["release"] == pytest.approx(good["release"] * 0.25, rel=1e-4)

    # 5) Cold-start (u=0, strict=0): skipping crouch still retains full release gradient (no deadlock).
    good_early = run_high_jump(0, do_crouch=True)
    skipped_early = run_high_jump(0, do_crouch=False)
    assert skipped_early["release"] == pytest.approx(good_early["release"], rel=1e-4)

    # 6) Already-low stance (0.23 m) gets crouch_progress=1 without double-paying crouch milestone.
    s.reset(ids, 14000)
    s.pre_jump_height[jump] = 0.23
    s.delay[jump] = 1.0
    o.reset(ids)
    o.begin_interval()
    fz = torch.full((len(z), 2), 0.45 * 23. * 9.81)
    physics = JumpPhysics(z + 0.23, z, fz, torch.zeros(len(z), 4), torch.zeros(len(z), 4),
                          z + 0.11, pitch_rate=z, wheel_body_x=torch.zeros(len(z), 2),
                          pitch_momentum=z, forward_speed=z)
    o.observe(s.delay + 0.01, z + 0.23, torch.zeros(len(z), 3), gravity,
              torch.zeros(len(z), 2), fz, z, leg_lengths=legs, physics=physics)
    assert o.sequence.values["crouch_progress"][jump].mean().item() == pytest.approx(1.0)
    assert o.sequence.values["interval_milestones"][jump].mean().item() == pytest.approx(0.0)


def test_v35_observer_compiles_fullgraph_without_breaks():
    spec = specification(REAL2SIM_V35_PROFILE)
    s = TaskSchedule(32, "cpu", 107, spec)
    s.reset(torch.arange(32), 14000)
    mass = torch.full_like(s.height, 23.)
    o = JumpObserver(s, .005, mass)
    compiled = torch.compile(o.observe, fullgraph=True, dynamic=False)
    z = torch.zeros_like(s.height)
    gravity = torch.stack((z, z, z - 1.), 1)
    fz = torch.full((len(z), 2), 120.)
    legs = torch.full((len(z), 2), .30)
    physics = JumpPhysics(z + 0.30, z, fz, torch.zeros(len(z), 4), torch.zeros(len(z), 4),
                          z + 0.18, pitch_rate=z, wheel_body_x=torch.zeros(len(z), 2),
                          pitch_momentum=z, forward_speed=z)
    for k in range(3):
        o.begin_interval()
        compiled(s.delay + 0.01 * k, z + 0.30, torch.zeros(len(z), 3), gravity,
                 torch.zeros(len(z), 2), fz, z, leg_lengths=legs, physics=physics)
    assert o.sequence.values["crouch_started"][s.mask("jump")].all()


def test_v35_height_jump_evaluation_grid_and_header_generator():
    spec = specification(REAL2SIM_V35_PROFILE)
    grid = scenario_grid("height_jump", tasks=spec["tasks"])
    assert len(grid) == 6 * 2 * 3
    heights = {cell["height"] for cell in grid}
    assert heights == {0.23, 0.25, 0.305, 0.36, 0.39, 0.42}
    cell = next(c for c in grid if c["height"] == 0.42 and c["apex"] == 0.705 and c["command"][0] == 0.0)
    patch, count = scenario_override(spec, cell, 8)
    assert count == 8 + len(spec["tasks"]) - 1
    assert patch["evaluation"]["cell"]["height"] == 0.42

    root = Path(__file__).resolve().parents[1]
    gas_bytes = (root / "model/wheel_leg_v2.0.2/friction_v1/isaac/gas_spring_model.json").read_bytes()
    gas = json.loads(gas_bytes)
    import hashlib
    mod_spec = importlib.util.spec_from_file_location("gen_hdr", root / "scripts/generate_jump_policy_header.py")
    gen_hdr = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(gen_hdr)
    contract = dict(
        training_source_commit="0" * 40,
        deployment_contract_sha256="a" * 64,
        gas_model_sha256=hashlib.sha256(gas_bytes).hexdigest(),
        winding_bounds_rad=[
            [gas["sides"]["left"]["delta_rad"][0], gas["sides"]["left"]["delta_rad"][-1]],
            [gas["sides"]["right"]["delta_rad"][0], gas["sides"]["right"]["delta_rad"][-1]],
        ],
        real_state_soft_limits_rad=[-0.14, 1.42],
        command=dict(forward_limit_m_s=2.7, yaw_limit_rad_s=10.47, height_min_m=0.23, height_max_m=0.42, height_rate_m_s=0.66),
        control=dict(leg_kp_nm_per_rad=40.0, leg_kd_nm_s_per_rad=1.8, virtual_pair_overtravel_rad=0.2,
                     virtual_pair_overtravel_scope="jump-request",
                     tuck_spring_compensation=dict(mode="model", gain=0.9, cap_nm=18.0, error_on_rad=0.02, error_full_rad=0.1, inward_pd_full_nm=2.0)),
        request=dict(standing_height_m=0.305, crouch_height_m=0.25, release_height_m=0.39,
                     crouch_seconds=0.35, crouch_extra_seconds_per_m=1.75,
                     outcome_seconds=4.7, nominal_request_delay_s=0.9, apex_range_m=[0.42, 0.705], moving_vx_max_m_s=2.7),
    )
    header = gen_hdr.generate(contract, gas_bytes)
    assert "kCrouchExtraSecondsPerMeter = 1.75;" in header


def test_v35_low_crouch_standup_reset_contract_sampling_geometry_and_anchor_lock():
    import math
    from wheeled_tasks.wheelbipe_port.model import BUNDLE, TABLE, CollisionSupport, ResetLookup
    from wheeled_tasks.wheelbipe_port.terrain_objectives import PositionHold, TerrainObjectives

    v34 = specification(REAL2SIM_V34_PROFILE)
    v35 = specification(REAL2SIM_V35_PROFILE)
    assert "low_crouch_standup_reset" not in v34
    lcr = v35["low_crouch_standup_reset"]
    assert lcr["tasks"] == ["stand"]
    assert lcr["fraction"] == pytest.approx(0.5)
    assert lcr["leg_length_range_m"] == [0.162, 0.21]
    assert lcr["leg_angle_range_rad"] == [-0.12, 0.12]
    assert lcr["pitch_range_deg"] == [-5.0, 5.0]
    assert lcr["zero_initial_velocity"] is True
    assert lcr["immediate_position_hold"] is True

    # Validation rejects malformed settings.
    for key, bad_val in (("tasks", ["unknown_lane"]), ("fraction", 0.0),
                         ("leg_length_range_m", [0.10, 0.21]),
                         ("pitch_range_deg", [-40.0, 40.0])):
        bad = specification(REAL2SIM_V35_PROFILE)
        bad["low_crouch_standup_reset"][key] = bad_val
        with pytest.raises(ValueError, match="low_crouch_standup_reset"):
            validate(bad)

    # TaskSchedule samples 50% of stand lanes only from u=0; non-stand lanes untouched.
    s = TaskSchedule(2048, "cpu", 107, v35)
    ids = torch.arange(len(s.role))
    s.reset(ids, 0)
    stand = s.mask("stand")
    assert not s.standup_active[~stand].any()
    frac = s.standup_active[stand].float().mean().item()
    assert 0.40 <= frac <= 0.60
    active_ids = s.standup_active.nonzero().flatten()
    assert s.standup_immediate[active_ids].all()
    assert not s.standup_immediate[~s.standup_active].any()
    assert (s.standup_leg_length[active_ids] >= 0.162).all()
    assert (s.standup_leg_length[active_ids] <= 0.21).all()
    assert (s.standup_leg_angle[active_ids].abs() <= 0.12 + 1e-6).all()
    assert (s.standup_pitch_rad[active_ids].abs() <= math.radians(5.0) + 1e-6).all()

    # Exact wheel-cylinder ground_minimum_z leaves 2 mm wheel clearance and >15 mm belly clearance across corners.
    names = json.loads(TABLE.read_text())["joint_names"]
    spec_cad = json.loads((BUNDLE / "model_spec.json").read_text())
    bodies = {b["name"]: b for b in spec_cad["bodies"]}
    wheel_names = ("L_link3", "R_link3")
    cols = [bodies[n]["collisions"][0] for n in wheel_names]
    w_off = torch.tensor([[row[3] for row in c["origin"][:3]] for c in cols])
    w_ax = torch.tensor([[row[2] for row in c["origin"][:3]] for c in cols])
    w_rad = torch.tensor([c["radius"] for c in cols])
    w_hl = torch.tensor([c["length"] * 0.5 for c in cols])
    rl = ResetLookup(names, "cpu")
    cs = CollisionSupport(names, "cpu")
    for l_val in (0.162, 0.173, 0.21):
        for ang_val in (-0.12, 0.0, 0.12):
            for p_deg in (-5.0, 0.0, 5.0):
                p_rad = math.radians(p_deg)
                q = rl.sample(torch.tensor([[l_val, l_val]]), torch.tensor([[ang_val, ang_val]]))
                quat = torch.tensor([[math.cos(0.5 * p_rad), 0., math.sin(0.5 * p_rad), 0.]])
                gmin = cs.ground_minimum_z(q, quat, w_off, w_ax, w_rad, w_hl)
                base_min = cs.minimum_z(q, quat, body_names=("base_link",))
                root_z = -gmin.item() + 0.002
                assert 0.22 <= root_z <= 0.28
                assert (root_z + base_min.item()) >= 0.015

    # PositionHold locks anchor at t=0 for standup_immediate lanes while ordinary stand lanes still wait settle_s.
    hold = PositionHold(s)
    xy0 = torch.zeros(len(s.role), 2)
    cmd0 = torch.zeros(len(s.role), 3)
    hold.update(xy0, cmd0, 0.02, immediate=s.standup_immediate)
    assert hold.valid[active_ids].all()
    ordinary_stand = (stand & ~s.standup_active).nonzero().flatten()
    assert not hold.valid[ordinary_stand].any()
    xy1 = torch.zeros_like(xy0)
    xy1[:, 0] = 0.05
    hold.update(xy1, cmd0, 0.02, immediate=s.standup_immediate)
    terms = hold.reward_terms()
    assert (terms["position_drift"][active_ids] > 0.05).all()
    assert (terms["position_drift"][ordinary_stand] == 0.).all()

    # LowCrouchStandupObserver tracks episode drift/pitch/success and produces StandupReset/* TensorBoard tags.
    s_small = TaskSchedule(64, "cpu", 107, v35)
    s_small.reset(torch.arange(64), 0)
    mass = torch.full((64,), 23.)
    tobj = TerrainObjectives(s_small, 0.005, mass, max_leg_reach=torch.tensor([0.37, 0.37]))
    assert tobj.standup is not None
    standup_ids = s_small.standup_active.nonzero().flatten()
    assert len(standup_ids) >= 2
    xy = torch.zeros(64, 2)
    tobj.standup.observe(torch.zeros(64), xy, torch.full((64,), -0.06), torch.full((64,), 4.0))
    xy_moved = xy.clone()
    xy_moved[standup_ids[0], 0] = 0.03  # good (<= 0.08 m)
    xy_moved[standup_ids[1], 0] = 0.15  # drifted (> 0.08 m)
    tobj.standup.observe(torch.full((64,), 1.5), xy_moved, torch.full((64,), 0.01), torch.full((64,), 1.0))
    done = torch.zeros(64, dtype=torch.bool)
    done[standup_ids[:2]] = True
    tobj.standup.finish(done, torch.zeros_like(done))
    m = tobj.metrics()
    assert m["StandupReset/completed_episodes_total"].item() == pytest.approx(2.0)
    assert m["StandupReset/success_fraction"].item() == pytest.approx(0.5)
    assert m["StandupReset/drift_max_mean_m"].item() == pytest.approx(0.09)
    assert m["StandupReset/pitch_max_mean_deg"].item() == pytest.approx(4.0)

    # Normal stand evaluation does NOT trigger random low-crouch reset; low_standup suite DOES deterministically.
    stand_grid = scenario_grid("low_standup", tasks=v35["tasks"])
    assert len(stand_grid) == 3 * 3 * 3
    cell = stand_grid[0]
    patch, _ = scenario_override(v35, cell, 8)
    assert patch["evaluation"]["start_s"] == 0.0
    ev_spec = specification(REAL2SIM_V35_PROFILE)
    ev_spec.update(patch)
    s_ev = TaskSchedule(64, "cpu", 107, ev_spec)
    s_ev.reset(torch.arange(64), 20000)
    ev_stand = s_ev.mask("stand")
    assert s_ev.standup_active[ev_stand].all()
    assert torch.allclose(s_ev.standup_leg_length[ev_stand], torch.full((int(ev_stand.sum()),), cell["standup_leg_length_m"]))
    # Verify ordinary stand evaluation cell keeps standup_active=False.
    jr_stand = next(c for c in scenario_grid("jump_retention", tasks=v35["tasks"]) if c["kind"] == "stand")
    jr_patch, _ = scenario_override(v35, jr_stand, 8)
    jr_spec = specification(REAL2SIM_V35_PROFILE)
    jr_spec.update(jr_patch)
    s_jr = TaskSchedule(64, "cpu", 107, jr_spec)
    s_jr.reset(torch.arange(64), 20000)
    assert not s_jr.standup_active.any()


def test_v35_bump_active_suspension_beats_forward_swing_lag_and_sluggish_retract():
    from wheeled_tasks.wheelbipe_port.terrain_objectives import BumpObserver, TerrainObjectives

    spec = specification(REAL2SIM_V35_PROFILE)
    s = TaskSchedule(512, "cpu", 107, spec)
    s.reset(torch.arange(len(s.role)), 17000)
    t = s.terrain
    b_ids = t.ids["bump"]
    assert len(b_ids) > 0

    def run_strip(wheel_bx_mount, *, pitch_mount=-1.5, wy_top=0.1, lift_delay_s=0.06,
                  motor_work=True, stall_before=False):
        b = BumpObserver(s, .005)
        assert b.suspension is True
        b.reset(torch.arange(len(s.role)))
        z = torch.zeros_like(s.height)
        side = (t.strip_offsets[:, 0] < 0.).long()
        h = t.terrain_height.clamp_min(.02)
        base_reach = torch.full((len(z), 2), .28)
        tuck_total = torch.zeros_like(z)
        events_total = torch.zeros_like(z)
        level_total = torch.zeros_like(z)
        if stall_before:
            b.begin_interval()
            xy = torch.stack((torch.full((len(z), 2), -.1),
                              torch.tensor([.22, -.22]).expand(len(z), 2)), -1)
            b.observe(z + 4.5, xy, z, z, z + .05, z + .85, z, z,
                      leg_reach=base_reach, force_z=torch.full((len(z), 2), 110.),
                      leg_power=torch.zeros(len(z), 2), wheel_bottom=torch.zeros(len(z), 2),
                      wheel_body_x=torch.zeros(len(z), 2), pitch_rate=z, force_along=torch.zeros(len(z), 2))
            terms = b.reward_terms(z, z, z + .05, z + .85, z, .02)
            return b, terms["bump_tuck"] * .02, terms["bump_events"] * .02, terms["bump_level"] * .02

        steps = [
            # (age, x, tuck_frac, bot_frac, force_along, wheel_bx, pitch_deg, wy, ratio)
            (0.80, .70, 0.0, 0.0,   0.0, 0.00, 0.0,         0.0,    1.0),
            (0.90, .74, 0.0, 0.0, -25.0, -0.01, pitch_mount, 0.2,   0.9),
            (0.90 + lift_delay_s, .76, 0.9, 0.9, -15.0, -0.01, pitch_mount, 0.1, 0.9),
            (0.92 + lift_delay_s, .83, 0.9, 1.0,   0.0, wheel_bx_mount, pitch_mount, wy_top, 0.85),
            (1.10 + lift_delay_s, .96, 0.9, 1.0,   0.0, wheel_bx_mount * 0.5, pitch_mount * 0.5, wy_top, 0.85),
            (1.50 + lift_delay_s, 1.48, 0.0, 0.0,  0.0, 0.00, 0.0,         0.0,    1.0),
        ]
        for age_s, x_val, tf, bf, fa_val, wbx_val, pitch_val, wy_val, ratio_val in steps:
            b.begin_interval()
            xy = torch.stack((torch.full((len(z), 2), x_val),
                              torch.tensor([.22, -.22]).expand(len(z), 2)), -1)
            reach = base_reach.clone()
            wb = torch.zeros(len(z), 2)
            wbx = torch.zeros(len(z), 2)
            fa = torch.zeros(len(z), 2)
            power = torch.zeros(len(z), 2)
            fz = torch.full((len(z), 2), 110.)
            idx = torch.arange(len(z))
            reach[idx, side] = base_reach[idx, side] - tf * h
            wb[idx, side] = bf * h
            wbx[idx, side] = wbx_val
            fa[idx, side] = fa_val
            if motor_work and tf > 0.:
                power[idx, side] = 60.
            b.observe(z + age_s, xy, z, z + pitch_val, z + .85 * ratio_val, z + .85, z, z,
                      leg_reach=reach, force_z=fz, leg_power=power,
                      wheel_bottom=wb, wheel_body_x=wbx, pitch_rate=z + wy_val, force_along=fa)
            terms = b.reward_terms(z, z + pitch_val, z + .85 * ratio_val, z + .85, z, .02)
            tuck_total += terms["bump_tuck"] * .02
            events_total += terms["bump_events"] * .02
            level_total += terms["bump_level"] * .02
        return b, tuck_total, events_total, level_total

    # 1. Ideal active-suspension vertical spring vs forward-swing with pitch wobble.
    b_spring, tuck_spring, ev_spring, lvl_spring = run_strip(0.00, pitch_mount=-1.5, wy_top=0.1, lift_delay_s=0.06)
    b_swing, tuck_swing, _, lvl_swing = run_strip(0.07, pitch_mount=-5.0, wy_top=-0.9, lift_delay_s=0.06)
    b_lag, tuck_lag, _, _ = run_strip(-0.06, pitch_mount=-1.5, wy_top=0.1, lift_delay_s=0.06)
    b_slow, tuck_slow, _, _ = run_strip(0.00, pitch_mount=-1.5, wy_top=0.1, lift_delay_s=0.35)
    b_passive, _, _, _ = run_strip(0.00, motor_work=False)
    b_stall, _, ev_stall, _ = run_strip(0.00, stall_before=True)

    assert b_spring.strip_succeeded[b_ids, 0].all()
    assert not b_passive.strip_succeeded[b_ids, 0].any()
    assert (ev_spring[b_ids] == pytest.approx(1.0))
    assert (ev_stall[b_ids] == pytest.approx(-0.6))
    assert (b_stall.pre_stall_count[b_ids] == 1.).all()
    # Neutral vertical spring strictly beats forward-swinging and lagging behind on mount & total tuck reward.
    assert (b_spring.best_mount[b_ids, 0] > b_swing.best_mount[b_ids, 0] + .35).all()
    assert (tuck_spring[b_ids] > tuck_swing[b_ids] + .5).all()
    assert (b_spring.best_mount[b_ids, 0] > b_lag.best_mount[b_ids, 0] + .35).all()
    assert (tuck_spring[b_ids] > tuck_lag[b_ids]).all()
    # Crisp 60 ms retraction beats sluggish 350 ms retraction.
    assert (b_spring.best_lift[b_ids, 0] > b_slow.best_lift[b_ids, 0] + .15).all()
    assert (tuck_spring[b_ids] > tuck_slow[b_ids]).all()
    assert (b_spring.lift_done[b_ids, 0]).all()
    assert torch.allclose(b_spring.lift_time[b_ids, 0], torch.full((len(b_ids),), 0.06), atol=1e-4)
    # Peak fork diagnostic captures the 7 cm scissor on forward swing vs ~0 on vertical spring.
    assert (b_spring.peak_fork_x[b_ids, 0] < 0.015).all()
    assert (b_swing.peak_fork_x[b_ids, 0] > 0.065).all()
    # Tighter 1.5 deg deadband penalizes 5 deg wobble while staying near 0 for 1.5 deg flat ride.
    assert (lvl_spring[b_ids] == 0.).all()
    assert (lvl_swing[b_ids] > 0.05).all()

    # 2. Full TerrainObjectives.observe (including V35 active-suspension BumpObserver) compiles with fullgraph=True.
    s_c = TaskSchedule(64, "cpu", 107, spec)
    s_c.reset(torch.arange(64), 17000)
    mass = torch.full((64,), 23.)
    max_reach = torch.tensor([0.37, 0.37])
    o_eager = TerrainObjectives(s_c, .005, mass, max_leg_reach=max_reach)
    o_comp = TerrainObjectives(s_c, .005, mass, max_leg_reach=max_reach)
    compiled_observe = torch.compile(o_comp.observe, fullgraph=True, dynamic=False)
    jump_obs = JumpObserver(s_c, .005, mass)
    z = torch.zeros(64)
    gravity = torch.stack((z, z, z - 1.), 1)
    for k in range(3):
        age = z + 0.8 + 0.02 * k
        root_xy = torch.stack((z + 0.75 + 0.04 * k, z), -1)
        wheel_xy = torch.stack((torch.full((64, 2), 0.75 + 0.04 * k),
                                torch.tensor([.22, -.22]).expand(64, 2)), -1)
        bottom = torch.full((64, 2), 0.02 * k)
        support = torch.zeros(64, 2)
        fz = torch.full((64, 2), 110.)
        reach = torch.full((64, 2), 0.28 - 0.015 * k)
        power = torch.full((64, 2), 40.)
        wbx = torch.zeros(64, 2)
        fa = torch.full((64, 2), -15.)
        for obs, fn in ((o_eager, o_eager.observe), (o_comp, compiled_observe)):
            obs.begin_interval(age, root_xy, s_c.commands, jump_obs, 0.02)
            fn(age, root_xy, wheel_xy, bottom, support, fz, z + 0.32, z, gravity,
               z + 0.85, z + 0.85, z, z, z, jump_obs,
               leg_reach=reach, leg_power=power, wheel_body_x=wbx, pitch_rate=z, force_along=fa)
    assert torch.allclose(o_comp.bump.tuck_credit, o_eager.bump.tuck_credit, atol=1e-6)
    assert torch.allclose(o_comp.bump.best_mount, o_eager.bump.best_mount, atol=1e-6)
    assert torch.allclose(o_comp.bump.peak_fork_x, o_eager.bump.peak_fork_x, atol=1e-6)
    assert torch.allclose(o_comp.bump.lift_time, o_eager.bump.lift_time, atol=1e-6)


def test_v35_step_down_active_suspension_asymmetric_probe_dual_hold_and_upper_limit():
    from wheeled_tasks.wheelbipe_port.terrain_objectives import StepDownObserver, TerrainObjectives

    def make_case(rise=0.10):
        spec = specification(REAL2SIM_V35_PROFILE)
        s = TaskSchedule(128, "cpu", 107, spec)
        s.reset(torch.arange(128), 20000)
        lane = s.mask("step_down")
        s.terrain.terrain_height[lane] = rise
        s.height[lane] = 0.305
        obs = StepDownObserver(s, 0.005, torch.full((128,), 21.44), max_leg_reach=[0.3784, 0.3766])
        assert obs.active_suspension is True
        z = torch.zeros(128)
        cmd = torch.full((128,), 0.8)

        def step(age_s, *, beyond=(False, False), bottom=None, reach=(0.245, 0.245),
                 loads=(100., 100.), height=None, vz=0., tilt_deg=0., begin=True):
            if begin:
                obs.begin_interval()
            x = torch.tensor([2.1 if b else 1.5 for b in beyond]).expand(128, 2)
            xy = torch.stack((x, torch.zeros_like(x)), -1)
            sup = torch.where(x > 2.0, 0., rise)
            bot = sup if bottom is None else torch.tensor(bottom).expand(128, 2)
            r = torch.tensor(reach).expand(128, 2)
            fz = torch.tensor(loads).expand(128, 2)
            h = torch.full((128,), 0.305 + rise if height is None else height)
            obs.observe(z + age_s, xy, bot, sup, fz, h, z + vz, z, z + tilt_deg, cmd, cmd, z, leg_reach=r)
            return obs.reward_terms(z, z + tilt_deg, cmd, cmd, z + vz, 0.02)

        return s, obs, lane, step

    # 1. 10 cm slanted step-down: L leaves first and probes down while R stays on upper step,
    #    chassis stays flat at 0.405 m until BOTH wheels sustain 80 ms dual contact, then descends smoothly.
    _, obs, lane, step = make_case(rise=0.10)
    step(0.90)  # both on upper step (top_height = 0.405 m <= height_limit = 0.4266 m)
    assert obs.seen_top[lane].all()

    # Left wheel leaves edge first while right wheel stays on 10 cm step; left wheel reaches down to floor.
    t_l_dep = step(1.00, beyond=(True, False), bottom=(0.05, 0.10), reach=(0.295, 0.245), loads=(0., 100.), height=0.405)
    assert obs.wheel_departed[lane, 0].all() and not obs.wheel_departed[lane, 1].any()
    assert not obs.landed[lane].any() and not obs.dual_hold_done[lane].any()

    # Check single-wheel reach error is NOT halved compared to both-wheel identical 5 cm reach error.
    _, obs_both, lane_b, step_b = make_case(rise=0.10)
    step_b(0.90)
    t_both_dep = step_b(1.00, beyond=(True, True), bottom=(0.05, 0.05), reach=(0.295, 0.295), loads=(0., 0.), height=0.405)
    torch.testing.assert_close(t_l_dep["step_down_leg_reach"][lane], t_both_dep["step_down_leg_reach"][lane_b])

    # Left wheel touches lower ground with flat chassis (0.405 m) -> earns +0.35 first_touch_bonus,
    # while right leg stays shorter (0.245 m) on upper step and height/reach/vz costs stay ~0.
    t_l_touch = step(1.05, beyond=(True, False), bottom=(0.0, 0.10), reach=(0.345, 0.245), loads=(100., 100.), height=0.405)
    assert (t_l_touch["step_down_events"][lane] * 0.02 == pytest.approx(0.35))
    assert (t_l_touch["step_down_body_height"][lane] == pytest.approx(0.0, abs=1e-6))
    assert (t_l_touch["step_down_leg_reach"][lane] == pytest.approx(0.0, abs=1e-6))
    assert not obs.landed[lane].any()

    # Right wheel leaves and touches lower ground at t=1.20 -> earns second +0.35, landed=True,
    # but dual_hold_done stays False until continuous 0.08 s dual contact!
    t_r_touch = step(1.20, beyond=(True, True), bottom=(0.0, 0.0), reach=(0.345, 0.345), loads=(100., 100.), height=0.405)
    assert (t_r_touch["step_down_events"][lane] * 0.02 == pytest.approx(0.35))
    assert obs.landed[lane].all() and not obs.dual_hold_done[lane].any()

    # Simulate a brief single-wheel bounce at t=1.22 -> resets dual_hold_time to 0.
    step(1.22, beyond=(True, True), bottom=(0.0, 0.04), reach=(0.345, 0.305), loads=(100., 0.), height=0.405)
    assert (obs.dual_hold_time[lane] == 0.).all() and not obs.dual_hold_done[lane].any()

    # Now sustain 16 ticks (0.08 s) of dual contact at flat 0.405 m -> triggers dual_hold_done & +0.60 bonus.
    ev_hold_sum = torch.zeros_like(obs.top_height)
    for k in range(16):
        tk = step(1.23 + 0.005 * k, beyond=(True, True), bottom=(0.0, 0.0), reach=(0.345, 0.345),
                  loads=(100., 100.), height=0.405)
        ev_hold_sum += tk["step_down_events"] * 0.02
    assert obs.dual_hold_done[lane].all()
    assert (ev_hold_sum[lane] == pytest.approx(0.60))

    # After return_s=0.48 s smooth descent, target reaches 0.305 m with zero height cost.
    t_end = step(obs.descent_start_time[lane][0].item() + 0.48, beyond=(True, True),
                 bottom=(0.0, 0.0), reach=(0.245, 0.245), loads=(100., 100.), height=0.305)
    assert (t_end["step_down_body_height"][lane] == pytest.approx(0.0, abs=1e-6))

    # 2. Premature body drop before dual_hold_done gets penalized >1.8x vs equal upward error,
    #    and slashes touchdown milestone while blocking calm/stable_time before dual_hold_done.
    _, obs_drop, lane_d, step_d = make_case(rise=0.10)
    step_d(0.90)
    t_drop = step_d(1.05, beyond=(True, True), bottom=(0.0, 0.0), reach=(0.285, 0.285),
                    loads=(100., 100.), height=0.345, vz=-0.6, tilt_deg=6.0)
    _, obs_hi, lane_h, step_h = make_case(rise=0.10)
    step_h(0.90)
    t_hi = step_h(1.05, beyond=(True, True), bottom=(0.0, 0.0), reach=(0.365, 0.365),
                  loads=(100., 100.), height=0.465, vz=0.0, tilt_deg=0.0)
    assert (t_drop["step_down_body_height"][lane_d] > 1.7 * t_hi["step_down_body_height"][lane_h]).all()
    assert (t_drop["step_down_events"][lane_d] * 0.02 < 0.05).all()
    assert (obs_drop.stable_time[lane_d] == 0.).all()

    # 3. 24 cm slanted step-down respects upper-step mechanical minimum (0.24 + 0.233 = 0.473 m)
    #    while one wheel remains on the upper step, instead of forcing chassis down to 0.4266 m.
    _, obs_24, lane_24, step_24 = make_case(rise=0.24)
    step_24(0.90)  # top_height = 0.545 m
    step_24(1.00, beyond=(True, False), bottom=(0.15, 0.24), reach=(0.365, 0.245), loads=(0., 100.), height=0.545)
    t_24_hold = step_24(1.35, beyond=(True, False), bottom=(0.05, 0.24), reach=(0.365, 0.173),
                        loads=(0., 100.), height=0.473)
    assert (t_24_hold["step_down_body_height"][lane_24] == pytest.approx(0.0, abs=1e-4))
    assert not obs_24.both_departed[lane_24].any()

    # 4. Full TerrainObjectives.observe (active-suspension step_down + bump) compiles with fullgraph=True.
    spec = specification(REAL2SIM_V35_PROFILE)
    s_c = TaskSchedule(64, "cpu", 107, spec)
    s_c.reset(torch.arange(64), 20000)
    mass = torch.full((64,), 21.44)
    max_reach = torch.tensor([0.3784, 0.3766])
    o_eager = TerrainObjectives(s_c, 0.005, mass, max_leg_reach=max_reach)
    o_comp = TerrainObjectives(s_c, 0.005, mass, max_leg_reach=max_reach)
    compiled_observe = torch.compile(o_comp.observe, fullgraph=True, dynamic=False)
    jump_obs = JumpObserver(s_c, 0.005, mass)
    z = torch.zeros(64)
    gravity = torch.stack((z, z, z - 1.), 1)
    for k, x_pair in enumerate(((1.5, 1.5), (2.1, 1.5), (2.1, 2.1))):
        age = z + 0.9 + 0.1 * k
        wx = torch.tensor(x_pair).expand(64, 2)
        wheel_xy = torch.stack((wx, torch.zeros_like(wx)), -1)
        root_xy = wheel_xy.mean(1)
        sup = s_c.terrain.support_height(wheel_xy)
        bot = sup.clone()
        fz = torch.full((64, 2), 100.)
        h = s_c.height + s_c.terrain.terrain_height
        reach = (h[:, None] - sup - 0.06).clamp(0.17, 0.365)
        for obs_t, fn in ((o_eager, o_eager.observe), (o_comp, compiled_observe)):
            obs_t.begin_interval(age, root_xy, s_c.commands, jump_obs, 0.02)
            fn(age, root_xy, wheel_xy, bot, sup, fz, h, z, gravity,
               z + 0.8, z + 0.8, z, z, z, jump_obs,
               leg_reach=reach, leg_power=torch.zeros(64, 2),
               wheel_body_x=torch.zeros(64, 2), pitch_rate=z, force_along=torch.zeros(64, 2))
    assert torch.allclose(o_comp.step_down.support_cost, o_eager.step_down.support_cost, atol=1e-6)
    assert torch.allclose(o_comp.step_down.milestone_bonus, o_eager.step_down.milestone_bonus, atol=1e-6)
    assert torch.equal(o_comp.step_down.both_departed, o_eager.step_down.both_departed)


def test_v35_command_deadzone_cornering_parity_brief_taps_and_fullgraph():
    import math
    from test_wheelbipe_cornering import make_corner
    from wheeled_tasks.wheelbipe_port.cornering import GRAVITY
    from wheeled_tasks.wheelbipe_port.training_profile import phase_for_update

    v34 = specification(REAL2SIM_V34_PROFILE)
    v35 = specification(REAL2SIM_V35_PROFILE)

    # V34 retains historical V33 measured-lateral thresholds untouched; V35 upgrades to command_deadzone.
    assert v34["cornering"].get("reference_mode", "measured") == "measured"
    assert v34["cornering"]["activation_m_s2"] == pytest.approx(1.0)
    assert v34["cornering"]["full_bank_m_s2"] == pytest.approx(2.1)
    assert v34["cornering"]["max_bank_deg"] == pytest.approx(11.0)
    assert "brief_tap_fraction" not in v34["arc_commands"]

    c35 = v35["cornering"]
    assert c35["reference_mode"] == "command_deadzone"
    assert c35["activation_m_s2"] == pytest.approx(0.45)
    assert c35["release_m_s2"] == pytest.approx(0.35)
    assert c35["full_bank_m_s2"] == pytest.approx(0.85)
    assert c35["onset_hold_s"] == pytest.approx(0.10)
    assert c35["max_bank_deg"] == pytest.approx(14.5)
    assert c35["fixed_height_bank"] is False
    assert v35["arc_commands"]["correction_max_m_s2"] == pytest.approx(0.32)
    assert v35["arc_commands"]["brief_tap_fraction"] == pytest.approx(0.35)
    assert v35["terrain_reward_weights"]["motion_roll"] == pytest.approx(-0.6)
    assert v35["terrain_reward_weights"]["arc_height"] == pytest.approx(-0.8)

    # Malformed cornering/brief_tap settings are rejected by validate().
    bad_mode = specification(REAL2SIM_V35_PROFILE)
    bad_mode["cornering"]["reference_mode"] = "invalid_mode"
    with pytest.raises(ValueError, match="banking thresholds"):
        validate(bad_mode)

    bad_onset = specification(REAL2SIM_V35_PROFILE)
    bad_onset["cornering"]["onset_hold_s"] = 0.5
    with pytest.raises(ValueError, match="banking thresholds"):
        validate(bad_onset)

    bad_tap = specification(REAL2SIM_V35_PROFILE)
    bad_tap["arc_commands"]["brief_tap_duration_s"] = [0.10, 0.04]
    with pytest.raises(ValueError, match="brief_tap"):
        validate(bad_tap)

    # 8 lanes:
    # 0: small trim (0.30 m/s^2) -> 0 deg
    # 1: slow turn eval (0.40 m/s^2) -> 0 deg
    # 2: gentle ramp arc (0.65 m/s^2) -> smooth intermediate lean
    # 3: moderate arc (1.00 m/s^2) -> full V28 atan(1.0/g) = 5.82 deg even with measured yaw_rate=0!
    # 4: fast arc at nominal h=0.305 m (2.50 m/s^2) -> full V28 atan(2.5/g) = 14.30 deg, height unchanged
    # 5: fast arc at high h=0.42 m (2.50 m/s^2) -> full V28 14.30 deg with reachable_stance height drop
    # 6: fast arc at low h=0.23 m (-2.50 m/s^2) -> full V28 -14.30 deg with reachable_stance height rise
    # 7: non-arc lane -> always 0 deg
    c = make_corner(v35, [True] * 7 + [False])
    height = torch.tensor([0.305, 0.305, 0.305, 0.305, 0.305, 0.42, 0.23, 0.305])
    age = torch.ones_like(height)
    cmd = torch.zeros(8, 3)
    cmd[:, 0] = torch.tensor([1.5, 0.2, 1.3, 1.5, 2.5, 2.5, 2.5, 2.5])
    cmd[:, 2] = torch.tensor([0.2, 2.0, 0.5, 1.0 / 1.5, 1.0, 1.0, -1.0, 1.0])
    zero_meas = torch.zeros_like(height)

    # First 4 ticks (0.08 s < onset_hold_s=0.10 s): brief high-amplitude A/D tap produces ZERO lean!
    for _ in range(4):
        c.begin_interval(cmd, height, age, speed=zero_meas, yaw_rate=zero_meas)
    assert torch.equal(c.lean, torch.zeros_like(c.lean))
    assert not c.active.any()
    assert c.correcting[:7].all()
    # Upright height is exact across the full [0.23, 0.42] m operating range with reach_margin_m=0.005.
    torch.testing.assert_close(c.height, height)

    # Tick 5 (0.10 s = 5-frame actor history): sustained arcs begin banking smoothly; trims stay 0.
    c.begin_interval(cmd, height, age, speed=zero_meas, yaw_rate=zero_meas)
    assert c.lean[0] == 0. and c.lean[1] == 0. and c.lean[7] == 0.
    assert c.lean[3] > 0. and c.lean[4] > 0. and c.lean[6] < 0.

    # Steady-state sustained cornering matches V28 full atan(a_lat/g) even without measured-lateral bootstrap.
    for _ in range(95):
        c.begin_interval(cmd, height, age, speed=zero_meas, yaw_rate=zero_meas)
    assert c.lean[0] == 0. and c.lean[1] == 0. and c.lean[7] == 0.
    assert 0. < math.degrees(c.lean[2].item()) < math.degrees(math.atan(0.65 / GRAVITY))
    torch.testing.assert_close(c.lean[3], torch.tensor(math.atan(1.0 / GRAVITY)), atol=1e-3, rtol=0.)
    full_25 = math.atan(2.5 / GRAVITY)
    torch.testing.assert_close(c.lean[4], torch.tensor(full_25), atol=1e-3, rtol=0.)
    torch.testing.assert_close(c.lean[5], torch.tensor(full_25), atol=1e-3, rtol=0.)
    torch.testing.assert_close(c.lean[6], torch.tensor(-full_25), atol=1e-3, rtol=0.)

    # Nominal 0.305 m keeps height exact; extreme 0.42 m / 0.23 m adapt height so full 14.3 deg bank is feasible.
    torch.testing.assert_close(c.height[4], height[4])
    assert c.height[5] < height[5] - 0.04
    assert c.height[6] > height[6] + 0.04
    y, radius, width, lo, hi = c.geometry
    assert ((c.reach >= lo - 1e-6) & (c.reach <= hi + 1e-6)).all()
    a = c.lean[:, None]
    reconstructed = (radius + c.reach) * a.cos() + width * a.sin().abs() + y * a.sin()
    torch.testing.assert_close(reconstructed, c.height[:, None].expand(-1, 2), atol=1e-6, rtol=0.)

    # Releasing yaw cleanly exits back to 0 deg and restores full commanded height.
    cmd[:, 2] = 0.
    c.begin_interval(cmd, height, age, speed=zero_meas, yaw_rate=zero_meas)
    assert c.exiting[4] and c.active[4]  # active stays on while decaying so height_target stays smooth
    for _ in range(70):
        c.begin_interval(cmd, height, age, speed=zero_meas, yaw_rate=zero_meas)
    assert c.lean.abs().max().item() < 1e-3
    assert not c.active.any()
    torch.testing.assert_close(c.height, height, atol=1e-4, rtol=0.)

    # TaskSchedule V35 arc sampler produces small trims, brief A/D taps (0.04-0.08 s), and strong sustained arcs.
    s = TaskSchedule(4096, "cpu", 107, v35)
    s.reset(torch.arange(4096), 24999)
    phase = dict(phase_for_update(24999, v35), completed_update=24999)
    cmd_s, _ = s.update_commands(torch.zeros(4096), phase)
    lanes = s.mask("forward") | s.mask("reverse") | s.mask("dash")
    turning = lanes & (s.arc_yaw != 0.)
    dur = s.arc_exit[turning] - s.arc_entry[turning]
    lat = (cmd_s[turning, 0] * s.arc_yaw[turning]).abs()
    assert ((dur >= 0.039) & (dur <= 0.081) & (lat > 0.45)).any()  # brief high-amplitude taps
    assert ((dur >= 0.119) & (dur <= 0.501) & (lat <= 0.32 + 1e-5)).any()  # small trims
    assert ((dur > 3.0) & (lat >= 0.85)).float().mean().item() >= 0.50  # rich sustained full-bank arcs
    assert ((dur > 3.0) & (lat >= 1.5)).float().mean().item() >= 0.35  # rich sustained high-G arcs

    # CorneringObjectives.begin_interval compiles with torch.compile(fullgraph=True) without graph breaks.
    c_eager = make_corner(v35, [True] * 7 + [False])
    c_comp = make_corner(v35, [True] * 7 + [False])
    compiled_begin = torch.compile(c_comp.begin_interval, fullgraph=True, dynamic=False)
    cmd_t = torch.zeros(8, 3)
    cmd_t[:, 0] = 2.0
    cmd_t[:, 2] = torch.tensor([0.1, 0.2, 0.35, 0.5, 1.0, 1.25, -1.25, 1.0])
    for _ in range(8):
        c_eager.begin_interval(cmd_t, height, age, speed=zero_meas, yaw_rate=zero_meas)
        compiled_begin(cmd_t, height, age, speed=zero_meas, yaw_rate=zero_meas)
    torch.testing.assert_close(c_comp.lean, c_eager.lean, atol=1e-6, rtol=0.)
    torch.testing.assert_close(c_comp.height, c_eager.height, atol=1e-6, rtol=0.)
    torch.testing.assert_close(c_comp.reach, c_eager.reach, atol=1e-6, rtol=0.)
