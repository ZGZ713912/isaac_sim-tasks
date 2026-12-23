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
                "gimbal_scan", "spin_course", "bump", "body_ringing", "pitch_wheel_gain_regularization"):
        assert v35[key] == v34[key]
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
