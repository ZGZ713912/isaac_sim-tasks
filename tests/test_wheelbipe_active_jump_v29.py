"""Physical counterexamples for the active jump lesson and cross-task isolation."""
import math

import pytest
import torch

from wheeled_tasks.wheelbipe_port.jump_objectives import JumpPhysics
from wheeled_tasks.wheelbipe_port.mixed_curriculum import JumpObserver, TaskSchedule, validate
from wheeled_tasks.wheelbipe_port.training_profile import (
    REAL2SIM_V28_PROFILE, REAL2SIM_V29_PROFILE, specification, configure_profile,
)
from test_wheelbipe_foundation_profile import fake_cfg
from test_wheelbipe_jump_v8 import fly, rewards, tick


def setup(update=18000, name=REAL2SIM_V29_PROFILE):
    s = TaskSchedule(100, "cpu", 211, specification(name))
    ids = torch.arange(100)
    s.reset(ids, update)
    s.apex[s.mask("jump")] = .50
    o = JumpObserver(s, .005, torch.full((100,), 23.))
    o.reset(ids)
    return s, o, s.mask("jump")


def test_course_reset_scaling_and_other_task_contracts():
    old = specification(REAL2SIM_V28_PROFILE)
    new = specification(REAL2SIM_V29_PROFILE)
    validate(new)
    for key in old.keys() - {"schema", "status", "base_profile", "changes", "real2sim", "jump"}:
        assert old[key] == new[key], key
    assert old["jump"]["difficulty_full_update"] == new["jump"]["difficulty_full_update"]
    cfg = fake_cfg()
    configure_profile(cfg, REAL2SIM_V29_PROFILE)
    assert cfg.observation_space == 175
    for key in ("jump_milestones", "jump_recovery", "jump_landing_stability", "jump_intent_cost"):
        assert cfg.rewards[key] == 1.
    scaled = specification(REAL2SIM_V29_PROFILE, 12500)
    assert scaled["jump"]["active_sequence"]["stages"][-1]["update"] == 8500
    s, o, lane = setup(0)
    course = o.sequence.course
    assert torch.all(course.target == .02)
    ids = lane.nonzero().flatten()[:2]
    s.reset(ids, 17000)
    o.reset(ids)
    assert torch.all(course.target[ids] == .17)
    assert int((course.target == .02).sum()) == 98
    new["jump"]["active_sequence"]["stages"][1]["update"] = 0
    with pytest.raises(ValueError):
        validate(new)


def test_straight_leg_cannot_collect_clearance_or_extension_and_cost_is_directional():
    s, o, lane = setup()
    fly(s, o)
    tick(s, o, length=.38, com_z=.54)
    terms = rewards(s, o, .38)
    for key in ("jump_clearance", "jump_air_placement", "jump_milestones"):
        assert not terms[key][lane].any()
    zero = torch.zeros(100, 4)
    inward = torch.tensor([[.2, -.2, -.2, .2]]).expand_as(zero)
    penalty = o.sequence.course.intent_penalty
    assert (penalty(o, -inward, zero)[lane] < penalty(o, zero, zero)[lane]).all()
    assert not penalty(o, inward, zero).any()
    assert not penalty(o, -inward, zero)[~lane].any()
    o.begin_interval()
    tick(s, o, vz=-1., clear=.02, length=.38)
    assert o.extension_started[lane].all()
    assert not rewards(s, o, .38)["jump_air_placement"][lane].any()
    tick(s, o, vz=-1., clear=0., force=300., length=.38)
    assert not rewards(s, o, .38)["jump_events"][lane].any()
    tick(s, o, vz=0., clear=0., force=300., length=.20)
    assert not o.sequence.values["buffered"][lane].any()
    assert not o.succeeded[lane].any()


def test_unilateral_partial_and_repeated_progress_do_not_buy_success():
    s, o, lane = setup(0)
    fly(s, o)
    o.begin_interval()
    for _ in range(10):
        tick(s, o, length=[.20, .38])
    assert not o.sequence.values["interval_milestones"][lane].any()
    for _ in range(10):
        tick(s, o, length=.35)
    v = o.sequence.values
    assert v["lesson_held"][lane].all() and not v["tuck_held"][lane].any()
    assert torch.allclose(v["interval_milestones"][lane], torch.full_like(s.delay[lane], 1.5))
    o.begin_interval()
    tick(s, o, length=.38)
    for _ in range(12):
        tick(s, o, length=.35)
    assert not v["interval_milestones"][lane].any()
    assert not o.sequence.success_ready()[lane].any()


def extend(s, o, apex=.25):
    fly(s, o)
    for _ in range(9):
        tick(s, o, length=.25, com_z=.55, height=.56)
    tick(s, o, vz=0., length=apex, com_z=.57, height=.58)
    for _ in range(9):
        tick(s, o, vz=-.5, length=.25, clear=.08, com_z=.55)
    tick(s, o, vz=-1., length=.34, clear=.04, com_z=.49)


def touch(s, o, length=.34):
    tick(s, o, vz=0., length=length, height=.305, force=230., clear=0.)


def test_apex_is_required_and_late_squat_is_not_buffering():
    s, o, lane = setup()
    extend(s, o, apex=.38)
    assert o.sequence.values["tuck_held"][lane].all()
    assert not o.sequence.values["extended"][lane].any()
    s, o, lane = setup()
    extend(s, o)
    assert o.sequence.values["extended"][lane].all()
    for _ in range(40):
        touch(s, o)
    for _ in range(55):
        touch(s, o, .24)
    assert not o.sequence.values["buffered"][lane].any()
    assert not o.succeeded[lane].any()


def test_ordered_success_reset_and_landing_tracking():
    s, o, lane = setup()
    extend(s, o)
    touch(s, o)
    for _ in range(48):
        touch(s, o, .30)
    assert not o.succeeded[lane].any()
    touch(s, o, .30)
    assert o.succeeded[lane].all()
    assert o.sequence.values["settled"][lane].all()
    o.sequence.record_outcomes(o, lane, ~lane)
    logs = o.sequence.metrics()
    assert logs["JumpSequence/jump/apex_tucked_episodes_total"] == lane.sum()
    assert logs["JumpSequence/jump/settled_episodes_total"] == lane.sum()
    assert "JumpSequence/jump/landing_pitch_peak_deg_mean_deg" in logs
    assert "JumpSequence/jump/landing_pitch_rate_peak_rad_s_mean_rad_s" in logs
    ids = lane.nonzero().flatten()[:1]
    o.reset(ids)
    for value in o.sequence.values.values():
        assert not value[ids].any()


def _landing_tick(s, o, *, clear=0., force=230., length=.30, pitch_deg=0., wy=0., wheel_x=-.02):
    n = len(s.role)
    vec = lambda x: torch.full((n,), x, dtype=torch.float32)
    rad = math.radians(pitch_deg)
    gravity = torch.zeros(n, 3)
    gravity[:, 0] = -math.sin(rad)
    gravity[:, 2] = -math.cos(rad)
    wheel_force = torch.full((n, 2), force / 2.)
    physics = JumpPhysics(
        vec(.30), vec(0.), wheel_force, torch.zeros(n, 4), torch.zeros(n, 4), vec(.2),
        pitch_rate=vec(wy), pitch_momentum=vec(0.), wheel_body_x=torch.full((n, 2), wheel_x),
    )
    o.observe(s.delay + .8, vec(.305), torch.zeros(n, 3), gravity,
              torch.full((n, 2), clear), wheel_force, vec(0.),
              leg_lengths=torch.full((n, 2), length), physics=physics)


def test_landing_pitch_bounce_and_alignment_shaping_is_jump_only_and_windowed():
    s, o, lane = setup()
    extend(s, o)
    # 1. Calm aligned touchdown: minimal pitch penalty, strong recovery + alignment bonus.
    o.begin_interval()
    _landing_tick(s, o, pitch_deg=0., wy=0., wheel_x=-.02)
    calm = rewards(s, o, .30)
    assert torch.all(calm["jump_landing_stability"][lane] == 0.)
    assert torch.all(calm["jump_landing_stability"][~lane] == 0.)
    assert (calm["jump_recovery"][lane] > 0.).all()

    # 2. Backward pitch + negative pitch rate is penalized more strongly than symmetric forward pitch.
    o.begin_interval()
    _landing_tick(s, o, pitch_deg=10., wy=-2.0, wheel_x=.15)
    back = rewards(s, o, .30)
    assert (back["jump_landing_stability"][lane] < -.5).all()
    assert (back["jump_landing_stability"][~lane] == 0.).all()
    assert (back["jump_recovery"][lane] < calm["jump_recovery"][lane]).all()
    assert torch.allclose(o.sequence.values["landing_pitch_peak_deg"][lane],
                          torch.full_like(s.delay[lane], 10.), atol=1e-4)
    assert torch.allclose(o.sequence.values["landing_pitch_rate_peak_rad_s"][lane],
                          torch.full_like(s.delay[lane], 2.0), atol=1e-4)

    # 3. Single-tick (5 ms) unload flicker is ignored; >=10 ms continuous unload after 20 ms grace is penalized.
    for _ in range(4):
        _landing_tick(s, o, pitch_deg=0., wy=0.)
    o.begin_interval()
    _landing_tick(s, o, clear=.02, force=0., pitch_deg=0., wy=0.)
    flicker = rewards(s, o, .30)["jump_landing_stability"][lane]
    assert torch.all(flicker == 0.)
    o.begin_interval()
    _landing_tick(s, o, clear=.02, force=0., pitch_deg=0., wy=0.)
    bounce = rewards(s, o, .30)["jump_landing_stability"][lane]
    assert (bounce < 0.).all()

    # 4. After landing_window_s (0.35 s = 70 ticks), landing stability penalty shuts off.
    for _ in range(70):
        _landing_tick(s, o, pitch_deg=0., wy=0.)
    o.begin_interval()
    _landing_tick(s, o, clear=.02, force=0., pitch_deg=12., wy=-2.5)
    after = rewards(s, o, .30)["jump_landing_stability"][lane]
    assert torch.all(after == 0.)


def test_non_jump_rewards_match_v28_including_passive_drop():
    old, old_o, _ = setup(name=REAL2SIM_V28_PROFILE)
    s, o, lane = setup()
    for params in ([dict(clear=.16, length=.38)]*9 +
                   [dict(clear=.06, vz=-1., length=.28)]*10 +
                   [dict(clear=0., vz=-.3, force=400., length=.26)]*8):
        for schedule, observer in ((s, o), (old, old_o)):
            observer.begin_interval()
            tick(schedule, observer, **params)
        a, b = rewards(old, old_o, params["length"]), rewards(s, o, params["length"])
        for key, value in b.items():
            torch.testing.assert_close(value[~lane], a.get(key, torch.zeros_like(value))[~lane], atol=0., rtol=0.)


def test_retention_requires_matching_conditions_and_checks_all_tasks():
    from wheeled_tasks.wheelbipe_port.scenario_evaluation import (
        check_motion_retention, scenario_grid, scenario_override,
    )
    spec = specification(REAL2SIM_V29_PROFILE)
    grid = scenario_grid("jump_retention", tasks=spec["tasks"])
    assert {cell["task"] for cell in grid} == set(spec["tasks"])
    assert len(grid) == 27
    assert sum(cell.get("apex") == .62 for cell in grid) == 5
    for cell in grid:
        patch, count = scenario_override(spec, cell, 64)
        assert count == 73 and patch["evaluation"]["target"] == cell["task"]
    row = dict(cell=grid[0], seed=173, domain="nominal", course_update=18000,
               course_updates=None, target_lanes=64, steps=350, episodes=64,
               native_status="complete", passed=True, missing=[], metrics={"success_fraction": .91})
    check_motion_retention(row, [dict(row, metrics={"success_fraction": .98})])
    assert not row["passed"] and not row["retained"]
    check_motion_retention(row, [dict(row, domain="requested")])
    assert row["missing"]


def test_flash_tuck_cannot_bank_clearance_alignment_or_hold():
    s, o, lane = setup()
    fly(s, o)
    tick(s, o, length=.21)
    o.begin_interval()
    for _ in range(4):
        tick(s, o, length=.38)
    terms = rewards(s, o, .38)
    for key in ("jump_clearance", "jump_air_placement", "jump_milestones"):
        assert not terms[key][lane].any()


@pytest.mark.parametrize("case", ["split", "undo", "bounce"])
def test_disconnected_maneuvers_cannot_complete_jump(case):
    s, o, lane = setup()
    v = o.sequence.values
    if case == "split":
        fly(s, o)
        for length in [.25]*9 + [.29]*8:
            tick(s, o, length=length, com_z=.55, height=.56)
        tick(s, o, vz=0., length=.25, com_z=.57, height=.58)
        for _ in range(9):
            tick(s, o, vz=-.5, length=.29, clear=.08, com_z=.55)
        tick(s, o, vz=-1., length=.34, clear=.04, com_z=.49)
        assert v["apex_tucked"][lane].all() and v["tuck_held"][lane].all()
        assert not v["hold_ready"][lane].any()
    else:
        extend(s, o)
        assert v["extended"][lane].all()
    if case == "undo":
        for k in range(5):
            tick(s, o, vz=-1., length=.34-.014*(k+1), clear=.03)
        assert not v["extended"][lane].any()
    touch(s, o, .27 if case == "undo" else .34)
    if case == "bounce":
        for _ in range(10):
            tick(s, o, vz=.1, length=.34, clear=.03)
        assert v["rebounded"][lane].all()
        assert not rewards(s, o)["jump_height"][lane].any()
    for _ in range(60):
        touch(s, o, .24 if case == "undo" else .30)
    assert not v["buffered"][lane].any()
    assert not o.succeeded[lane].any()


def test_deployment_stops_clearance_and_keeps_extension_signal():
    s, o, lane = setup()
    extend(s, o)
    o.begin_interval()
    tick(s, o, vz=-1., length=.34, clear=.03)
    terms = rewards(s, o, .34)
    assert not terms["jump_clearance"][lane].any()
    assert (o.last_air_extension[lane] > 0.).all()
    assert o.sequence.values["strict_ready"][lane].all()


def test_post_jump_handover_returns_to_ordinary_context_and_commands():
    s, _o, lane = setup(18000)
    ho = lane & s.handover_active
    keep = lane & ~s.handover_active
    assert ho.any() and keep.any()
    assert ((s.handover_duration[ho] >= 1.30) & (s.handover_duration[ho] <= 2.00)).all()
    base = torch.zeros(len(s.role), 7)
    base[:, 0] = 1.
    # Before handover: jump context active.
    age_mid = s.delay + 1.0
    ctx_mid = s.context(base, age_mid)
    ref_mid = s.reference(age_mid)
    assert (ctx_mid[ho, 4] == 1.).all() and (ctx_mid[ho, 0] == 0.).all()
    assert ref_mid["active"][ho].all() and ref_mid["requested"][ho].all()
    # After handover_duration: ordinary mode restored and fresh vx/wz/height commands applied.
    age_post = s.delay + s.handover_duration + 0.05
    ctx_post = s.context(base, age_post)
    ref_post = s.reference(age_post)
    phase = next(row for row in reversed(s.spec["phases"]) if row["start_update"] <= 18000)
    cmds_post, h_post = s.update_commands(age_post, phase)
    assert (ctx_post[ho, 0] == 1.).all() and (ctx_post[ho, 4] == 0.).all()
    assert (ctx_post[ho, 5] == 0.).all() and (ctx_post[ho, 6] == 0.).all()
    assert not ref_post["active"][ho].any() and not ref_post["requested"][ho].any()
    torch.testing.assert_close(cmds_post[ho], s.post_jump_commands[ho])
    torch.testing.assert_close(h_post[ho], s.post_jump_height[ho])
    # Non-handover jump lanes stay in jump context.
    assert (ctx_post[keep, 4] == 1.).all()
