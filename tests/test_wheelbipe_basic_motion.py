import math
from types import SimpleNamespace

import torch

from wheeled_tasks.wheelbipe_port.basic_motion import BasicMotionObjectives, RPM_TO_RAD_S, yaw_servo
from wheeled_tasks.wheelbipe_port.low_stance import FORWARD, HOLD, LOWER, REVERSE, LowStanceObjectives
from wheeled_tasks.wheelbipe_port.mixed_curriculum import TaskSchedule, quota_counts, reward_names
from wheeled_tasks.wheelbipe_port.training_profile import (
    BASIC_MOTION_HEIGHT_PROFILE, BASIC_MOTION_LOW_STANCE_COURSE_PROFILE, BASIC_MOTION_LOW_STANCE_PROFILE,
    BASIC_MOTION_PROFILE, is_mixed_profile,
    phase_for_update, profile_sha256, specification,
)


def test_v18_changes_only_the_height_error_penalty():
    current = specification(BASIC_MOTION_HEIGHT_PROFILE)
    expected = specification(BASIC_MOTION_PROFILE)
    expected["schema"] = "wheelbipe-basic-motion-v18"
    expected["reward_overrides"]["track_height_square"] = -3.
    assert current == expected
    assert is_mixed_profile(BASIC_MOTION_HEIGHT_PROFILE)
    assert profile_sha256(BASIC_MOTION_HEIGHT_PROFILE) != profile_sha256(BASIC_MOTION_PROFILE)


def test_v19_preserves_the_v17_course_and_scopes_the_extra_height_reward():
    spec = specification(BASIC_MOTION_LOW_STANCE_PROFILE)
    baseline = specification(BASIC_MOTION_PROFILE)
    baseline["schema"] = "wheelbipe-basic-motion-v19"
    baseline["low_stance_bonus"] = spec["low_stance_bonus"]
    baseline["reward_overrides"]["low_stance_height_tracking"] = 1.5
    assert spec == baseline
    # The bonus adds no penalty when tracking is poor, and pays for keeping
    # both commanded motion components while lowering.
    objective = BasicMotionObjectives(TaskSchedule(96, "cpu", 214, spec), .02)
    command = torch.tensor([.23, .23, .23, .23, .255, .28, .305, .23])
    actual = torch.tensor([.23, .29, .23, .23, .255, .28, .305, .23])
    ready = torch.tensor([True, True, True, True, True, True, True, False])
    terms = {"motion_tracking": torch.tensor([1., 1., 0., 1., 1., 1., 1., 1.]),
             "track_ang_vel_z": torch.tensor([1., 1., 1., 0., 1., 1., 1., 1.])}
    objective.add_low_stance_reward(terms, ready, command, command, actual, 2000)
    assert "low_stance_height_tracking" not in terms
    objective.add_low_stance_reward(terms, ready, command, command, actual, 2750)
    expected = torch.tensor([1., math.exp(-1), 0., 0., .5, 0., 0., 0.])
    torch.testing.assert_close(terms["low_stance_height_tracking"], expected * .5, atol=1.e-6, rtol=0.)
    objective.add_low_stance_reward(terms, ready, command, command, actual, 3500)
    torch.testing.assert_close(terms["low_stance_height_tracking"], expected, atol=1.e-6, rtol=0.)


def test_basic_motion_course_allocates_all_lanes_without_specialty_observers():
    spec = specification(BASIC_MOTION_PROFILE)
    counts = quota_counts(4096, spec)
    assert counts == dict(stand=901, forward=696, reverse=696, height=655, turn=492, dash=164, spin=492)
    assert spec["total_updates"] == 10000
    assert not {"jump", "airborne", "slope", "balls", "platform", "step_down", "bump"}.intersection(spec)
    schedule = TaskSchedule(128, "cpu", 214, spec)
    assert schedule.terrain is None and not schedule.has_platform
    assert len(reward_names(spec)) == 10


def test_v20_low_stance_progresses_from_stationary_depth_to_both_directions():
    spec = specification(BASIC_MOTION_LOW_STANCE_COURSE_PROFILE)
    baseline = specification(BASIC_MOTION_PROFILE)
    assert quota_counts(4096, spec)["low_stance"] == 983
    for field in ("motion", "real2sim", "control", "caps", "phases", "world_yaw", "reward_overrides"):
        assert spec[field] == baseline[field]
    assert "low_stance_bonus" not in spec
    for update, depths in ((0, [.28]), (1200, [.26, .28]), (2400, [.23, .26, .28]), (3600, [.23, .26, .28])):
        lanes = TaskSchedule(512, "cpu", 214, spec)
        course = lanes.low_stance
        ids = course.ids
        lanes.reset(ids, update)
        torch.testing.assert_close(course.goal_height[ids].unique(), torch.tensor(depths))
        initial_height = lanes.applied_height.clone()
        lower = course.lanes & (course.mode == LOWER)
        hold = course.lanes & (course.mode == HOLD)
        torch.testing.assert_close(initial_height[lower], torch.full_like(initial_height[lower], .305))
        torch.testing.assert_close(initial_height[hold], course.goal_height[hold])
        phase = dict(phase_for_update(update, spec), completed_update=update)
        for tick in range(176):
            command, height = lanes.update_commands(torch.full_like(lanes.height, tick*.02), phase)
            if tick == 0:
                torch.testing.assert_close(height[ids], initial_height[ids])
                assert not command[ids].any()
            if tick == 55:
                assert torch.all(height[lower] > .28)
                assert not command[ids].any()
        torch.testing.assert_close(height[ids], course.goal_height[ids])
        if update < 3600:
            assert not command[ids].any()
            assert height[~course.lanes & ~lanes.mask("stand")].min() >= .28-1.e-6
        else:
            for mode, direction in ((FORWARD, 1.), (REVERSE, -1.)):
                moving = course.lanes & (course.mode == mode)
                torch.testing.assert_close((direction*command[moving, 0]).unique(), torch.tensor([.10, .25, .45]))


def test_v20_low_stance_height_remains_dense_with_bad_speed_and_no_support():
    spec = specification(BASIC_MOTION_LOW_STANCE_COURSE_PROFILE)
    lanes = TaskSchedule(96, "cpu", 214, spec)
    course = lanes.low_stance
    objective = LowStanceObjectives(course, feedback_steps=4)
    command = torch.full_like(lanes.height, .28)
    height = torch.full_like(command, .39)
    supported, unsupported, at_height = course.ids[:3]
    height[at_height] = command[at_height]
    force = torch.zeros(len(command), 2)
    ready = torch.ones_like(course.lanes)
    for foot in (0, 1, 0, 1):
        force[supported] = 0.
        force[supported, foot] = 30.
        objective.observe_support(force, ready)
    terms = {key: torch.ones_like(height) for key in ("track_height_exp_tight", "track_height_square")}
    terms["motion_tracking"] = torch.zeros_like(height)
    terms["track_ang_vel_z"] = torch.zeros_like(height)
    objective.reward_terms(terms, ready, height, command)
    cost = terms["low_stance_height_error"]
    assert cost[supported] == cost[unsupported] > 1.
    assert cost[at_height] == 0.
    assert not cost[~course.lanes].any()
    assert terms["low_stance_support_deficit"][supported] == 0.
    assert terms["low_stance_support_deficit"][unsupported] == 1.
    assert torch.all(terms["track_height_exp_tight"][course.lanes] == 0.)
    assert torch.all(terms["track_height_square"][~course.lanes] == 1.)


def test_spin_commands_have_both_directions_and_low_stance_high_rate():
    spec = specification(BASIC_MOTION_PROFILE)
    for update, maximum_rpm in ((0, 25.), (2400, 100.), (4000, 120.), (6000, 180.)):
        phase = phase_for_update(update, spec)
        lanes = TaskSchedule(1024, "cpu", 214, spec)
        age = torch.zeros_like(lanes.height)
        for tick in range(151):
            age.fill_(tick/50.)
            command, height = lanes.update_commands(age, phase)
        spin = lanes.mask("spin")
        rpm = command[spin, 2]/RPM_TO_RAD_S
        torch.testing.assert_close(rpm.amax(), torch.tensor(maximum_rpm))
        torch.testing.assert_close(rpm.amin(), torch.tensor(-maximum_rpm))
        assert torch.all(command[spin, :2] == 0.)
        assert torch.all(height[spin][rpm.abs() > 121.] <= .26001)
        assert torch.all(height[spin][rpm.abs() > 101.] <= .30001)
        before = command.clone(), height.clone()
        again = lanes.update_commands(age, phase)
        for actual, expected in zip(again, before, strict=True):
            torch.testing.assert_close(actual, expected)


def test_arcs_keep_all_four_directions_and_straight_scope_pays_only_settled_lanes():
    spec = specification(BASIC_MOTION_PROFILE)
    lanes = TaskSchedule(512, "cpu", 214, spec)
    age = torch.zeros_like(lanes.height)
    command, _ = lanes.update_commands(age, phase_for_update(6000, spec))
    turn = lanes.mask("turn")
    assert set(map(tuple, command[turn][:, (0, 2)].sign().tolist())) == {
        (+1., +1.), (+1., -1.), (-1., +1.), (-1., -1.)}
    assert (command[turn, 0]*command[turn, 2]).abs().amax() <= 2.50001
    assert torch.all(command[lanes.mask("forward"), 0] > 0.)
    assert torch.all(command[lanes.mask("reverse"), 0] < 0.)
    m = BasicMotionObjectives(lanes, .02)
    ring = SimpleNamespace(command_ticks=torch.full_like(lanes.role, 15), command_grace=12)
    expected = lanes.mask("stand") | lanes.mask("forward") | lanes.mask("reverse")
    torch.testing.assert_close(m.ringing_reward_scope(command, ring), expected)
    ring.command_ticks.zero_()
    assert not m.ringing_reward_scope(command, ring).any()


def test_world_yaw_holds_across_wrap_and_uses_gimbal_rate_feedback():
    settings = specification(BASIC_MOTION_PROFILE)["world_yaw"]
    actual = torch.tensor([-math.pi+.01, 0., 0.])
    target = torch.tensor([math.pi-.01, 0., 0.])
    rate = torch.tensor([0., 2., -50.])
    error, effort = yaw_servo(actual, target, rate, settings)
    torch.testing.assert_close(error, torch.tensor([-.02, 0., 0.]), atol=1.e-6, rtol=0.)
    assert effort[0] < 0. and effort[1] < 0.
    torch.testing.assert_close(effort[2], torch.tensor(settings["effort_limit_nm"]))
