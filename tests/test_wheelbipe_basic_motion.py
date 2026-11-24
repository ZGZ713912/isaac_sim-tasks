import math
from types import SimpleNamespace

import torch

from wheeled_tasks.wheelbipe_port.basic_motion import BasicMotionObjectives, RPM_TO_RAD_S, yaw_servo
from wheeled_tasks.wheelbipe_port.mixed_curriculum import TaskSchedule, quota_counts, reward_names
from wheeled_tasks.wheelbipe_port.training_profile import (
    BASIC_MOTION_HEIGHT_PROFILE, BASIC_MOTION_LOW_STANCE_PROFILE, BASIC_MOTION_PROFILE, is_mixed_profile,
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
