import math
from types import SimpleNamespace

import torch

from wheeled_tasks.wheelbipe_port.basic_motion import BasicMotionObjectives, RPM_TO_RAD_S, yaw_servo
from wheeled_tasks.wheelbipe_port.mixed_curriculum import TaskSchedule, quota_counts, reward_names
from wheeled_tasks.wheelbipe_port.training_profile import BASIC_MOTION_PROFILE, phase_for_update, specification


def test_basic_motion_course_allocates_all_lanes_without_specialty_observers():
    spec = specification(BASIC_MOTION_PROFILE)
    expected_tasks = ("stand", "forward", "reverse", "height", "turn", "dash", "spin")
    excluded_tasks = {"jump", "airborne", "slope", "step_down", "bump"}
    assert tuple(spec["tasks"]) == expected_tasks
    assert tuple(spec["task_fractions"]) == expected_tasks
    assert not excluded_tasks.intersection(spec)
    counts = quota_counts(4096, spec)
    assert counts == dict(stand=901, forward=696, reverse=696, height=655, turn=492, dash=164, spin=492)
    assert spec["total_updates"] == 10000
    schedule = TaskSchedule(128, "cpu", 214, spec)
    assert schedule.terrain is None and not schedule.has_platform
    assert schedule.tasks == expected_tasks
    assert not excluded_tasks.intersection(schedule.tasks)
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


def test_height_reward_scales_and_bilateral_metrics():
    spec = specification(BASIC_MOTION_PROFILE)
    weights = spec["reward_overrides"]
    parameters = spec["parameter_overrides"]
    assert weights["track_height_exp_soft"] == weights["track_height_exp_tight"] == 1.
    assert weights["track_height_square"] == -.25
    assert parameters["height_soft_sigma"] > parameters["height_tight_sigma"] > 0.
    count = 128
    lanes = TaskSchedule(count, "cpu", 214, spec)
    objective = BasicMotionObjectives(lanes, .02)
    zero = torch.zeros(count)
    data = SimpleNamespace(root_pos_w=torch.tensor([0., 0., .31]).expand(count, -1),
        root_lin_vel_b=torch.zeros(count, 3), root_ang_vel_w=torch.zeros(count, 3),
        projected_gravity_b=torch.tensor([0., 0., -1.]).expand(count, -1))
    logs = objective.statistics(data, lanes.commands, zero+.35, zero, zero == 0,
        zero, zero, zero, torch.tensor([.22, .24]).expand(count, -1))
    torch.testing.assert_close(logs["BasicMotion/height/height_signed_error_m"], torch.tensor(-.04))
    torch.testing.assert_close(logs["BasicMotion/height/height_mae_m"], torch.tensor(.04))
    torch.testing.assert_close(logs["BasicMotion/height/left_right_reach_difference_m"], torch.tensor(.02))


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
