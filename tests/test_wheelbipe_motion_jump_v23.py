"""Tests for the flat course, phase-specific reward and matched jump cases."""

from types import SimpleNamespace

import pytest
import torch

from wheeled_tasks.wheelbipe_port.jump_objectives import JumpPhysics, JumpSequence, push_velocity_gain
from wheeled_tasks.wheelbipe_port.mixed_curriculum import TASKS, TaskSchedule, quota_counts, validate
from wheeled_tasks.wheelbipe_port.scenario_evaluation import scenario_grid, scenario_override
from wheeled_tasks.wheelbipe_port.training_profile import (
    FULL_CURRICULUM_PROFILE, MOTION_JUMP_PROFILE, phase_for_update, physics_frequency, specification,
)


def test_flat_course_reuses_rigid_plant_and_keeps_distinct_tasks():
    flat = validate(specification(MOTION_JUMP_PROFILE))
    prior = specification(FULL_CURRICULUM_PROFILE)
    assert flat["tasks"] == list(TASKS)
    for key in ("real2sim", "ppo_workload", "total_updates", "control"):
        assert flat[key] == prior[key]
    assert physics_frequency(flat) == 200
    assert set(flat["terrain_reward_weights"]) == {"level_roll", "level_pitch", "position_hold", "position_drift"}
    assert not set(flat) & {"caps", "balls", "slope", "platform", "bump", "step_down"}
    assert phase_for_update(0, flat)["height_range_m"] == [.28, .34]
    assert phase_for_update(20000, flat)["height_range_m"] == [.23, .42]

    schedule = TaskSchedule(512, "cpu", 214, flat)
    allocations = quota_counts(512, flat)
    assert schedule.terrain is None
    assert schedule.moving_ramp() == 0.
    schedule.reset(torch.arange(512), 8500)
    assert schedule.moving_ramp() == 1.
    assert {name: int(schedule.mask(name).sum()) for name in flat["tasks"]} == allocations


def test_supported_push_tracking_uses_both_wheels_and_the_timed_window():
    spec = specification(MOTION_JUMP_PROFILE)
    target = torch.full((4,), .9)
    zero = torch.zeros_like(target)
    assert torch.equal(push_velocity_gain(zero, target, .45), zero)
    assert torch.equal(push_velocity_gain(target, target, .45), push_velocity_gain(2.*target, target, .45))
    assert (push_velocity_gain(-target, target, .45) < 0.).all()
    active = torch.ones(4, dtype=torch.bool)
    ref = dict(push=torch.tensor([True, True, False, True]), requested=active,
               active=active, after_push=active, velocity=target)
    schedule = SimpleNamespace(spec=spec, height=zero, delay=zero, tasks=("jump",), reference=lambda age: ref)
    sequence = JumpSequence(schedule, .005, torch.ones(4)*10.)
    observer = SimpleNamespace(flown=~active, landed=~active, weight=torch.ones(4)*98.)
    physics = JumpPhysics(zero, torch.tensor([.7, .7, .7, 0.]),
                          torch.tensor([[50., 50.], [100., 0.], [50., 50.], [50., 50.]]),
                          torch.zeros(4, 4), torch.zeros(4, 4), zero)
    sequence.measure(observer, zero, ~active, active, ~active, ~active, torch.zeros(4, 2),
                     zero, torch.tensor([[0., 0., -1.]]).expand(4, -1), physics)
    reward = sequence.values["interval_push_tracking"]
    assert reward[0] > 0.
    assert torch.equal(reward[1:], torch.zeros(3))
    sequence.begin_interval()
    assert not reward.any()


@pytest.mark.parametrize("name", (MOTION_JUMP_PROFILE, FULL_CURRICULUM_PROFILE))
def test_flat_jump_grid_measures_both_directions_and_two_drops(name):
    spec = specification(name)
    grid = scenario_grid("flat_jump", tasks=spec["tasks"])
    active = [cell for cell in grid if cell["task"] == "jump"]
    assert {cell["command"][0] for cell in active} == {-.5, 0., .5}
    assert {cell["apex"] for cell in active} == {.43, .48}
    drops = [cell for cell in grid if cell["task"] == "airborne"]
    assert len(drops) == 2
    for cell in drops:
        patch, count = scenario_override(spec, cell, 32)
        assert patch["jump"]["air_clearance_start_m"] == [cell["drop_m"]]*2
        assert quota_counts(count, {**spec, **patch, "jump": spec["jump"]})["airborne"] == 32
