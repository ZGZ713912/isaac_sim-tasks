"""V24 isolated step-down course: geometry, command isolation and recovery."""
import math

import pytest
import torch

from wheeled_tasks.wheelbipe_port.mixed_curriculum import TaskSchedule, validate, quota_counts
from wheeled_tasks.wheelbipe_port.training_profile import specification, phase_for_update, configure_profile
from wheeled_tasks.wheelbipe_port.terrain_objectives import TerrainObjectives
from wheeled_tasks.wheelbipe_port.scenario_evaluation import scenario_grid, scenario_override
from test_wheelbipe_foundation_profile import fake_cfg


def test_v24_adds_only_step_down_and_scales_every_milestone():
    spec = validate(specification("foundation-jump-v24", 1200))
    assert len(spec["tasks"]) == 10
    assert not {"slope", "bump", "platform", "balls"}.intersection(spec["tasks"])
    assert spec["step_down"]["unlock"]["full_update"] == 540
    assert spec["step_down"]["heading_ramp"] == [180, 540]
    assert spec["step_down"]["speed_ramp"] == [180, 480]
    assert sum(quota_counts(512, spec).values()) == 512
    cfg = fake_cfg()
    configure_profile(cfg, "foundation-jump-v24")
    assert cfg.port_leg_kp == (90., 28.)
    assert cfg.rewards["step_down_leg_reach"] == -1.5


def test_schedule_covers_straight_and_both_slants_with_no_jump_request():
    spec = specification("foundation-jump-v24")
    s = TaskSchedule(2048, "cpu", 214, spec)
    ids = torch.arange(2048)
    s.reset(ids, 20000)
    lane = s.mask("step_down")
    yaw = s.terrain.yaw[lane]
    assert (yaw == 0).any() and (yaw < 0).any() and (yaw > 0).any()
    assert yaw.abs().max() <= math.pi/4
    assert s.terrain.active[lane].all()
    assert len(s.terrain.terrain_height[lane].unique()) == 7
    phase = dict(phase_for_update(20000, spec), completed_update=20000)
    command, _ = s.update_commands(torch.ones(2048), phase)
    assert (command[lane, 0] >= .4).all() and (command[lane, 0] <= 1.5).all()
    assert (command[lane, 1:] == 0).all()
    assert not s.requesters()[lane].any()
    assert torch.isfinite(s.support_height(torch.zeros(2048, 2, 2))).all()
    objectives = TerrainObjectives(s, .005, torch.full((2048,), 21.44), max_leg_reach=[.3784,.3766])
    objectives.reset(ids)
    assert objectives.bump is None
    terms = objectives.reward_terms(torch.ones(2048), .02)
    assert all(torch.isfinite(value).all() for value in terms.values())


def test_readonly_grid_covers_full_height_direction_domain():
    spec = specification("foundation-jump-v24")
    grid = scenario_grid("step_down", tasks=spec["tasks"], step_down_cfg=spec["step_down"])
    assert len(grid) == 7*3*9
    for cell in (grid[0], grid[-1]):
        patch, count = scenario_override(spec, cell, 16)
        assert count >= 16
        assert patch["step_down"]["lane_heights_m"] == [cell["rise"]]
        assert "heading_ramp" not in patch["step_down"]
        from copy import deepcopy
        merged = deepcopy(spec)
        merged["step_down"].update(patch["step_down"])
        if "heading_ramp" not in patch["step_down"]:
            merged["step_down"].pop("heading_ramp", None)
        validate(merged)


@pytest.mark.parametrize("first", (0, 1))
def test_support_latency_records_each_wheel_and_reset_clears_it(first):
    from test_wheelbipe_jump_v11 import step_down_case

    observer, lane, sample = step_down_case()
    sample(.9)
    beyond = tuple(side == first for side in range(2))
    loads = tuple(0. if side == first else 100. for side in range(2))
    sample(1., beyond=beyond, loads=loads)
    assert not observer.support_acquired.any()
    bottom = tuple(0. if side == first else .1 for side in range(2))
    reach = tuple(.345 if side == first else .245 for side in range(2))
    sample(1.15, beyond=beyond, bottom=bottom, reach=reach)
    assert observer.support_acquired[lane, first].all()
    assert not observer.support_acquired[lane, 1-first].any()
    torch.testing.assert_close(observer.first_support_delay[lane, first], torch.full_like(observer.first_support_delay[lane, first], .15))
    observer.reset(lane.nonzero().flatten())
    assert not observer.support_acquired.any()
    assert not observer.support_delay_integral.any()


def test_step_down_only_objectives_observe_without_slope_or_bump():
    from wheeled_tasks.wheelbipe_port.mixed_curriculum import JumpObserver

    s = TaskSchedule(80, "cpu", 214, specification("foundation-jump-v24"))
    s.reset(torch.arange(80), 20000)
    mass = torch.full((80,), 21.44)
    o = TerrainObjectives(s, .005, mass, max_leg_reach=[.3784,.3766])
    jump = JumpObserver(s, .005, mass)
    z = torch.zeros(80)
    xy = torch.zeros(80, 2)
    wheels = torch.zeros(80, 2, 2)
    surface = s.support_height(wheels)
    age = z+.5
    o.begin_interval(age, xy, s.commands, jump, .02)
    o.observe(age, xy, wheels, surface, surface, torch.ones(80, 2)*100.,
              s.height+s.terrain.terrain_height, z, torch.tensor([0.,0.,-1.]).expand(80, -1),
              z, z, z, z, None, jump, leg_reach=torch.ones(80, 2)*.245)
    assert o.step_down.seen_top[s.mask("step_down")].all()
    o.finish(torch.ones(80, dtype=torch.bool), torch.zeros(80, dtype=torch.bool), jump)
    assert torch.isfinite(o.metrics()["Mixed/step_down/success_fraction"])
