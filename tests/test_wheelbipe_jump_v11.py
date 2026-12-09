"""V11 removes stair jumps while retaining terrain and V10 motion history."""
from copy import deepcopy

import pytest
import torch

from wheeled_tasks.wheelbipe_port.mixed_curriculum import (
    TaskSchedule, quota_counts, reward_names, tasks_for, validate,
)
from wheeled_tasks.wheelbipe_port.scenario_evaluation import scenario_grid, scenario_override
from wheeled_tasks.wheelbipe_port.terrain_objectives import STEP_DOWN_SUPPORT_TERMS, StepDownObserver
from wheeled_tasks.wheelbipe_port.training_profile import (
    configure_profile, phase_for_update, physics_frequency, specification,
)
from test_wheelbipe_foundation_profile import fake_cfg


def test_v11_removes_platform_and_transfers_its_quota_to_jump():
    old, new = specification("foundation-jump-v10"), specification("foundation-jump-v11")
    assert tasks_for(new) == tuple(t for t in old["tasks"] if t != "platform")
    assert "platform" not in new
    assert new["task_fractions"]["jump"] == .24
    for task in new["tasks"]:
        if task != "jump":
            assert new["task_fractions"][task] == old["task_fractions"][task]
    for key in ("slope", "bump", "motion", "motion_reward_weights",
                "control", "phases", "parameter_overrides"):
        assert new[key] == old[key]
    balls = dict(new["balls"])
    assert balls.pop("defer_simulation_until_unlock") is True
    assert balls == old["balls"]
    assert {key: value for key, value in new["step_down"].items() if key != "support_recovery"} == old["step_down"]
    counts = quota_counts(2048, new)
    assert sum(counts.values()) == 2048 and min(counts.values()) > 0
    assert "platform" not in counts
    assert not any(name.startswith("platform_") for name in reward_names(new))
    cfg = fake_cfg()
    configure_profile(cfg, "foundation-jump-v11")
    assert cfg.observation_space == 175 and cfg.port_motion == old["motion"]
    assert all(cfg.rewards[key] < 0. for key in STEP_DOWN_SUPPORT_TERMS)
    assert not set(STEP_DOWN_SUPPORT_TERMS).intersection(reward_names(old))


def test_elastic_profile_uses_400hz_plant_with_original_policy_and_feedback():
    old, new = specification("foundation-jump-v10"), specification("foundation-jump-v11")
    assert physics_frequency(old) == old["physics_and_feedback_pd_hz"] == new["feedback_pd_hz"] == 200
    assert physics_frequency(new) == physics_frequency(new, 400) == 400
    assert new["policy_hz"] == old["policy_hz"] == 50
    with pytest.raises(ValueError, match="requires --physics-hz 400"):
        physics_frequency(new, 200)
    with pytest.raises(ValueError, match="requires --physics-hz 200"):
        physics_frequency(old, 400)


def test_ball_simulation_activates_once_on_first_unlocked_ball_reset():
    from types import SimpleNamespace
    from wheeled_tasks.wheelbipe_port.ball_field import BallField

    spec = specification("foundation-jump-v11", 10000)
    spec["balls"].update(patch_side_m=.1, layouts=2)
    schedule = TaskSchedule(100, "cpu", 214, spec)
    field = BallField(schedule, 214)
    paths = [f"/World/envs/env_{lane}/Balls/b_{ball}"
             for lane in field.lanes.tolist() for ball in range(field.count)]

    class BallView:
        count = len(paths)
        prim_paths = paths
        flags = torch.zeros(count, 1, dtype=torch.uint8)
        wakes = writes = 0

        def get_disable_simulations(self):
            return self.flags.clone()

        def set_disable_simulations(self, flags, indices):
            self.flags[indices.long()] = flags[indices.long()]

        def wake_up(self, indices):
            assert not self.flags[indices.long()].any()
            self.wakes += 1

        def set_transforms(self, data, indices):
            assert not self.flags[indices.long()].any()
            self.writes += 1

        def set_velocities(self, data, indices):
            assert not self.flags[indices.long()].any()

    view = BallView()
    sim = SimpleNamespace(physics_sim_view=SimpleNamespace(create_rigid_body_view=lambda _: view))
    unlock, _ = spec["balls"]["coverage_ramp"]
    origin = torch.zeros(100, 3)
    field.bind(sim, course_update=unlock-1)
    assert unlock == 6000 and view.flags.all()
    assert field.diagnostics(origin)["simulated_bodies"] == 0

    schedule.reset(field.lanes, unlock-1)
    rng_before = schedule.generator.get_state()
    field.reset(field.lanes, origin)
    rng_after = schedule.generator.get_state()
    schedule.generator.set_state(rng_before)
    schedule.random(len(field.lanes))
    schedule.random(len(field.lanes))
    assert torch.equal(schedule.generator.get_state(), rng_after)
    assert view.writes == 0 and view.wakes == 0

    other_lanes = (~schedule.mask("balls")).nonzero().flatten()
    schedule.reset(other_lanes, unlock)
    field.reset(other_lanes, origin)
    assert view.flags.all()
    schedule.reset(field.lanes, unlock)
    assert schedule.terrain.active[field.lanes].all()
    field.reset(field.lanes, origin)
    field.reset(field.lanes, origin)
    assert not view.flags.any() and view.writes == 2 and view.wakes == 1


def test_v11_schedule_keeps_terrain_and_samples_both_moving_jump_directions():
    spec = specification("foundation-jump-v11")
    schedule = TaskSchedule(2048, "cpu", 214, spec)
    assert not schedule.has_platform and schedule.terrain is not None
    assert not schedule.mask("platform").any()
    update = 7000
    schedule.reset(torch.arange(2048), update)
    phase = dict(phase_for_update(update, spec), completed_update=update)
    commands, _ = schedule.update_commands(torch.zeros(2048), phase)
    speed = commands[schedule.mask("jump"), 0]
    moving = speed[speed.abs() > 0]
    assert moving.min() < -1. and moving.max() > 1.
    assert moving.abs().min() >= .3 and moving.abs().max() <= 1.5
    assert .45 < len(moving)/len(speed) < .55
    schedule.reference(torch.zeros(2048))
    scaled = specification("foundation-jump-v11", 10000)
    assert scaled["jump"]["moving_jump"]["full_update"] == 3500
    assert scaled["jump"]["moving_jump"]["speed_range_m_s"] == [.3, 1.5]


def test_v11_regression_and_retention_do_not_reintroduce_platform():
    spec = specification("foundation-jump-v11")
    for suite in ("regression", "retention"):
        cells = scenario_grid(suite, tasks=spec["tasks"])
        assert cells and not any(cell["task"] == "platform" for cell in cells)
        for cell in cells:
            patch, _ = scenario_override(spec, cell, 16)
            override = deepcopy(spec)
            def merge(target, values):
                for key, value in values.items():
                    if isinstance(value, dict) and isinstance(target.get(key), dict):
                        merge(target[key], value)
                    else:
                        target[key] = value
            merge(override, patch)
            validate(override)
    assert any(cell["task"] == "platform" for cell in scenario_grid("regression"))


def test_v11_still_rejects_incomplete_terrain_groups():
    spec = specification("foundation-jump-v11")
    spec["tasks"].remove("slope")
    with pytest.raises(ValueError, match="Unsupported mixed task list"):
        validate(spec)


def step_down_case(rise=.10):
    spec = specification("foundation-jump-v11")
    size, dt = 100, .005
    schedule = TaskSchedule(size, "cpu", 214, spec)
    schedule.reset(torch.arange(size), 20000)
    lane = schedule.mask("step_down")
    schedule.terrain.terrain_height[lane] = rise
    schedule.height[lane] = .305
    observer = StepDownObserver(schedule, dt, torch.full((size,), 21.44), max_leg_reach=[.3784, .3766])
    origin = torch.zeros_like(schedule.height)
    speed = origin+.8

    def sample(age, *, beyond=(False, False), bottom=None, reach=(.245, .245),
               height=None, loads=(100., 100.), vz=0., begin=True):
        if begin:
            observer.begin_interval()
        xy = torch.zeros(size, 2, 2)
        xy[..., 0] = torch.where(torch.tensor(beyond), 2.01, 1.99)
        support = schedule.support_height(xy)
        bottoms = origin.new_tensor((rise, rise) if bottom is None else bottom).expand(size, 2)
        z = .305+rise if height is None else height
        observer.observe(origin+age, xy, bottoms, support, origin.new_tensor(loads).expand(size, 2),
                         origin+z, origin+vz, origin, origin, speed, speed, origin,
                         leg_reach=origin.new_tensor(reach).expand(size, 2))
        terms = observer.reward_terms(origin, origin, speed, speed, origin, .02)
        costs = torch.stack([terms[key] for key in STEP_DOWN_SUPPORT_TERMS], dim=-1)
        assert (costs[~lane] == 0.).all()
        return costs[lane]

    return observer, lane, sample


@pytest.mark.parametrize("first", [0, 1])
def test_v11_step_down_tracks_each_leg_after_its_own_edge_departure(first):
    observer, lane, sample = step_down_case()
    sample(.9)
    assert observer.seen_top[lane].all()
    one_past = tuple(side == first for side in range(2))
    assert (sample(1., beyond=one_past) == 0.).all()  # Wheel still loads the upper corner.
    assert not observer.wheel_departed.any()
    loads = tuple(0. if past else 100. for past in one_past)
    held_short = sample(1.005, beyond=one_past, loads=loads)
    assert (held_short[:, 1] > 0.).all()
    assert (observer.wheel_departed[lane] == torch.tensor(one_past)).all()

    bottom = tuple(0. if past else .10 for past in one_past)
    reach = tuple(.345 if past else .245 for past in one_past)
    torch.testing.assert_close(sample(1.15, beyond=one_past, bottom=bottom, reach=reach),
                               torch.zeros_like(held_short))
    assert (observer.lower_contact[lane] == torch.tensor(one_past)).all()
    assert not observer.landed.any()

    # With only the first wheel on the floor, the second gets its own target on departure.
    both_past = (True, True)
    second_unloaded = tuple(100. if past else 0. for past in one_past)
    assert (sample(1.16, beyond=both_past, bottom=bottom, reach=reach, loads=second_unloaded)[:, 1] > 0.).all()
    assert observer.wheel_departed[lane].all()
    assert not observer.landed.any()


def test_v11_step_down_holds_on_both_wheels_then_returns_height_and_reach():
    observer, lane, sample = step_down_case()
    sample(.9)
    floor = dict(beyond=(True, True), bottom=(0., 0.))
    extended = (.345, .345)
    sample(1., **floor, reach=extended, loads=(100., 0.))
    assert not observer.landed.any()
    sample(1.02, **floor, reach=extended)
    assert observer.landed[lane].all()
    shallow = (.245, .245)
    too_early = sample(1.06, **floor, height=.305, reach=shallow)
    assert (too_early[:, :2] > 0.).all()
    good = sample(1.28, **floor, height=.355, reach=(.295, .295), vz=-.375)
    torch.testing.assert_close(good, torch.zeros_like(good))
    assert (sample(1.49, **floor, reach=extended)[:, :2] > 0.).all()
    assert (sample(1.49, **floor, height=.305, reach=shallow) == 0.).all()
    assert (sample(1.53, **floor, reach=extended) == 0.).all()
    observer.reset(lane.nonzero().flatten())
    assert not observer.wheel_departed.any() and not observer.landed.any()
    assert (sample(0., **floor, reach=shallow, height=.305) == 0.).all()


def test_v11_step_down_reachable_height_and_physics_sample_scaling():
    observer, lane, sample = step_down_case(.25)
    sample(.9)
    cap = float(observer.height_limit)
    assert .426 < cap < .428
    both_past = dict(beyond=(True, True), loads=(0., 0.))
    reach_limits = tuple(observer.reach_limit.tolist())
    required_clearance = tuple(.555-.06-reach for reach in reach_limits)
    assert (sample(1., **both_past, bottom=required_clearance, reach=reach_limits) == 0.).all()
    dropped = dict(height=.475, vz=-1.4, bottom=(.17, .17))
    one = sample(1.005, **both_past, **dropped)
    assert (one > 0.).all()
    for _ in range(3):
        full_interval = sample(1.005, **both_past, **dropped, begin=False)
    torch.testing.assert_close(full_interval, 4*one)
    close = sample(1.32, beyond=(True, True), bottom=(0., 0.), height=cap, reach=(cap-.06,)*2)
    torch.testing.assert_close(close, torch.zeros_like(close))
    assert observer.landed[lane].all()


def test_v11_step_down_recovery_fits_inside_height_reward_suppression_window():
    spec = specification("foundation-jump-v11")
    spec["step_down"]["support_recovery"]["return_s"] = .51
    with pytest.raises(ValueError, match="Invalid step-down support and recovery settings"):
        validate(spec)
