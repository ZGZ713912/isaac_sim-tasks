"""Verify the V12 training quotas and opt-in ball evaluation."""
import torch

from wheeled_tasks.wheelbipe_port.mixed_curriculum import TaskSchedule, quota_counts
from wheeled_tasks.wheelbipe_port.scenario_evaluation import scenario_grid, scenario_override
from wheeled_tasks.wheelbipe_port.terrain_objectives import TerrainObjectives
from wheeled_tasks.wheelbipe_port.training_profile import configure_profile, physics_frequency, specification
from test_wheelbipe_foundation_profile import fake_cfg


def test_v12_doubles_the_band_costs_and_moves_ball_quota_to_standing():
    previous = specification("foundation-jump-v11")
    current = specification("foundation-jump-v12")
    assert current["schema"] == "wheelbipe-foundation-jump-v12"
    assert {key for key in current if current[key] != previous[key]} == {
        "schema", "status", "interpretation", "oscillation", "balls", "tasks",
        "task_fractions", "terrain_reward_weights",
    }
    assert {key: value for key, value in current["oscillation"].items()
            if key not in ("reward_weights", "weight_basis")} == {
        key: value for key, value in previous["oscillation"].items() if key != "reward_weights"
    }
    old_weights = previous["oscillation"]["reward_weights"]
    expected = dict(
        leg_common_oscillation=old_weights["leg_common_oscillation"] * 2,
        wheel_command_oscillation=old_weights["wheel_command_oscillation"] * 2,
        wheel_target_saturation=old_weights["wheel_target_saturation"],
    )
    assert current["tasks"] == [task for task in previous["tasks"] if task != "balls"]
    assert current["task_fractions"] == {
        **{task: fraction for task, fraction in previous["task_fractions"].items() if task != "balls"},
        "stand": .12,
    }
    assert quota_counts(1024, current)["stand"] == 123
    assert current["oscillation"]["reward_weights"] == expected
    ball_weights = current["balls"]["evaluation_reward_weights"]
    assert current["terrain_reward_weights"] == {
        key: weight for key, weight in previous["terrain_reward_weights"].items() if key not in ball_weights
    }
    assert ball_weights == {key: previous["terrain_reward_weights"][key] for key in ("balls_level", "balls_events")}

    cfg = fake_cfg()
    configure_profile(cfg, "foundation-jump-v12")
    assert cfg.observation_space == 175
    assert physics_frequency(cfg.port_mixed_spec) == 400
    assert {key: cfg.rewards[key] for key in expected} == expected
    assert not any(key in cfg.rewards for key in ball_weights)


def test_v12_balls_are_allocated_only_in_the_ball_evaluation_suite():
    spec = specification("foundation-jump-v12")
    schedule = TaskSchedule(128, "cpu", 214, spec)
    schedule.reset(torch.arange(128), 20000)
    assert "balls" not in schedule.terrain.ids
    assert schedule.terrain.limits()["coverage"] == 0.
    assert not schedule.terrain.coverage.any()
    assert not any(cell["task"] == "balls" for cell in scenario_grid("retention", tasks=spec["tasks"]))
    mass = torch.full_like(schedule.height, 9.)
    assert TerrainObjectives(schedule, .0025, mass, max_leg_reach=torch.full((2,), .37)).balls is None

    grid = scenario_grid("balls", tasks=spec["tasks"])
    assert len(grid) == 21
    patch, count = scenario_override(spec, grid[0], 16)
    evaluation = {**spec, **patch, "terrain_reward_weights": spec["terrain_reward_weights"] | patch["terrain_reward_weights"]}
    assert patch["terrain_reward_weights"] == spec["balls"]["evaluation_reward_weights"]
    assert quota_counts(count, evaluation)["balls"] == 16
    schedule = TaskSchedule(count, "cpu", 214, evaluation)
    ball_lanes = schedule.mask("balls")
    assert schedule.terrain.active[ball_lanes].all()
    torch.testing.assert_close(schedule.terrain.coverage[ball_lanes], torch.full((16,), .3))
    mass = torch.full_like(schedule.height, 9.)
    assert TerrainObjectives(schedule, .0025, mass, max_leg_reach=torch.full((2,), .37)).balls is not None


def test_ball_simulation_activates_once_on_first_unlocked_ball_reset():
    from types import SimpleNamespace
    from wheeled_tasks.wheelbipe_port.ball_field import BallField

    spec = specification("foundation-jump-v11", 10000)
    spec["balls"].update(defer_simulation_until_unlock=True, patch_side_m=.1, layouts=2)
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
