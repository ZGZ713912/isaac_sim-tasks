"""Verify the new curriculum and its deferred native ball activation."""
import torch

from wheeled_tasks.wheelbipe_port.mixed_curriculum import TaskSchedule
from wheeled_tasks.wheelbipe_port.training_profile import configure_profile, physics_frequency, specification
from test_wheelbipe_foundation_profile import fake_cfg


def test_v12_doubles_only_the_band_costs_and_defers_ball_simulation():
    previous = specification("foundation-jump-v11")
    current = specification("foundation-jump-v12")
    assert current["schema"] == "wheelbipe-foundation-jump-v12"
    assert {key for key in current if current[key] != previous[key]} == {
        "schema", "status", "oscillation", "balls",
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
    assert current["oscillation"]["reward_weights"] == expected
    assert current["balls"] == {**previous["balls"], "defer_simulation_until_unlock": True}

    cfg = fake_cfg()
    configure_profile(cfg, "foundation-jump-v12")
    assert cfg.observation_space == 175
    assert physics_frequency(cfg.port_mixed_spec) == 400
    assert {key: cfg.rewards[key] for key in expected} == expected


def test_ball_simulation_activates_once_on_first_unlocked_ball_reset():
    from types import SimpleNamespace
    from wheeled_tasks.wheelbipe_port.ball_field import BallField

    spec = specification("foundation-jump-v12", 10000)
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
