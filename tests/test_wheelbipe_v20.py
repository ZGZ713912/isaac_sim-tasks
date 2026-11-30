"""Regressions for the rigid course and its pinned PPO storage interface."""

from importlib.metadata import version

import pytest
import torch

from wheeled_tasks.wheelbipe_port.mixed_curriculum import TaskSchedule, quota_counts, validate
from wheeled_tasks.wheelbipe_port.real2sim import V20_RIGID_SCHEMA, control_substeps, load
from wheeled_tasks.wheelbipe_port.rsl_compat import WheelbipeRsl233Env
from wheeled_tasks.wheelbipe_port.terrain_curriculum import JUMP, STAND
from wheeled_tasks.wheelbipe_port.terrain_objectives import TerrainObjectives
from wheeled_tasks.wheelbipe_port.training_profile import (
    FULL_CURRICULUM_PROFILE, STEP_UP_PROFILE, configure_profile, physics_frequency, specification,
)

from test_wheelbipe_foundation_profile import fake_cfg


def test_v20_keeps_the_full_v16_course_without_a_ball_field():
    prior = specification(STEP_UP_PROFILE)
    course = specification(FULL_CURRICULUM_PROFILE)
    for key in ("tasks", "task_fractions", "platform", "jump", "slope", "step_down", "bump", "motion"):
        assert course[key] == prior[key]
    assert len(course["tasks"]) == 13
    assert course["total_updates"] == 20000
    assert "caps" not in course and "balls" not in course
    validate(course)
    with pytest.raises(ValueError, match="Course scaling"):
        specification(FULL_CURRICULUM_PROFILE, 21000)
    schedule = TaskSchedule(128, "cpu", 214, course)
    assert set(quota_counts(128, course)) == set(schedule.tasks)
    for update in (0, 1200, 6500, 14000, 20000):
        schedule.reset(torch.arange(128), update)
        assert schedule.terrain.limits()["coverage"] == 0.
    mass = torch.full_like(schedule.height, 9.)
    assert TerrainObjectives(schedule, .005, mass, max_leg_reach=torch.full((2,), .37)).balls is None


def test_slope_jump_requests_do_not_change_immutable_task_quotas():
    course = specification(FULL_CURRICULUM_PROFILE)
    schedule = TaskSchedule(1024, "cpu", 214, course)
    schedule.terrain.mode[schedule.mask("slope")] = STAND
    slope_lane = schedule.terrain.ids["slope"][0]
    schedule.terrain.mode[slope_lane] = JUMP
    assert schedule.requesters()[slope_lane]
    assert not schedule.mask("jump")[slope_lane]
    assert int(schedule.mask("jump").sum()) == quota_counts(1024, course)["jump"]
    schedule.terrain.mode[slope_lane] = STAND
    assert not schedule.requesters()[slope_lane]


def test_v20_uses_the_identified_motor_data_with_native_armature():
    cfg = fake_cfg()
    configure_profile(cfg, FULL_CURRICULUM_PROFILE)
    rigid = cfg.port_real2sim
    prior = load(specification(STEP_UP_PROFILE)["real2sim"])
    for key in ("leg_plant", "wheel_response", "dm_feedback", "wheel_speed_quantum_rad_s", "leg_armature",
                "leg_friction", "leg_feedback", "gas_spring_plant"):
        assert rigid[key] == prior[key]
    assert cfg.observation_space == 175
    assert rigid["schema"] == V20_RIGID_SCHEMA
    assert "leg_transmission" not in rigid
    assert physics_frequency(cfg.port_mixed_spec) == 200
    assert control_substeps(rigid, .005, 4) == 1


def test_v20_native_ppo_masks_excluded_privileged_samples(tmp_path):
    pytest.importorskip("rsl_rl")
    if version("rsl-rl-lib") != "2.3.3":
        pytest.skip("Requires the V20 RSL-RL environment")
    from rsl_rl.runners import OnPolicyRunner
    from wheeled_algo.recovery_rollout import attach_recovery_rollout_mask

    class Env:
        num_envs, num_actions, max_episode_length, device = 4, 6, 100, "cpu"
        episode_length_buf = torch.zeros(num_envs, dtype=torch.long)

        def get_observations(self):
            return {"policy": torch.zeros(4, 175), "critic": torch.ones(4, 78)}

        def step(self, actions):
            learning = torch.tensor([False, True, True, True])
            return (self.get_observations(), torch.arange(4).float(), torch.zeros(4, dtype=torch.long),
                    dict(policy_learning_mask=learning, policy_bootstrap_mask=learning,
                         time_outs=torch.zeros(4, dtype=torch.bool)))

    env = WheelbipeRsl233Env(Env())
    cfg = dict(policy=dict(class_name="ActorCritic", actor_hidden_dims=[8], critic_hidden_dims=[8]),
               algorithm=dict(class_name="PPO", num_mini_batches=2, num_learning_epochs=1),
               num_steps_per_env=4, save_interval=1, empirical_normalization=False)
    runner = OnPolicyRunner(env, cfg, log_dir=str(tmp_path), device="cpu")
    mask = attach_recovery_rollout_mask(runner.alg, num_envs=4, wheelbipe=True)
    storage = runner.alg.storage
    assert storage.observations.shape[-1] == 175 and storage.privileged_observations.shape[-1] == 78

    native_update = mask._update

    def check_critic_samples():
        assert runner.alg.storage.privileged_observations.shape == (1, 12, 78)
        assert (runner.alg.storage.privileged_observations == 1.).all()
        return native_update()

    mask._update = check_critic_samples
    runner.learn(1)
    runner.writer.close()
    assert mask.metrics["script_or_blend_transitions"] == 4
    assert runner.alg.storage is storage and storage.step == 0
    assert runner.alg.optimizer.state
