"""Regression coverage for V24's narrow reward gate and native PPO storage hook."""
from importlib.metadata import PackageNotFoundError, version

import pytest
import torch

from wheeled_tasks.wheelbipe_port.advantage import attach_task_advantage_normalization
from wheeled_tasks.wheelbipe_port.mixed_curriculum import validate
from wheeled_tasks.wheelbipe_port.motion import replace_motion_terms, stationary_command_mask
from wheeled_tasks.wheelbipe_port.training_profile import (
    MOTION_JUMP_PROFILE, ZERO_HOLD_PROFILE, specification,
)


@pytest.mark.parametrize("budget", (None, 1200))
def test_v24_keeps_v23_course_and_workload(budget):
    baseline = validate(specification(MOTION_JUMP_PROFILE, budget))
    candidate = validate(specification(ZERO_HOLD_PROFILE, budget))
    for key in ("schema", "status", "base_profile", "advantage_normalization"):
        candidate.pop(key)
        baseline.pop(key, None)
    assert candidate["motion"].pop("zero_speed_tracking")["tracking_sigma_m_s"] == .05
    assert candidate == baseline
    if budget is not None:
        assert [phase["start_update"] for phase in candidate["phases"]] == [0, 108, 300, 600]
        assert candidate["special_mode_starts"]["spin_mid"] == 750
        assert candidate["jump"]["moving_jump"]["full_update"] == 510


def test_only_eligible_zero_command_stand_and_height_change_tracking_reward():
    baseline = specification(MOTION_JUMP_PROFILE)
    candidate = specification(ZERO_HOLD_PROFILE)
    # Stand, height, spin, stopped dash, active jump, slow translation/yaw,
    # reset grace, and a fully still stand lane.
    roles = ("stand", "height", "spin", "dash", "jump", "stand", "height", "stand", "stand")
    commands = torch.zeros(len(roles), 3)
    commands[2, 2] = 10.
    commands[5, 0] = .05
    commands[6, 2] = .05
    speed = torch.tensor([.066, -.066, .066, .066, .066, .066, .066, .066, 0.])
    eligible = torch.tensor([True, True, True, True, False, True, True, False, True])
    stationary = stationary_command_mask(commands, torch.tensor([
        role in candidate["motion"]["zero_speed_tracking"]["tasks"] for role in roles]))
    terms = {key: torch.ones_like(speed) for key in ("track_lin_vel_xy", "track_lin_vel_xy_square")}
    before = replace_motion_terms(dict(terms), commands[:, 0], speed, eligible, baseline["motion"])
    after = replace_motion_terms(dict(terms), commands[:, 0], speed, eligible, candidate["motion"],
                                 stationary=stationary)
    assert torch.equal(after["motion_tracking"][2:], before["motion_tracking"][2:])
    assert torch.all(after["motion_tracking"][:2] < .2)
    assert torch.all(before["motion_tracking"][:2] > .89)
    assert torch.equal(after["motion_tracking"][:1], after["motion_tracking"][1:2])
    for key in terms.keys() | {"motion_error"}:
        assert torch.equal(before[key], after[key])


def test_per_task_normalization_changes_actor_advantages_only():
    try:
        installed = version("rsl-rl-lib")
    except PackageNotFoundError:
        installed = None
    if installed != "2.3.3":
        pytest.skip("Native V24 PPO runs with pinned RSL-RL 2.3.3")
    from rsl_rl.algorithms import PPO
    from rsl_rl.modules import ActorCritic

    policy = ActorCritic(2, 2, 1, actor_hidden_dims=[4], critic_hidden_dims=[4])
    ppo = PPO(policy, gamma=.99, lam=.95)
    ppo.init_storage("rl", 5, 4, [2], [2], [1])
    storage = ppo.storage
    roles = torch.tensor([1, 0, 1, 2, 0])
    tasks = ("stand", "spin", "constant")
    settings = specification(ZERO_HOLD_PROFILE)["advantage_normalization"]
    native = storage.compute_returns
    metrics = attach_task_advantage_normalization(ppo, roles, tasks, settings)
    storage.step = 4
    storage.rewards.copy_(torch.arange(4).view(4, 1, 1)*torch.tensor([9., .01, 13., 0., .02]).view(1, 5, 1))
    storage.dones.fill_(1)
    native(torch.zeros(5, 1), ppo.gamma, ppo.lam, normalize_advantage=False)
    raw, returns = storage.advantages.clone(), storage.returns.clone()
    with torch.inference_mode():
        ppo.compute_returns(torch.zeros(5, 2))

    assert torch.equal(storage.returns, returns)
    for index, task in enumerate(tasks):
        values = storage.advantages[:, roles == index]
        original = raw[:, roles == index]
        assert float(metrics[f"TaskAdvantage/{task}/raw_std"]) == pytest.approx(float(original.std()))
        assert float(values.mean()) == pytest.approx(0., abs=1.e-6)
        assert float(values.std()) == pytest.approx(0. if task == "constant" else 1., abs=1.e-6)
    ((_, _, _, _, advantage_batch, return_batch, *_),) = storage.mini_batch_generator(1, 1)
    assert torch.equal(advantage_batch.flatten().sort().values, storage.advantages.flatten().sort().values)
    assert torch.equal(return_batch.flatten().sort().values, returns.flatten().sort().values)
