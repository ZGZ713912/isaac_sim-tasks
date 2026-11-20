from copy import deepcopy
from importlib.metadata import version

import pytest
import torch

from wheeled_tasks.wheelbipe_port.action_smoothness import (
    ObservationPerturbation, StandstillGate, temporal_indices, validate_settings,
)
from wheeled_tasks.wheelbipe_port.training_profile import specification


def settings():
    return specification("foundation-jump-v13")["caps"]


def test_v13_adds_only_the_training_regularizer():
    v12 = specification("foundation-jump-v12")
    v13 = specification("foundation-jump-v13")
    validate_settings(v13["caps"], v13["policy_hz"])
    assert v13["caps"]["spatial_weight"] > v13["caps"]["temporal_weight"] > 0
    assert set(v13) - set(v12) == {"caps"}
    assert all(v12[k] == v13[k] for k in v12.keys() - {"schema", "status"})


def test_standstill_gate_protects_launch_braking_turning_and_touchdown():
    # Lanes represent stand, a slow command, a dash, a jump, braking,
    # turning, and a lane with a wheel off the floor.
    allowed = torch.tensor([True, True, False, False, True, True, True])
    gate = StandstillGate(settings(), allowed, .02)
    command = torch.zeros((7, 3))
    command[1, 0] = .21
    command[5, 2] = .8
    height = torch.full((7,), .305)
    velocity = torch.zeros_like(command)
    velocity[4, 0] = .7
    yaw = torch.zeros(7)
    gravity_z = -torch.ones(7)
    support = torch.full((7, 2), 20.)
    support[6, 1] = 0

    def sample():
        return gate.sample(command, height, velocity, yaw, gravity_z, support)

    for _ in range(25):
        assert not sample().any()
    assert sample().tolist() == [[True, True], [True, False], *[[False, False]]*5]

    command[0, 0] = .21
    velocity[4] = 0
    support[6, 1] = 20
    for _ in range(25):
        mask = sample()
        assert not mask[[0, 4, 6]].any()
    assert sample()[[0, 4, 6]].tolist() == [[True, False], [True, True], [True, True]]

    # Changing a settled height or going through a reset invalidates the pair.
    height[4] += .01
    gate.reset(torch.arange(7) == 6)
    assert not sample()[[4, 6]].any()


def test_perturbation_keeps_commands_and_pairs_the_same_leg_axes():
    perturb = ObservationPerturbation(settings(), .02, "cpu")
    history = torch.randn(20, 5, 35)
    delta = (perturb(history.flatten(1)).reshape_as(history)-history)
    assert torch.count_nonzero(delta).item() > 0
    changed = delta.abs().sum((0, 1)).nonzero().flatten().tolist()
    assert changed == [5, 16, 17, 18, 19]
    torch.testing.assert_close(delta[:, :, 16], delta[:, :, 18], atol=3.e-7, rtol=0.)
    torch.testing.assert_close(delta[:, :, 17], delta[:, :, 19], atol=3.e-7, rtol=0.)
    assert delta[:, :, 5].abs().max() <= .025001
    assert delta[:, :, 16:].abs().max() <= .010001


def test_temporal_pairs_join_consecutive_samples_of_the_same_lane():
    mask = torch.tensor([[True, True], [True, True], [False, True], [True, True]])
    done = torch.tensor([[True, False], [False, False], [False, True], [False, False]])[:, :, None]
    assert temporal_indices(mask, done).tolist() == [3, 5]


@pytest.mark.parametrize("eligible", [False, True])
def test_actor_update_with_and_without_quiet_samples(eligible):
    td = pytest.importorskip("tensordict")
    pytest.importorskip("rsl_rl")
    if version("rsl-rl-lib") != "3.0.1":
        pytest.skip("Wheelbipe uses the pinned RSL-RL 3.0.1 runtime")
    from rsl_rl.algorithms import PPO
    from rsl_rl.modules import ActorCritic
    from wheeled_tasks.wheelbipe_port.smoothness_ppo import ActionSmoothnessPPO

    count, steps = 4, 6
    torch.manual_seed(107)
    obs = [td.TensorDict({"policy": torch.randn(count, 175), "critic": torch.randn(count, 78)}, [count])
           for _ in range(steps+1)]
    rewards = torch.randn(steps, count)
    policy = ActorCritic(obs[0], {"policy": ["policy"], "critic": ["critic"]}, 6,
                         actor_hidden_dims=[16], critic_hidden_dims=[16])
    gate = StandstillGate(settings(), torch.ones(count, dtype=torch.bool), .02)
    base = PPO(policy, num_learning_epochs=2, num_mini_batches=2)
    caps = ActionSmoothnessPPO(deepcopy(policy), settings=settings(), gate=gate,
        sample_gate=lambda: torch.full((count, 2), eligible, dtype=torch.bool), policy_dt=.02,
        num_learning_epochs=2, num_mini_batches=2)
    results = []
    for alg in (base, caps):
        alg.init_storage("rl", count, steps, obs[0], [6])
        torch.manual_seed(219)
        with torch.inference_mode():
            for tick in range(steps):
                alg.act(obs[tick])
                dones = torch.zeros(count, dtype=torch.bool)
                if tick == 1:
                    dones[0] = True
                alg.process_env_step(obs[tick+1], rewards[tick], dones, {})
            alg.compute_returns(obs[-1])
        results.append(alg.update())

    assert all(torch.isfinite(torch.tensor(v)) for v in results[1].values())
    if eligible:
        assert caps.smoothness_metrics["CAPS/temporal_pairs"] == (steps-1)*count-2
        assert results[1]["caps_weighted"] > 0
        assert not torch.equal(base.policy.actor[-1].weight, caps.policy.actor[-1].weight)
    else:
        assert results[1]["caps_weighted"] == 0.
        assert caps.smoothness_metrics["CAPS/spatial_samples"] == 0
        for key, value in base.policy.state_dict().items():
            torch.testing.assert_close(value, caps.policy.state_dict()[key], atol=0., rtol=0.)
