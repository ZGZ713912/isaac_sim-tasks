from copy import deepcopy
from importlib.metadata import version
import math
import json
from pathlib import Path

import pytest
import torch

from wheeled_tasks.wheelbipe_port.action_smoothness import (
    GroundedRecoveryGate, ObservationPerturbation, SteadyMotionGate, temporal_indices, validate_settings,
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


def test_gate_preserves_standstill_grace():
    # Lanes represent stand, a slow command, a dash, a jump, braking,
    # turning, and a lane with a wheel off the floor.
    allowed = torch.tensor([True, True, False, False, True, True, True])
    gate = SteadyMotionGate(settings(), allowed, .02)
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
        return gate.sample(command, height, velocity[:, :2], velocity[:, 2], yaw, gravity_z, support)

    for _ in range(25):
        assert not sample().any()
    assert sample().tolist() == [[True, True, False], [True, False, False], *[[False, False, False]]*5]

    command[0, 0] = .21
    velocity[4] = 0
    support[6, 1] = 20
    for _ in range(25):
        mask = sample()
        assert not mask[[0, 4, 6]].any()
    assert sample()[[0, 4, 6]].tolist() == [[True, False, False], [True, True, False], [True, True, False]]

    # Changing a settled height or going through a reset invalidates the pair.
    height[4] += .01
    gate.reset(torch.arange(7) == 6)
    assert not sample()[[4, 6]].any()


def test_cruise_accepts_both_directions_and_keeps_11hz_out_of_the_acceleration_gate():
    dt = .02
    count = 4
    gate = SteadyMotionGate(settings(), torch.ones(count, dtype=torch.bool), dt)
    command = torch.zeros(count, 3)
    command[:, 0] = torch.tensor([.5, -.5, .095, 2.7])
    velocity = command[:, :2].clone()
    height = torch.full((count,), .305)
    zero = torch.zeros(count)
    support = torch.full((count, 2), 20.)
    for tick in range(100):
        velocity[:, 0] = command[:, 0]+.05*math.sin(2*math.pi*11.*tick*dt)
        mask = gate.sample(command, height, velocity, zero, zero, -torch.ones(count), support)
        if tick < 25:
            assert not mask.any()
        elif tick >= 50:
            assert mask.tolist() == [[True, False, True]]*count


def test_cruise_gate_closes_for_speed_transients_and_reopens_after_dwell():
    dt = .02
    count = 7
    allowed = torch.tensor([True, True, True, True, True, False, True])
    gate = SteadyMotionGate(settings(), allowed, dt)
    command = torch.zeros(count, 3)
    command[:, 0] = .5
    velocity = command[:, :2].clone()
    height = torch.full((count,), .305)
    vertical = torch.zeros(count)
    yaw = torch.zeros(count)
    support = torch.full((count, 2), 20.)

    def sample():
        return gate.sample(command, height, velocity, vertical, yaw, -torch.ones(count), support)

    for _ in range(26):
        mask = sample()
    assert mask[:, 2].tolist() == allowed.tolist()

    # One lane each for stop command, speed step with constant command,
    # steering, rollover/loss of support, height change, jump lane, and reset.
    command[0, 0] = 0.
    velocity[1, 0] = .25
    command[2, 2] = .8
    support[3, 1] = 0.
    height[4] += .04
    gate.reset(torch.arange(count) == 6)
    assert not sample().any()

    velocity[0, 0] = 0.
    velocity[1, 0] = .5
    for _ in range(25):
        mask = sample()
        assert not mask[[1, 2, 3, 5]].any()
    assert mask[0].tolist() == [False, False, False]
    mask = sample()
    assert mask[0].tolist() == [True, True, False]
    assert mask[4].tolist() == mask[6].tolist() == [True, False, True]


def test_tracking_acceleration_rejects_a_slow_ramp_under_a_fixed_command():
    dt = .02
    gate = SteadyMotionGate(settings(), torch.ones(1, dtype=torch.bool), dt)
    command = torch.tensor([[1., 0., 0.]])
    velocity = torch.tensor([[.5, 0.]])
    height = torch.tensor([.305])
    zero = torch.zeros(1)
    support = torch.full((1, 2), 20.)
    for tick in range(70):
        velocity[0, 0] = min(1.2, .5+.40*tick*dt)
        result = gate.sample(command, height, velocity, zero, zero, -torch.ones(1), support)
        assert not result.any()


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


def test_grounded_recovery_samples_tracked_motion_and_preserves_command_transients():
    root = Path(__file__).resolve().parents[1]
    study = json.loads((root/"contracts/wheelbipe_oscillation_recovery_v1.json").read_text())
    cfg = settings() | study["caps"]
    validate_settings(cfg, 50)
    gate = GroundedRecoveryGate(cfg, torch.tensor([True]*4+[False]),
                                torch.tensor([False]*3+[True, False]), .02)
    command = torch.tensor([[0., 0., 0.], [-.2, 0., 0.], [-.2, 0., .7], [0., 0., 0.], [0., 0., 0.]])
    height = torch.tensor([.23, .305, .305, .34, .305])
    gravity_z = -torch.ones(5)
    support = torch.full((5, 2), 20.)

    def measure():
        return gate.sample(command, height, command[:, :2], torch.zeros(5), command[:, 2], gravity_z, support)

    for _ in range(gate.settle_steps):
        assert not measure().any()
    active = measure()
    assert active[:, 0].tolist() == [True]*4+[False]
    assert active[:, 1].tolist() == [True, False, False, False, False]
    torch.testing.assert_close(active[:, 3:], torch.eye(5, dtype=torch.bool) & active[:, :1])

    support[0, 0] = 0.
    command[1, 0] = .8
    height[3] += .03
    active = measure()
    assert active[0, :2].tolist() == [True, False]
    assert not active[[1, 3]].any()
    for _ in range(gate.support_steps):
        active = measure()
    assert not active[0].any()
    gate.reset(torch.arange(5) == 2)
    assert not measure()[2].any()


def test_recovery_caps_leaves_stalled_reversed_and_braking_wheels_free():
    root = Path(__file__).resolve().parents[1]
    cfg = settings() | json.loads((root/"contracts/wheelbipe_oscillation_recovery_v1.json").read_text())["caps"]
    gate = GroundedRecoveryGate(cfg, torch.ones(8, dtype=torch.bool), torch.zeros(8, dtype=torch.bool), .02)
    command = torch.zeros((8, 3))
    command[:, 0] = torch.tensor([.2, -.2, .05, .2, -.2, 0., 0., 0.])
    command[6, 2] = .7
    velocity = torch.zeros((8, 2))
    velocity[:, 0] = torch.tensor([0., .2, .001, .2, -.2, .45, 0., 0.])
    height = torch.full((8,), .305)
    up = torch.zeros(8)
    yaw = torch.zeros(8)
    support = torch.full((8, 2), 20.)

    def measure():
        return gate.sample(command, height, velocity, up, yaw, -torch.ones(8), support)

    for tick in range(80):
        # Tracking holds underneath this oscillation in the measured velocity.
        velocity[3:5, 0] = command[3:5, 0] + .07*math.sin(2*math.pi*10.*tick*.02)
        active = measure()
    assert active[:, 0].tolist() == [False, False, False, True, True, False, False, True]
    assert active[:, 1].tolist() == [False]*7+[True]
    command[3, 0] = -.2
    velocity[5, 0] = 0.
    yaw[6] = .7
    for _ in range(gate.settle_steps):
        active = measure()
        assert not active[[3, 5, 6]].any()
    for _ in range(70):
        active = measure()
    assert not active[3].any()
    assert active[5, :2].tolist() == [True, True]
    assert active[6, :2].tolist() == [True, False]
    up[5] = .4
    assert not measure()[5, 1]
    gate.reset(torch.arange(8) == 5)
    up[5] = 0.
    assert not measure()[5].any()


def test_common_wheel_loss_preserves_differential_signal():
    pytest.importorskip("rsl_rl")
    from wheeled_tasks.wheelbipe_port.smoothness_ppo import ActionSmoothnessPPO

    class Identity:
        def act_inference(self, obs):
            return obs["policy"]

    class Projection:
        policy = Identity()
        wheel_forward_sign = torch.tensor([1., -1.])

    base = torch.zeros((1, 6))
    yaw = torch.tensor([[0., 0., 0., 0., 2., 2.]])
    forward = torch.tensor([[0., 0., 0., 0., 2., -2.]])
    assert ActionSmoothnessPPO._wheel_pair_loss(Projection(), base, yaw).item() == 0.
    assert ActionSmoothnessPPO._wheel_pair_loss(Projection(), base, forward).item() == 4.


def test_continuous_height_lanes_sample_slow_spatial_windows_only():
    root = Path(__file__).resolve().parents[1]
    study = json.loads((root/"contracts/wheelbipe_oscillation_recovery_v1.json").read_text())
    cfg = settings() | study["caps"]
    gate = GroundedRecoveryGate(cfg, torch.tensor([True, True]), torch.tensor([True, False]), .02)
    command = torch.zeros((2, 3))
    zero = torch.zeros(2)
    gravity = -torch.ones(2)
    support = torch.full((2, 2), 20.)
    admitted = []
    for tick in range(200):
        rate_limited_wave = .325+.095*math.sin(tick*.02*math.tau*.25)
        height = torch.full((2,), rate_limited_wave)
        masks = gate.sample(command, height, command[:, :2], zero, zero, gravity, support)
        admitted.append(masks)
    admitted = torch.stack(admitted)
    assert admitted[:, 0, 6].sum() > 15
    assert not admitted[:, 0, 1].any()
    # A large new height request interrupts spatial samples immediately.
    masks = gate.sample(command, height+.04, command[:, :2], zero, zero, gravity, support)
    assert not masks.any()


@pytest.mark.parametrize("eligibility", [[False, False, False], [True, True, False], [True, False, True]])
def test_actor_update_with_and_without_eligible_samples(eligibility):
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
    gate = SteadyMotionGate(settings(), torch.ones(count, dtype=torch.bool), .02)
    base = PPO(policy, num_learning_epochs=2, num_mini_batches=2)
    caps = ActionSmoothnessPPO(deepcopy(policy), settings=settings(), gate=gate,
        sample_gate=lambda: torch.tensor(eligibility).expand(count, -1), policy_dt=.02,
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
    spatial, temporal, cruise = eligibility
    assert caps.smoothness_metrics["CAPS/temporal_pairs"] == ((steps-1)*count-2 if temporal else 0)
    assert caps.smoothness_metrics["CAPS/spatial_cruise_samples"] == (steps*count-1 if cruise else 0)
    assert caps.smoothness_metrics["CAPS/spatial_standstill_samples"] == (steps*count-1 if spatial and not cruise else 0)
    if spatial:
        assert results[1]["caps_spatial"] > 0
        assert (results[1]["caps_temporal"] > 0) == temporal
        assert results[1]["caps_weighted"] > 0
        assert not torch.equal(base.policy.actor[-1].weight, caps.policy.actor[-1].weight)
    else:
        assert results[1]["caps_weighted"] == 0.
        assert caps.smoothness_metrics["CAPS/spatial_samples"] == 0
        for key, value in base.policy.state_dict().items():
            torch.testing.assert_close(value, caps.policy.state_dict()[key], atol=0., rtol=0.)
