"""Verify V29 measured-latency real2sim contract and V28 inheritance."""
from __future__ import annotations

import math

import pytest
import torch

from wheeled_tasks.wheelbipe_port.real2sim import (
    V29_COUPLED_SCHEMA,
    LegFeedbackTiming,
    PolicyActionDelay, WheelGroundDynamics,
    load,
)
from wheeled_tasks.wheelbipe_port.training_profile import (
    REAL2SIM_V28_PROFILE,
    REAL2SIM_V29_PROFILE,
    specification,
)

V29_CONTRACT = "contracts/wheelbipe_real2sim_v29.json"


def test_v29_profile_inherits_v28_and_uses_v29_real2sim():
    v28 = specification(REAL2SIM_V28_PROFILE)
    v29 = specification(REAL2SIM_V29_PROFILE)

    assert v29["schema"] == "wheelbipe-coupled-real2sim-v29"
    assert v29["base_profile"] == REAL2SIM_V28_PROFILE
    assert v29["real2sim"] == V29_CONTRACT
    assert v29["total_updates"] == v28["total_updates"]
    assert v29["control"] == v28["control"]
    assert v29["roll_damping"] == v28["roll_damping"]
    assert v29["roll_gain_regularization"] == v28["roll_gain_regularization"]


def test_v29_real2sim_measured_latency_and_dr_bounds():
    spec = load(V29_CONTRACT)
    assert spec["schema"] == V29_COUPLED_SCHEMA

    params = spec["leg_feedback"]["real_parameters"]
    assert math.isclose(params["feedback_age_ms"]["nominal"], 1.59)
    assert params["feedback_age_ms"]["range"] == [1., 3.5]

    assert params["actuation_delay_ms"]["nominal"] == [3.16, 4.66, 4.66, 4.91]
    assert params["actuation_delay_ms"]["range"] == [3., 7.]

    assert params["torque_time_constant_ms"]["nominal"] == [8.2, 10.51, 10.51, 10.51]
    assert params["torque_time_constant_ms"]["range"] == [7., 13.]

    assert math.isclose(params["policy_action_delay_ms"]["nominal"], 5.06)
    assert params["policy_action_delay_ms"]["range"] == [4.5, 6.5]

    assert math.isclose(spec["imu_ekf"]["observation_delay_ms"]["nominal"], 3.06)
    assert spec["imu_ekf"]["observation_delay_ms"]["range"] == [2., 4.5]


def test_v29_leg_feedback_timing_instantiates_cleanly():
    spec = load(V29_CONTRACT)
    nom = LegFeedbackTiming(spec, 4, "cpu", 0.005, 0.0)
    assert nom.torque_tc_ms.shape == (4, 4)
    assert nom.torque_tc_ms[0].tolist() == pytest.approx([8.2, 10.51, 10.51, 10.51], rel=1e-5)
    assert nom.act_ms[0].tolist() == pytest.approx([3.16, 4.66, 4.66, 4.91], rel=1e-5)

    dr = LegFeedbackTiming(spec, 16, "cpu", 0.005, 1.0)
    assert bool(((dr.torque_tc_ms >= 7.0) & (dr.torque_tc_ms <= 13.0)).all())
    assert bool(((dr.act_ms >= 3.0) & (dr.act_ms <= 7.0)).all())
    assert bool(((dr.age_ms >= 1.0) & (dr.age_ms <= 3.5)).all())


def test_v29_fractional_fifo_and_step_response_integral():
    spec = load(V29_CONTRACT)
    delay = PolicyActionDelay(spec, 2, "cpu", .005, 0.)
    q = torch.ones(2, 4)
    w = torch.ones(2, 2)
    delay.apply(q*0, w*0)
    assert not delay.apply(q, w)[0].any()
    leg, wheel = delay.apply(q, w)
    torch.testing.assert_close(leg, q*.988)
    torch.testing.assert_close(wheel, w*.988)
    assert delay.replaces_policy_frame_age
    legs = LegFeedbackTiming(spec, 2, "cpu", .005, 0.)
    torch.testing.assert_close(legs.feedback_ticks, q*(1.59/5))
    # Integrate torque to compare with the closed-form delayed unit step.
    total = torch.zeros_like(q)
    for i in range(1, 8):
        total += legs.actuate(q)*5
        t = (5*i - legs.act_ms).clamp_min(0)
        expected = t - legs.torque_tc_ms * (1 - torch.exp(-t/legs.torque_tc_ms))
        torch.testing.assert_close(total, expected, atol=5e-6, rtol=1.e-5)
    legs.reset(torch.tensor([0]))
    result = legs.actuate(q*0)
    assert not result[0].any() and result[1].min() > .5


def test_v29_wheel_does_not_stack_aggregate_delay_or_reload_feedback():
    spec = load(V29_CONTRACT)
    assert not spec["wheel_response"]["apply_aggregate_delay"]
    wheels = WheelGroundDynamics(spec, 2, "cpu", .005, 0.)
    v = torch.ones(2, 2)
    assert not wheels.feedback(v*0, commit=True).any()
    for commit in (False, False, True):
        torch.testing.assert_close(wheels.feedback(v, commit=commit), v*.58)
    expected = (4.1 - 1.45*(1-math.exp(-4.1/1.45)))/5 - .15
    torch.testing.assert_close(wheels.apply(v), v*expected)
    wheels.reset(torch.tensor([0]))
    assert not wheels.apply(v*0)[0].any()
    torch.testing.assert_close(wheels.feedback(v*0, commit=False)[:, 0], torch.tensor([0., .42]))
    dr = WheelGroundDynamics(spec, 512, "cpu", .005, 1.)
    for values, low, high in ((dr.age_ms, 1., 3.5), (dr.delay_ms, .5, 2.5), (dr.tau_ms, 1., 3.)):
        assert low <= values.min() < values.max() <= high


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph requires a GPU")
def test_cuda_graph_feedback_and_command_history_match_eager():
    from wheeled_tasks.wheelbipe_port.gpu_pipeline import StatefulCudaGraph

    spec = load(V29_CONTRACT)
    eager = LegFeedbackTiming(spec, 8, "cuda:0", .005, 0.)
    replay = LegFeedbackTiming(spec, 8, "cuda:0", .005, 0.)
    eager_action = PolicyActionDelay(spec, 8, "cuda:0", .005, 0.)
    replay_action = PolicyActionDelay(spec, 8, "cuda:0", .005, 0.)
    zero = torch.zeros(8, 4, device="cuda:0")
    wheel = zero[:, :2]
    replay.update_replay = StatefulCudaGraph(replay._update,
        (replay.pending, replay.filtered, replay.history_q, replay.history_v,
         replay.history_torque, replay.filtered_torque), zero, zero)
    replay.actuate_replay = StatefulCudaGraph(replay._actuate,
        (replay.history_torque, replay.filtered_torque, replay.motor.state), zero)
    replay_action.apply_replay = StatefulCudaGraph(replay_action._apply,
        (replay_action.pending, replay_action.history_leg, replay_action.history_wheel), zero, wheel)
    for tick in range(20):
        if tick == 7:
            ids = torch.tensor([1, 5], device="cuda:0")
            for component in (eager, replay, eager_action, replay_action):
                component.reset(ids)
        q = torch.full_like(zero, .01*tick)
        dq = torch.full_like(zero, .1*tick)
        torch.testing.assert_close(replay_action.apply(q, dq[:, :2]), eager_action.apply(q, dq[:, :2]))
        torch.testing.assert_close(replay.update(q, dq), eager.update(q, dq))
        torch.testing.assert_close(replay.actuate(dq), eager.actuate(dq))
        torch.testing.assert_close(replay.observe(dq), eager.observe(dq))
