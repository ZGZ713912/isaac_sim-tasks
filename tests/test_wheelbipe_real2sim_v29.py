"""Verify V29 measured-latency real2sim contract and V28 inheritance."""
from __future__ import annotations

import math

import pytest

from wheeled_tasks.wheelbipe_port.real2sim import (
    V29_COUPLED_SCHEMA,
    LegFeedbackTiming,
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
    assert math.isclose(params["feedback_age_ms"]["nominal"], 1.6)
    assert params["feedback_age_ms"]["range"] == [0.5, 5.0]

    assert math.isclose(params["actuation_delay_ms"]["nominal"], 4.35)
    assert params["actuation_delay_ms"]["range"] == [2.0, 12.0]

    assert params["torque_time_constant_ms"]["nominal"] == [8.2, 10.51, 10.51, 10.51]
    assert params["torque_time_constant_ms"]["range"] == [6.0, 14.0]

    assert math.isclose(params["policy_action_delay_ms"]["nominal"], 5.06)
    assert params["policy_action_delay_ms"]["range"] == [0.0, 20.0]

    assert math.isclose(spec["imu_ekf"]["observation_delay_ms"]["nominal"], 3.06)
    assert spec["imu_ekf"]["observation_delay_ms"]["range"] == [1.5, 8.0]


def test_v29_leg_feedback_timing_instantiates_cleanly():
    spec = load(V29_CONTRACT)
    nom = LegFeedbackTiming(spec, 4, "cpu", 0.005, 0.0)
    assert nom.torque_tc_ms.shape == (4, 4)
    assert nom.torque_tc_ms[0].tolist() == pytest.approx([8.2, 10.51, 10.51, 10.51], rel=1e-5)
    assert nom.act_ms[0].tolist() == pytest.approx([4.35, 4.35, 4.35, 4.35], rel=1e-5)

    dr = LegFeedbackTiming(spec, 16, "cpu", 0.005, 1.0)
    assert bool(((dr.torque_tc_ms >= 6.0) & (dr.torque_tc_ms <= 14.0)).all())
    assert bool(((dr.act_ms >= 2.0) & (dr.act_ms <= 12.0)).all())
    assert bool(((dr.age_ms >= 0.5) & (dr.age_ms <= 5.0)).all())
