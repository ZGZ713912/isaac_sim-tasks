"""CPU regressions for the V25 coupled leg/gas-spring real2sim asset and course."""
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil

import pytest
import torch

from wheeled_tasks.chassis.gas_spring_compensation import GasSpringCompensation
from wheeled_tasks.wheelbipe_port import real2sim
from wheeled_tasks.wheelbipe_port.scenario_evaluation import scenario_grid
from wheeled_tasks.wheelbipe_port.training_profile import (
    REAL2SIM_V25_PROFILE, ZERO_HOLD_PROFILE, configure_profile, specification,
)
from test_wheelbipe_foundation_profile import fake_cfg

ROOT = Path(__file__).resolve().parents[1]
V25_CONTRACT = "contracts/wheelbipe_real2sim_v25.json"
GAS = ROOT / "model/gas_spring_20261112/gas_spring_model.json"
BUNDLE = ROOT / "model/wheel_leg_v2.0.2/friction_v1/isaac"


def gas_component():
    runtime = json.loads((BUNDLE / "runtime.json").read_text())
    settings = deepcopy(runtime["v5_control"]["gas_spring_compensation"])
    settings["model_file"] = str(GAS)
    settings["model_sha256"] = real2sim.digest(GAS)
    return GasSpringCompensation(settings, root=ROOT, device="cpu")


def test_v25_real2sim_contract_loads_and_pins_all_hashes():
    spec = real2sim.load(V25_CONTRACT, ROOT)
    assert spec["schema"] == real2sim.V25_COUPLED_SCHEMA
    assert spec["physics_dt_s"] == pytest.approx(0.005)
    model = spec["coupled_leg_model"]
    assert model["schema"] == "wheel-leg-coupled-plant-v1"
    assert model["armature_kg_m2"] == [0.00967, 0.016724, 0.00967, 0.014293]
    assert model["static_friction_nm"] == [2.548, 2.5581, 2.379, 2.1355]
    assert model["dynamic_friction_nm"] == [2.4331, 2.4227, 2.1751, 1.9282]
    assert model["viscous_friction_nm_s_per_rad"] == [0.0015, 0.0031, 0.0023, 0.0014]
    assert model["spring_force_scale"] == [1.01509, 1.04674]
    assert model["spring_slider_friction_n"] == [15.9845, 16.6151]
    assert model["spring_slider_damping_n_s_per_m"] == [205.7, 196.19]
    assert spec["leg_friction"]["native_effort_limit_nm"] == 60.0
    assert spec["gas_spring_plant"]["damping_implementation"] == "virtual_work_motor_projection_v1"
    assert spec["wheel_speed_quantum_rad_s"] == pytest.approx(math.tau / (60.0 * 15.62))


@pytest.mark.parametrize(
    "tamper",
    [
        "contract_model_sha", "source_metadata_sha", "static_lt_dynamic", "leg_transmission",
        "missing_ground_cal_for_dict_tau", "invalid_policy_delay", "invalid_loaded_eff",
        "invalid_wheel_ground_delay", "invalid_wheel_ground_deadband",
    ],
)
def test_v25_real2sim_rejects_tampering_and_invalid_models(tmp_path, tamper):
    shutil.copytree(ROOT / "model/leg_coupled_20261210", tmp_path / "model/leg_coupled_20261210")
    shutil.copytree(ROOT / "model/gas_spring_20261112", tmp_path / "model/gas_spring_20261112")
    shutil.copytree(ROOT / "model/wheelbipe_port_v202", tmp_path / "model/wheelbipe_port_v202")
    shutil.copytree(ROOT / "model/wheel_leg_v2.0.2/friction_v1/isaac", tmp_path / "model/wheel_leg_v2.0.2/friction_v1/isaac")
    (tmp_path / "contracts").mkdir()

    contract = json.loads((ROOT / V25_CONTRACT).read_text())
    model_path = tmp_path / "model/leg_coupled_20261210/model.json"
    model = json.loads(model_path.read_text())

    if tamper == "contract_model_sha":
        contract["coupled_leg_plant"]["model_sha256"] = "0" * 64
    elif tamper == "source_metadata_sha":
        params_path = tmp_path / "model/leg_coupled_20261210/parameters.json"
        params_path.write_text(params_path.read_text() + " ")
    elif tamper == "static_lt_dynamic":
        model["static_friction_nm"][0] = 1.0
        model["dynamic_friction_nm"][0] = 2.0
        model_path.write_text(json.dumps(model))
        contract["coupled_leg_plant"]["model_sha256"] = real2sim.digest(model_path)
    elif tamper == "leg_transmission":
        contract["leg_transmission"] = {"model": "series_elastic_1to1"}
    elif tamper == "missing_ground_cal_for_dict_tau":
        contract.pop("ground_calibration", None)
    elif tamper == "invalid_policy_delay":
        contract["leg_feedback"]["real_parameters"]["policy_action_delay_ms"] = {"nominal": 30.0, "range": [5.0, 35.0]}
    elif tamper == "invalid_loaded_eff":
        contract["loaded_torque_efficiency"]["wheel_nominal"] = [0.4, 0.9]
    elif tamper == "invalid_wheel_ground_delay":
        contract["wheel_ground_dynamics"]["extra_actuation_delay_ms"] = {"nominal": 10.0, "range": [5.0, 25.0]}
    elif tamper == "invalid_wheel_ground_deadband":
        contract["wheel_ground_dynamics"]["torque_deadband_nm"] = {"nominal": -0.1, "range": [0.0, 0.3]}

    contract_path = tmp_path / V25_CONTRACT
    contract_path.write_text(json.dumps(contract))
    with pytest.raises(ValueError):
        real2sim.load(V25_CONTRACT, tmp_path)


def test_v25_nominal_and_randomized_samplers_preserve_bounds_and_order():
    spec = real2sim.load(V25_CONTRACT, ROOT)
    model = spec["coupled_leg_model"]

    arm_nom = real2sim.sample_armature(spec, 8, torch.zeros(8, 1), "cpu", 0.015795)
    stat_nom, dyn_nom, visc_nom = real2sim.sample_native_leg_friction(spec, 8, torch.zeros(8, 1), "cpu")
    sf_nom, sd_nom = real2sim.sample_spring_dissipation(spec, 8, torch.zeros(8, 1), "cpu")

    assert arm_nom[0].tolist() == pytest.approx(model["armature_kg_m2"])
    assert stat_nom[0].tolist() == pytest.approx(model["static_friction_nm"])
    assert dyn_nom[0].tolist() == pytest.approx(model["dynamic_friction_nm"])
    assert visc_nom[0].tolist() == pytest.approx(model["viscous_friction_nm_s_per_rad"])
    assert sf_nom[0].tolist() == pytest.approx(model["spring_slider_friction_n"])
    assert sd_nom[0].tolist() == pytest.approx(model["spring_slider_damping_n_s_per_m"])

    torch.manual_seed(107)
    amp = torch.ones(8192, 1)
    stat, dyn, visc = real2sim.sample_native_leg_friction(spec, 8192, amp, "cpu")
    assert torch.all(stat >= dyn)
    for i in range(4):
        lo, hi = spec["leg_friction"]["scale_range"]
        assert float(stat[:, i].min()) >= lo * model["static_friction_nm"][i] - 1e-5
        assert float(stat[:, i].max()) <= hi * model["static_friction_nm"][i] + 1e-5
    sf, sd = real2sim.sample_spring_dissipation(spec, 8192, amp, "cpu")
    for side in range(2):
        f_lo, f_hi = spec["gas_spring_plant"]["slider_friction_scale_range"]
        d_lo, d_hi = spec["gas_spring_plant"]["slider_damping_scale_range"]
        assert float(sf[:, side].min()) >= f_lo * model["spring_slider_friction_n"][side] - 1e-4
        assert float(sf[:, side].max()) <= f_hi * model["spring_slider_friction_n"][side] + 1e-4
        assert float(sd[:, side].min()) >= d_lo * model["spring_slider_damping_n_s_per_m"][side] - 1e-3
        assert float(sd[:, side].max()) <= d_hi * model["spring_slider_damping_n_s_per_m"][side] + 1e-3


def test_slider_jacobian_matches_evaluate_is_dissipative_and_invariant_to_common_turn():
    component = gas_component()
    q_valid = torch.tensor([[0.0, 0.70, 0.0, -0.70], [0.2, 0.45, -0.3, -0.55]])
    component.evaluate(q_valid)
    jac = component.slider_jacobian(q_valid)
    assert jac.shape == (2, 2, 2)
    torch.testing.assert_close(jac.flatten(-2), component.last["length_jacobian_m_rad"])

    # Clamps smoothly outside bounds instead of zeroing out
    q_outside = torch.tensor([[0.0, -0.35, 0.0, 0.35]])
    jac_out = component.slider_jacobian(q_outside)
    assert torch.all(jac_out.abs() > 0.01)

    # NaN propagation
    q_nan = q_valid.clone()
    q_nan[1, 2] = float("nan")
    jac_nan = component.slider_jacobian(q_nan)
    assert torch.isfinite(jac_nan[0]).all() and torch.isnan(jac_nan[1]).all()

    # Damping power dq . tau_damp <= 0
    dq = torch.tensor([[1.2, -0.8, -0.5, 1.4], [0.4, 2.1, -1.0, -0.2]])
    c_s = torch.tensor([205.7, 196.19])
    svel = (jac * dq.unflatten(-1, (2, 2))).sum(-1, keepdim=True)
    tau_damp = (-c_s.unsqueeze(-1) * jac * svel).flatten(-2)
    power = (dq * tau_damp).sum(-1)
    assert torch.all(power < 0.0)

    # Common rotation (dq_hip == dq_knee) gives near-zero spring velocity and damping torque
    dq_common = torch.tensor([[3.14, 3.14, -3.14, -3.14]])
    jac_one = component.slider_jacobian(q_valid[:1])
    svel_common = (jac_one * dq_common.unflatten(-1, (2, 2))).sum(-1)
    assert float(svel_common.abs().max()) < 1e-5


def test_leg_feedback_timing_optional_and_randomizable_torque_time_constant():
    spec = real2sim.load(V25_CONTRACT, ROOT)

    # Finalized V25 ground-calibrated contract uses randomizable dict [6.0] ms nominal in [2.0, 7.0] ms
    nominal_v25 = real2sim.LegFeedbackTiming(spec, 4, "cpu", 0.005, 0.0)
    assert nominal_v25.torque_decay is not None
    expected_6ms = math.exp(-0.005 / 0.006)
    torch.testing.assert_close(nominal_v25.torque_decay[0], torch.full((4,), expected_6ms))
    assert nominal_v25.summary()["torque_time_constant_ms"] == [6.0, 6.0, 6.0]

    rand_v25 = real2sim.LegFeedbackTiming(spec, 256, "cpu", 0.005, 1.0)
    assert float(rand_v25.torque_tc_ms.min()) >= 2.0 - 1e-5
    assert float(rand_v25.torque_tc_ms.max()) <= 7.0 + 1e-5

    # Legacy unloaded 4-float list form (tiny time constant -> zero decay)
    legacy_spec = deepcopy(spec)
    legacy_spec["leg_feedback"]["real_parameters"]["torque_time_constant_ms"] = spec["coupled_leg_model"]["torque_time_constant_ms"]
    legacy_timing = real2sim.LegFeedbackTiming(legacy_spec, 2, "cpu", 0.005, 0.0)
    assert legacy_timing.torque_decay is None
    assert legacy_timing.summary()["torque_time_constant_ms"] == spec["coupled_leg_model"]["torque_time_constant_ms"]

    lag_spec = deepcopy(spec)
    lag_spec["leg_feedback"]["real_parameters"]["actuation_delay_ms"] = {"nominal": 0.0, "range": [0.0, 0.0]}
    lag_spec["leg_feedback"]["real_parameters"]["torque_time_constant_ms"] = [5.0, 0.0, 5.0, 0.0]
    timing = real2sim.LegFeedbackTiming(lag_spec, 2, "cpu", 0.005, 0.0)
    step_torque = torch.ones(2, 4)
    out = timing.actuate(step_torque)
    expected_alpha = 1.0 - math.exp(-0.005 / 0.005)
    torch.testing.assert_close(out[0], torch.tensor([expected_alpha, 1.0, expected_alpha, 1.0]))
    timing.reset(torch.tensor([0]))
    out2 = timing.actuate(torch.zeros(2, 4))
    assert float(out2[0, 0]) == 0.0
    assert float(out2[1, 0]) > 0.0


def test_leg_feedback_timing_multitick_actuation_delay_and_reset():
    spec = deepcopy(real2sim.load(V25_CONTRACT, ROOT))
    spec["leg_feedback"]["real_parameters"]["torque_time_constant_ms"] = [0.0, 0.0, 0.0, 0.0]
    spec["leg_feedback"]["real_parameters"]["actuation_delay_ms"] = {"nominal": 7.5, "range": [7.5, 7.5]}
    timing = real2sim.LegFeedbackTiming(spec, 2, "cpu", 0.005, 0.0)
    assert float(timing.actuation_ticks[0]) == pytest.approx(1.5)

    # Tick 0: input=1 -> history=[1, 0, 0, ...], tick 1.5 blends history[1]=0 and history[2]=0 -> 0
    assert torch.allclose(timing.actuate(torch.ones(2, 4)), torch.zeros(2, 4))
    # Tick 1: input=2 -> history=[2, 1, 0, ...], tick 1.5 blends 1 and 0 -> 0.5
    assert torch.allclose(timing.actuate(torch.full((2, 4), 2.0)), torch.full((2, 4), 0.5))
    # Tick 2: input=3 -> history=[3, 2, 1, ...], tick 1.5 blends 2 and 1 -> 1.5
    assert torch.allclose(timing.actuate(torch.full((2, 4), 3.0)), torch.full((2, 4), 1.5))

    timing.reset(torch.tensor([0]))
    out = timing.actuate(torch.zeros(2, 4))
    assert float(out[0, 0]) == 0.0
    assert float(out[1, 0]) == pytest.approx(2.5)


def test_policy_action_delay_ticks_reset_and_frame_age_flag():
    spec = real2sim.load(V25_CONTRACT, ROOT)
    pad = real2sim.PolicyActionDelay(spec, 2, "cpu", 0.005, 0.0)
    assert pad.replaces_policy_frame_age is True
    assert pad.delay_ticks.tolist() == [2, 2]

    # First call lazy-seeds history with tick-0 action
    l0 = torch.full((2, 4), 1.0)
    w0 = torch.full((2, 2), -1.0)
    out_l0, out_w0 = pad.apply(l0, w0)
    torch.testing.assert_close(out_l0, l0)
    torch.testing.assert_close(out_w0, w0)

    # Step 1 & 2 with new actions; at delay_ticks=2, tick 2 still outputs l0 until tick 3?
    # Push sequence: seed=[1,1,...], call0->[1,1,...] out=1; call1(2)->[2,1,1,...] out=1; call2(3)->[3,2,1,...] out=1; call3(4)->[4,3,2,...] out=2!
    pad.apply(torch.full((2, 4), 2.0), torch.full((2, 2), -2.0))
    out_l2, _ = pad.apply(torch.full((2, 4), 3.0), torch.full((2, 2), -3.0))
    torch.testing.assert_close(out_l2, torch.full((2, 4), 1.0))
    out_l3, out_w3 = pad.apply(torch.full((2, 4), 4.0), torch.full((2, 2), -4.0))
    torch.testing.assert_close(out_l3, torch.full((2, 4), 2.0))
    torch.testing.assert_close(out_w3, torch.full((2, 2), -2.0))

    # Reset env 0 only: lazy-reseeds env 0 cleanly to new action while env 1 keeps history
    pad.reset(torch.tensor([0]))
    l_new = torch.tensor([[9.0]*4, [5.0]*4])
    w_new = torch.tensor([[8.0]*2, [-5.0]*2])
    out_r, _ = pad.apply(l_new, w_new)
    assert float(out_r[0, 0]) == pytest.approx(9.0)
    assert float(out_r[1, 0]) == pytest.approx(3.0)


def test_loaded_torque_efficiency_nominal_order():
    spec = real2sim.load(V25_CONTRACT, ROOT)
    eff = real2sim.loaded_torque_efficiency_nominal(spec, "cpu")
    assert eff.shape == (1, 6)
    assert eff[0].tolist() == pytest.approx([0.804, 0.937, 0.806, 0.867, 0.864, 0.812])
    assert real2sim.loaded_torque_efficiency_nominal(None, "cpu")[0].tolist() == [1.0] * 6


def test_wheel_ground_dynamics_delay_deadband_and_reset():
    spec = real2sim.load(V25_CONTRACT, ROOT)
    wgd = real2sim.WheelGroundDynamics(spec, 2, "cpu", 0.005, 0.0)
    torch.testing.assert_close(wgd.delay_ticks, torch.full((2, 2), 1.5))
    torch.testing.assert_close(wgd.deadband_nm, torch.full((2, 2), 0.2))

    # Step 0: torque=1.2 -> history=[1.2, 0, 0, ...], tick 1.5 blends history[1]=0 and history[2]=0 -> 0
    assert torch.allclose(wgd.apply(torch.full((2, 2), 1.2)), torch.zeros(2, 2))
    # Step 1: torque=-0.1 -> delayed 1.5 blends 1.2 and 0 -> 0.6, minus 0.2 deadband -> 0.4
    out1 = wgd.apply(torch.full((2, 2), -0.1))
    torch.testing.assert_close(out1, torch.full((2, 2), 0.4))
    # Step 2: delayed 1.5 blends -0.1 and 1.2 -> 0.55, minus 0.2 deadband -> 0.35
    out2 = wgd.apply(torch.zeros(2, 2))
    torch.testing.assert_close(out2, torch.full((2, 2), 0.35))

    # Small torques inside [-deadband, +deadband] clamp cleanly to zero
    wgd.reset(torch.tensor([0]))
    assert torch.allclose(wgd.apply(torch.full((2, 2), 0.15)), torch.tensor([[0.0, 0.0], [0.0, 0.0]]))
    out_small = wgd.apply(torch.zeros(2, 2))
    assert out_small[0].tolist() == [0.0, 0.0]

    rand_wgd = real2sim.WheelGroundDynamics(spec, 256, "cpu", 0.005, 1.0)
    assert float(rand_wgd.delay_ms.min()) >= 2.5 - 1e-5
    assert float(rand_wgd.delay_ms.max()) <= 10.0 + 1e-5
    assert float(rand_wgd.deadband_nm.min()) >= 0.1 - 1e-5
    assert float(rand_wgd.deadband_nm.max()) <= 0.3 + 1e-5


def test_v25_profile_inherits_v24_and_leaves_v24_untouched():
    v24 = specification(ZERO_HOLD_PROFILE)
    v25 = specification(REAL2SIM_V25_PROFILE)
    assert v24["real2sim"] == "contracts/wheelbipe_real2sim_v20.json"
    assert v25["real2sim"] == V25_CONTRACT
    assert v24["control"]["leg_kp_nm_per_rad"] == {"hip": 90.0, "knee": 28.0}
    assert v24["control"]["leg_kd_nm_s_per_rad"] == {"hip": 3.0, "knee": 0.95}
    assert v25["control"]["leg_kp_nm_per_rad"] == {"hip": 65.0, "knee": 60.0}
    assert v25["control"]["leg_kd_nm_s_per_rad"] == {"hip": 2.2, "knee": 1.8}
    for key in ("tasks", "task_fractions", "step_down", "advantage_normalization"):
        assert v25[key] == v24[key], key
    assert v25["phases"][1]["height_range_m"] == [0.23, 0.42]
    assert v25["level"]["roll_deadband_deg"] == 1.5
    assert v25["position_hold"]["hold_sigma_m"] == 0.05
    assert v25["motion"]["zero_speed_tracking"]["tracking_sigma_m_s"] == 0.06
    assert v25["jump"]["air_alignment_scale"] == 0.5
    assert v25["body_ringing"]["bands_hz"] == [[1.0, 5.5], [5.5, 14.0]]
    assert v25["body_ringing"]["reward_weights"]["chassis_pitch_ringing"] == -0.85
    for key in v24["control"]:
        if key not in ("leg_kp_nm_per_rad", "leg_kd_nm_s_per_rad"):
            assert v25["control"][key] == v24["control"][key], key

    v25_scaled = specification(REAL2SIM_V25_PROFILE, 1200)
    v24_scaled = specification(ZERO_HOLD_PROFILE, 1200)
    assert v25_scaled["total_updates"] == 1200
    assert v25_scaled["step_down"]["unlock"]["full_update"] == v24_scaled["step_down"]["unlock"]["full_update"]

    cfg_v24 = fake_cfg()
    cfg_v25 = fake_cfg()
    configure_profile(cfg_v24, ZERO_HOLD_PROFILE)
    configure_profile(cfg_v25, REAL2SIM_V25_PROFILE)
    assert cfg_v24.port_real2sim["schema"] == real2sim.V20_RIGID_SCHEMA
    assert cfg_v25.port_real2sim["schema"] == real2sim.V25_COUPLED_SCHEMA
    assert cfg_v25.port_real2sim["ground_friction_range"] == [0.2, 0.55]
    assert cfg_v25.rewards["chassis_pitch_ringing"] == -0.85
    assert cfg_v25.rewards["level_roll"] == -1.0

    grid = scenario_grid("step_down", tasks=v25["tasks"], step_down_cfg=v25["step_down"])
    assert len(grid) == 7 * 3 * 9


def test_chassis_calibration_sets_23kg_and_rearward_com():
    spec = real2sim.load(V25_CONTRACT, ROOT)
    masses = torch.tensor([[16.904, 2.2738, 2.26394]]).repeat(2, 1)
    inertias = torch.ones(2, 3, 9)
    coms = torch.zeros(2, 3, 7)
    coms[:, 0, 0] = 0.0034106
    body_names = ["base_link", "gimbal", "legs"]
    receipt = real2sim.apply_chassis_calibration(spec, masses, inertias, coms, body_names)
    assert receipt is not None
    assert float(masses[0].sum()) == pytest.approx(23.0, abs=1e-4)
    assert float(masses[0, 1]) == pytest.approx(2.2738)
    assert float(inertias[0, 0, 0]) == pytest.approx(receipt["base_mass_scale"])
    assert float(coms[0, 0, 0]) == pytest.approx(0.0034106 - 0.020)
    assert real2sim.apply_chassis_calibration(None, masses, inertias, coms, body_names) is None
