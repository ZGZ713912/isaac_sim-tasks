"""Identified plants and 200 Hz DM feedback for the Wheelbipe port."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
CONTRACT = "contracts/wheelbipe_real2sim_v3_20261110.json"
V11_RIGID_SCHEMA = "wheelbipe-real2sim-v11-v1"
V11_SCHEMA = "wheelbipe-real2sim-v11-v2"
V20_RIGID_SCHEMA = "wheelbipe-real2sim-v20-v1"
V25_COUPLED_SCHEMA = "wheelbipe-real2sim-v25-v1"
V28_COUPLED_SCHEMA = "wheelbipe-real2sim-v28-v1"
V29_COUPLED_SCHEMA = "wheelbipe-real2sim-v29-v1"
COUPLED_SCHEMAS = (V25_COUPLED_SCHEMA, V28_COUPLED_SCHEMA, V29_COUPLED_SCHEMA)
JOINT_FIT_SCHEMAS = (V28_COUPLED_SCHEMA, V29_COUPLED_SCHEMA)
MAX_FEEDBACK_TICKS = 2.
MAX_ACTUATION_TICKS = 4.
MAX_POLICY_ACTION_TICKS = 5
MAX_WHEEL_GROUND_DELAY_TICKS = 4


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path=CONTRACT, root=ROOT):
    root = Path(root)
    spec = json.loads((root/path).read_text())
    spec["contract_path"] = str(path)
    spec["contract_file_sha256"] = digest(root/path)
    if spec.get("schema") in (V11_RIGID_SCHEMA, V11_SCHEMA, V20_RIGID_SCHEMA):
        return _load_v11(spec, root)
    if spec.get("schema") in COUPLED_SCHEMAS:
        return _load_v25(spec, root)
    if spec.get("schema") != "wheelbipe-real2sim-v3":
        raise ValueError("Unsupported real2sim contract")
    for name in ("leg_friction", "gas_spring_plant"):
        row = spec[name]
        if digest(root/row["model_path"]) != row["model_sha256"]:
            raise ValueError(f"real2sim {name} model differs from its contract hash")
    for name, row in spec["leg_feedback"]["real_parameters"].items():
        if isinstance(row, dict):
            low, high = row["range"]
            if not (math.isfinite(low) and low <= row["nominal"] <= high and low >= 0.):
                raise ValueError("Invalid real2sim range: "+name)
    friction = spec["leg_friction"]
    for key in friction_keys(spec):
        low, high = friction["range_nm"][key]
        if not 0. < low <= friction["nominal_nm"][key] <= high <= friction["native_effort_limit_nm"]-40.:
            raise ValueError("Leg friction range exceeds the native effort limit")
    return spec


def _load_wheel_and_encoders(spec, root):
    from wheeled_tasks.chassis.identified_wheel_response_v210 import load_wheel_response, validate_wheel_model
    from .model import BUNDLE

    wheel_cfg, wheel = load_wheel_response(spec["wheel_response"], root)
    segmented = spec["schema"] == V29_COUPLED_SCHEMA
    use_aggregate = not segmented
    if not wheel_cfg["enabled"] or wheel_cfg["apply_aggregate_delay"] != use_aggregate:
        raise ValueError("Select exactly one wheel timing model: aggregate or V29 segmented")
    validate_wheel_model(wheel)
    model_spec = root/BUNDLE.relative_to(ROOT)/"model_spec.json"
    if (wheel["asset_rebinding"]["model_spec_sha256"] != digest(model_spec)
            or wheel["identification_revision"]["model_version"] != "2.1.0"
            or wheel["identification_revision"]["source_csv_sha256"] != spec["wheel_source"]["raw_sweep_sha256"]
            or not all("moving_friction_positive_nm" in row for row in wheel["axes"].values())
            or wheel["controller_velocity_p_nm_per_rad_s"] != .5 or wheel["software_torque_cap_nm"] != 4.5):
        raise ValueError("Wheel fit differs from the CAD binding or the RMCS wheel control contract")
    encoder = spec["dm_feedback"]
    if (any(type(encoder[key]) is not int for key in ("position_bits", "velocity_bits"))
            or encoder["position_bits"] != 16 or encoder["velocity_bits"] != 12
            or not math.isclose(encoder["position_range_rad"], math.pi, rel_tol=0., abs_tol=1.e-12)
            or encoder["velocity_range_rad_s"] != 45):
        raise ValueError("DM feedback encoding differs from the RMCS DM8009 decoder")
    wheel_rpm_step = spec["wheel_feedback"]["motor_velocity_quantum_rpm"]
    if wheel_rpm_step != 1:
        raise ValueError("C620 velocity feedback requires the one-RPM rotor grid")
    return wheel_cfg, encoder, wheel_rpm_step*math.tau/(60.*wheel["gear_ratio"])


def _load_v11(spec, root):
    link = spec["leg_plant"]
    if digest(root/link["contract_path"]) != link["contract_sha256"]:
        raise ValueError("V11 leg plant contract SHA differs")
    leg = load(link["contract_path"], root)
    if leg["schema"] != "wheelbipe-real2sim-v3" or leg.get("version") != "3.2.0":
        raise ValueError("V11 requires the identified v3.2 leg plant")
    wheel_cfg, encoder, wheel_quantum = _load_wheel_and_encoders(spec, root)
    result = dict(leg, schema=spec["schema"], contract_path=spec["contract_path"],
                contract_file_sha256=spec["contract_file_sha256"], leg_plant=link,
                wheel_response=wheel_cfg, dm_feedback=encoder,
                wheel_speed_quantum_rad_s=wheel_quantum)
    if spec["schema"] == V11_SCHEMA:
        transmission = spec.get("leg_transmission", {})
        if (transmission.get("model") != "series_elastic_1to1"
                or transmission.get("native_physics_hz") != 400
                or transmission.get("rotor_fraction") != 1.
                or not all(isinstance(transmission.get(key), (int, float)) and math.isfinite(transmission[key])
                           for key in ("stiffness_nm_rad", "damping_nm_s_rad", "backlash_total_deg"))
                or transmission["stiffness_nm_rad"] <= 0.
                or min(transmission["damping_nm_s_rad"], transmission["backlash_total_deg"]) < 0.):
            raise ValueError("V11 requires a valid series-elastic leg transmission at 400 Hz")
        result["leg_transmission"] = transmission
    elif spec["schema"] == V20_RIGID_SCHEMA and "leg_transmission" in spec:
        raise ValueError("V20 requires a rigid leg drive with native armature")
    return result


def _validate_unit_scale_range(bounds, name, nominal_scale=1.):
    if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bounds)
            or not isinstance(nominal_scale, (int, float)) or not math.isfinite(nominal_scale)
            or not 0. < bounds[0] <= nominal_scale <= bounds[1]):
        raise ValueError(f"Invalid scale range for {name}: {bounds}")


def _validate_imu_ekf(cfg):
    if not isinstance(cfg, dict):
        raise ValueError("Invalid imu_ekf configuration")
    enabled = cfg.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("imu_ekf.enabled must be boolean")
    if cfg.get("model") != "bmi088_ekf_200hz_v1":
        raise ValueError("imu_ekf.model must be bmi088_ekf_200hz_v1")
    if (type(cfg.get("adc_bits")) is not int or cfg["adc_bits"] != 16
            or type(cfg.get("gyro_filter_stages")) is not int or not 1 <= cfg["gyro_filter_stages"] <= 4):
        raise ValueError("Invalid imu_ekf ADC bits or gyro_filter_stages")
    for key, lo_b, hi_b in (
        ("accel_sample_rate_hz", 200., 4000.),
        ("gyro_full_scale_rad_s", 5., 100.),
        ("accel_full_scale_g", 2., 32.),
        ("ekf_gate_noise", 1e-4, 1.),
        ("chi_square_threshold", 0.5, 25.),
        ("gyro_scale_error_fraction", 0., 0.1),
    ):
        val = cfg.get(key)
        if not isinstance(val, (int, float)) or not math.isfinite(val) or not lo_b <= float(val) <= hi_b:
            raise ValueError(f"Invalid imu_ekf.{key}")
    for key, lo_b, hi_b in (
        ("gyro_filter_tau_ms", 0., 20.),
        ("observation_delay_ms", 0., 15.),
        ("angular_acceleration_filter_tau_ms", 1., 100.),
        ("ekf_process_noise", 1e-6, 1e-1),
        ("ekf_measurement_noise", 1e-2, 100.),
        ("gyro_white_noise_rad_s", 0., 0.1),
        ("accel_white_noise_g", 0., 0.5),
    ):
        row = cfg.get(key)
        if not isinstance(row, dict) or "nominal" not in row or "range" not in row:
            raise ValueError(f"Invalid imu_ekf.{key} dict")
        low, high = row["range"]
        nom = row["nominal"]
        if (not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (low, nom, high))
                or not lo_b <= low <= nom <= high <= hi_b):
            raise ValueError(f"Invalid imu_ekf.{key} bounds")
    _validate_float_array(cfg.get("sensor_position_body_m"), 3, "imu_ekf.sensor_position_body_m", allow_signed_bound=0.5)
    _validate_float_array(cfg.get("lever_arm_offset_error_m"), 3, "imu_ekf.lever_arm_offset_error_m")
    _validate_float_array(cfg.get("accel_bias_g"), 3, "imu_ekf.accel_bias_g")
    if any(v > 0.15 for v in cfg["accel_bias_g"]):
        raise ValueError("imu_ekf.accel_bias_g exceeds 0.15 g")
    bw = cfg.get("gyro_bias_walk_rad_s_s")
    if (not isinstance(bw, (list, tuple)) or len(bw) != 2
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bw)
            or not 0. <= bw[0] <= bw[1] <= 0.2):
        raise ValueError("Invalid imu_ekf.gyro_bias_walk_rad_s_s bounds")
    return cfg


def _validate_float_array(values, length, name, *, allow_signed_bound=None, positive=False):
    if (not isinstance(values, (list, tuple)) or len(values) != length
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)):
        raise ValueError(f"Invalid numeric array for {name}")
    if allow_signed_bound is not None:
        if any(abs(v) > allow_signed_bound for v in values):
            raise ValueError(f"Value exceeds +/-{allow_signed_bound} for {name}")
    elif positive:
        if any(v <= 0. for v in values):
            raise ValueError(f"Values must be positive for {name}")
    elif any(v < 0. for v in values):
        raise ValueError(f"Values must be nonnegative for {name}")


def _load_v25(spec, root):
    from .model import BUNDLE

    if "leg_transmission" in spec:
        raise ValueError("V25 requires a rigid leg drive with native armature")
    if not math.isclose(spec.get("physics_dt_s", 0.), .005, abs_tol=1.e-9, rel_tol=0.):
        raise ValueError("V25 requires a 200 Hz (0.005 s) native plant and feedback PD clock")
    plant_cfg = spec["coupled_leg_plant"]
    model_path = (root/plant_cfg["model_path"]).resolve()
    if not model_path.is_file() or digest(model_path) != plant_cfg["model_sha256"]:
        raise ValueError("real2sim coupled_leg_plant model differs from its contract hash")
    model = json.loads(model_path.read_text())
    model_spec = root/BUNDLE.relative_to(ROOT)/"model_spec.json"
    if (model.get("schema") != "wheel-leg-coupled-plant-v1"
            or model.get("joint_names") != ["L_joint1", "LL_joint1", "R_joint1", "RR_joint1"]
            or model.get("motor_names") != ["left_hip", "left_knee", "right_hip", "right_knee"]
            or model.get("spring_joint_names") != ["L_spring_slide", "R_spring_slide"]
            or model.get("model_spec_sha256") != digest(model_spec)
            or model.get("controller_compensation") is not False
            or model.get("leg_friction_implementation") != "physx_native_static_dynamic_viscous"
            or model.get("spring_slider_friction_implementation") != "physx_native_coulomb"
            or model.get("spring_slider_damping_implementation") != "virtual_work_motor_projection_v1"):
        raise ValueError("Unsupported or unaligned coupled leg plant model")
    files_sha = model.get("files_sha256", {})
    if not files_sha:
        raise ValueError("Coupled leg plant must pin its source metadata files")
    for rel, expected in files_sha.items():
        target = (model_path.parent/rel).resolve()
        if not target.is_relative_to(model_path.parent.resolve()) or not target.is_file() or digest(target) != expected:
            raise ValueError("Coupled leg plant source changed: "+rel)
    for key in ("armature_kg_m2", "static_friction_nm", "dynamic_friction_nm",
                "viscous_friction_nm_s_per_rad", "torque_time_constant_ms"):
        _validate_float_array(model.get(key), 4, key)
    if any(s < d for s, d in zip(model["static_friction_nm"], model["dynamic_friction_nm"])):
        raise ValueError("Coupled leg plant static friction must be at least dynamic friction")
    if any(tc > 30. for tc in model["torque_time_constant_ms"]):
        raise ValueError("Coupled leg plant torque time constant exceeds 30 ms")
    _validate_float_array(model.get("spring_force_scale"), 2, "spring_force_scale", positive=True)
    _validate_float_array(model.get("spring_force_offset_n"), 2, "spring_force_offset_n", allow_signed_bound=200.)
    _validate_float_array(model.get("spring_slider_friction_n"), 2, "spring_slider_friction_n")
    _validate_float_array(model.get("spring_slider_damping_n_s_per_m"), 2, "spring_slider_damping_n_s_per_m")
    limit_nm = model.get("native_effort_limit_nm")
    if not isinstance(limit_nm, (int, float)) or not math.isfinite(limit_nm) or limit_nm < 40.:
        raise ValueError("Coupled leg plant native effort limit must be at least 40 Nm")

    if spec["schema"] in JOINT_FIT_SCHEMAS:
        if spec.get("symmetrize_coupled_plant") is not False:
            raise ValueError("Joint-fit real2sim contract requires symmetrize_coupled_plant=false")
        if model.get("spring_base_sha256") != spec["gas_spring_plant"]["model_sha256"]:
            raise ValueError("Joint-fit plant requires its original gas spring curve")
        knots = model.get("spring_correction_knots_m")
        _validate_float_array(knots, 7, "spring_correction_knots_m")
        if any(a >= b for a, b in zip(knots, knots[1:])):
            raise ValueError("Spring correction knots must strictly increase")
        rows = model.get("spring_correction_n")
        if not isinstance(rows, list) or len(rows) != 2:
            raise ValueError("Expected left and right spring corrections")
        for row in rows:
            _validate_float_array(row, len(knots), "spring_correction_n", allow_signed_bound=200.)

    gas = spec["gas_spring_plant"]
    if digest(root/gas["model_path"]) != gas["model_sha256"]:
        raise ValueError("real2sim gas_spring_plant model differs from its contract hash")
    if (gas.get("force_scale") != model["spring_force_scale"]
            or gas.get("force_offset_n") != model["spring_force_offset_n"]
            or gas.get("damping_implementation") != model["spring_slider_damping_implementation"]):
        raise ValueError("V25 gas_spring_plant settings disagree with coupled leg plant")
    _validate_unit_scale_range(
        gas.get("slider_friction_scale_range"), "slider_friction_scale_range",
        gas.get("slider_friction_nominal_scale", 1.))
    _validate_unit_scale_range(
        gas.get("slider_damping_scale_range"), "slider_damping_scale_range",
        gas.get("slider_damping_nominal_scale", 1.))
    for key, bound in (("force_scale_delta_range", 0.5), ("force_offset_range_n", 100.)):
        if key in gas:
            r = gas[key]
            if (not isinstance(r, (list, tuple)) or len(r) != 2
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                               and math.isfinite(v) for v in r)
                    or not -bound <= r[0] <= 0. <= r[1] <= bound):
                raise ValueError(f"Invalid gas_spring_plant.{key}")

    arm = spec["leg_armature"]
    if (arm.get("nominal_kg_m2") != model["armature_kg_m2"]
            or any(not isinstance(arm.get(k), (int, float)) or not math.isfinite(arm[k]) or not 0. <= arm[k] < 1.
                   for k in ("hip_fraction", "knee_fraction"))):
        raise ValueError("V25 leg_armature disagrees with coupled leg plant")

    fric = spec["leg_friction"]
    if (fric.get("mode") != "native_physx_scaled"
            or fric.get("native_effort_limit_nm") != limit_nm):
        raise ValueError("V25 leg_friction requires native_physx_scaled matching model effort limit")
    _validate_unit_scale_range(
        fric.get("scale_range"), "leg_friction.scale_range", fric.get("nominal_scale", 1.))

    params = spec["leg_feedback"]["real_parameters"]
    if "velocity_relative_delay_ms" in params:
        row = params["velocity_relative_delay_ms"]
        lo, hi = row["range"]
        if not 0. <= lo <= row["nominal"] <= hi <= spec["physics_dt_s"] * 1000:
            raise ValueError("Velocity-only delay must fit one physics step")
    for name in ("velocity_filter_tau_ms", "feedback_age_ms", "actuation_delay_ms"):
        row = params[name]
        low, high = row["range"]
        nominal = row["nominal"]
        if spec["schema"] == V29_COUPLED_SCHEMA and name == "actuation_delay_ms":
            _validate_float_array(nominal, 4, name, positive=True)
        else:
            nominal = [nominal]
        if not (math.isfinite(low) and math.isfinite(high) and all(0. <= low <= n <= high for n in nominal)):
            raise ValueError("Invalid real2sim range: "+name)
    tc_cfg = params.get("torque_time_constant_ms")
    ground_cal = spec.get("ground_calibration")
    if isinstance(tc_cfg, dict):
        if not isinstance(ground_cal, dict) or not ground_cal.get("basis"):
            raise ValueError("V25 dict torque_time_constant_ms requires ground_calibration provenance")
        low, high = tc_cfg.get("range", (None, None))
        nom = tc_cfg.get("nominal")
        if isinstance(nom, (int, float)):
            nom = [float(nom)] * 4
        _validate_float_array(nom, 4, "torque_time_constant_ms.nominal")
        if (not isinstance(low, (int, float)) or not isinstance(high, (int, float))
                or not math.isfinite(low) or not math.isfinite(high)
                or low < 0. or high > 30. or any(not low <= v <= high for v in nom)):
            raise ValueError("Invalid V25 torque_time_constant_ms nominal/range bounds")
    elif tc_cfg != model["torque_time_constant_ms"]:
        raise ValueError("V25 torque_time_constant_ms disagrees with coupled leg plant")

    if (pad := params.get("policy_action_delay_ms")) is not None:
        if not isinstance(pad, dict) or "nominal" not in pad or "range" not in pad:
            raise ValueError("Invalid policy_action_delay_ms configuration")
        low, high = pad["range"]
        nom = pad["nominal"]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (low, nom, high)) or not 0. <= low <= nom <= high <= 25.:
            raise ValueError("Invalid policy_action_delay_ms range")
    if (replaces := params.get("policy_action_delay_replaces_frame_age")) is not None and not isinstance(replaces, bool):
        raise ValueError("policy_action_delay_replaces_frame_age must be boolean")
    if (per_side := params.get("per_side_delay")) is not None and not isinstance(per_side, bool):
        raise ValueError("per_side_delay must be boolean")

    loaded_eff = spec.get("loaded_torque_efficiency")
    if loaded_eff is not None:
        if not isinstance(loaded_eff, dict):
            raise ValueError("Invalid loaded_torque_efficiency configuration")
        _validate_float_array(loaded_eff.get("leg_nominal"), 4, "loaded_torque_efficiency.leg_nominal", positive=True)
        _validate_float_array(loaded_eff.get("wheel_nominal"), 2, "loaded_torque_efficiency.wheel_nominal", positive=True)
        if any(not 0.5 <= v <= 1.1 for v in [*loaded_eff["leg_nominal"], *loaded_eff["wheel_nominal"]]):
            raise ValueError("loaded_torque_efficiency nominal values must stay within [0.5, 1.1]")

    wheel_ground = spec.get("wheel_ground_dynamics")
    if spec["schema"] == V29_COUPLED_SCHEMA:
        if (not wheel_ground or not isinstance(tc_cfg, dict) or tc_cfg["range"][0] <= 0
                or not params.get("policy_action_delay_replaces_frame_age") or not pad
                or params["actuation_delay_ms"]["range"][1] > MAX_ACTUATION_TICKS*5
                or params["feedback_age_ms"]["range"][1] > 5
                or spec["leg_feedback"]["sim_mapping"]["zoh_equivalent_ms"] != 0):
            raise ValueError("Incomplete or overlapping V29 timing")
        for key in ("torque_time_constant_ms", "feedback_age_ms"):
            row = wheel_ground.get(key, {})
            lo, hi = row.get("range", (0, 0))
            if not 0. < lo <= row.get("nominal", 0) <= hi <= 5.:
                raise ValueError(f"Invalid V29 wheel {key}")
    if wheel_ground is not None:
        if not isinstance(wheel_ground, dict):
            raise ValueError("Invalid wheel_ground_dynamics configuration")
        for key, max_hi in (("extra_actuation_delay_ms", 20.), ("torque_deadband_nm", 1.)):
            row = wheel_ground.get(key)
            if not isinstance(row, dict) or "nominal" not in row or "range" not in row:
                raise ValueError(f"Invalid wheel_ground_dynamics.{key} configuration")
            low, high = row["range"]
            nom = row["nominal"]
            if (not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (low, nom, high))
                    or not 0. <= low <= nom <= high <= max_hi):
                raise ValueError(f"Invalid wheel_ground_dynamics.{key} range")
        if (shared := wheel_ground.get("shared_bus_delay")) is not None and not isinstance(shared, bool):
            raise ValueError("wheel_ground_dynamics.shared_bus_delay must be boolean")
        if (jitter := wheel_ground.get("per_wheel_delay_jitter_ms")) is not None:
            if (isinstance(jitter, bool) or not isinstance(jitter, (int, float))
                    or not math.isfinite(jitter) or not 0. <= float(jitter) <= 5.):
                raise ValueError("Invalid wheel_ground_dynamics.per_wheel_delay_jitter_ms")

    chassis_cal = spec.get("chassis_calibration")
    if chassis_cal is not None:
        if not isinstance(chassis_cal, dict):
            raise ValueError("Invalid chassis_calibration configuration")
        target_mass = chassis_cal.get("target_total_mass_kg")
        if not isinstance(target_mass, (int, float)) or not math.isfinite(target_mass) or not 15. <= target_mass <= 35.:
            raise ValueError("Invalid chassis_calibration.target_total_mass_kg")
        _validate_float_array(chassis_cal.get("base_com_offset_m"), 3, "chassis_calibration.base_com_offset_m", allow_signed_bound=0.10)

    ground_friction = spec.get("ground_friction_range")
    if ground_friction is not None:
        _validate_float_array(ground_friction, 2, "ground_friction_range", positive=True)
        if not 0.10 <= ground_friction[0] < ground_friction[1] <= 1.2:
            raise ValueError("Invalid V25 ground_friction_range bounds")

    imu_ekf = spec.get("imu_ekf")
    if imu_ekf is not None:
        _validate_imu_ekf(imu_ekf)

    leg_env = spec.get("leg_high_speed_envelope")
    if leg_env is not None:
        _validate_leg_high_speed_envelope(leg_env)

    wheel_cfg, encoder, wheel_quantum = _load_wheel_and_encoders(spec, root)
    result = dict(
        schema=spec["schema"],
        contract_path=spec["contract_path"],
        contract_file_sha256=spec["contract_file_sha256"],
        physics_dt_s=spec["physics_dt_s"],
        coupled_leg_plant=plant_cfg,
        coupled_leg_model=model,
        leg_feedback=spec["leg_feedback"],
        leg_armature=arm,
        leg_friction=fric,
        gas_spring_plant=gas,
        wheel_response=wheel_cfg,
        wheel_source=spec["wheel_source"],
        dm_feedback=encoder,
        wheel_feedback=spec["wheel_feedback"],
        wheel_speed_quantum_rad_s=wheel_quantum,
    )
    if loaded_eff is not None:
        result["loaded_torque_efficiency"] = loaded_eff
    if wheel_ground is not None:
        result["wheel_ground_dynamics"] = wheel_ground
    if chassis_cal is not None:
        result["chassis_calibration"] = chassis_cal
    if ground_friction is not None:
        result["ground_friction_range"] = list(ground_friction)
    if ground_cal is not None:
        result["ground_calibration"] = ground_cal
    if imu_ekf is not None:
        result["imu_ekf"] = imu_ekf
    if leg_env is not None:
        result["leg_high_speed_envelope"] = leg_env
    return result


def _validate_leg_high_speed_envelope(cfg):
    if not isinstance(cfg, dict):
        raise ValueError("Invalid leg_high_speed_envelope configuration")
    if not isinstance(cfg.get("enabled", True), bool):
        raise ValueError("leg_high_speed_envelope.enabled must be boolean")
    if cfg.get("model") != "motoring_linear_droop_v1":
        raise ValueError("Unsupported leg_high_speed_envelope.model")
    if cfg.get("apply_stage", "post_lag") not in ("post_lag", "pre_lag"):
        raise ValueError("Invalid leg_high_speed_envelope.apply_stage")
    if not isinstance(cfg.get("braking_retains_full_cap", True), bool):
        raise ValueError("leg_high_speed_envelope.braking_retains_full_cap must be boolean")
    peak = float(cfg.get("peak_torque_nm", 40.0))
    if not math.isfinite(peak) or peak <= 0. or peak > 60.:
        raise ValueError("Invalid leg_high_speed_envelope.peak_torque_nm")
    w_min = float(cfg.get("zero_torque_speed_min_rad_s", 15.0))
    if not math.isfinite(w_min) or w_min <= 0. or w_min > 45.:
        raise ValueError("Invalid leg_high_speed_envelope.zero_torque_speed_min_rad_s")
    for key, lo_b, hi_b in (("zero_load_torque_nm", 20., 65.), ("slope_nm_per_rad_s", 0., 5.)):
        row = cfg.get(key)
        if not isinstance(row, dict) or "nominal" not in row or "range" not in row:
            raise ValueError(f"Invalid leg_high_speed_envelope.{key}")
        low, high = row["range"]
        nom = row["nominal"]
        if (not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    for v in (low, nom, high))
                or not lo_b <= low <= nom <= high <= hi_b):
            raise ValueError(f"Invalid leg_high_speed_envelope.{key} bounds")
    return cfg


class LegHighSpeedEnvelope:
    """Empirical DM8009 motoring torque-speed envelope (post-lag); braking retains full cap."""

    def __init__(self, spec, count, device, amplitude):
        cfg = spec["leg_high_speed_envelope"]
        self.cfg = cfg
        self.peak_torque_nm = float(cfg["peak_torque_nm"])
        self.braking_retains_full_cap = bool(cfg.get("braking_retains_full_cap", True))
        self.apply_stage = cfg.get("apply_stage", "post_lag")
        self.w_min = float(cfg.get("zero_torque_speed_min_rad_s", 15.0))
        t0_row = cfg["zero_load_torque_nm"]
        kv_row = cfg["slope_nm_per_rad_s"]
        # Shared per-env motor characteristic across all 4 identical DM8009 axes.
        self.zero_load_torque_nm = sample((count, 1), t0_row["nominal"], *t0_row["range"], amplitude, device)
        self.slope_nm_per_rad_s = sample((count, 1), kv_row["nominal"], *kv_row["range"], amplitude, device)
        # Keep zero-torque speed >= w_min for every sampled environment.
        max_slope = (self.zero_load_torque_nm / self.w_min).clamp_min(0.)
        self.slope_nm_per_rad_s = torch.minimum(self.slope_nm_per_rad_s, max_slope)

    def apply(self, torque, velocity):
        """Limit motoring torque (torque * velocity > 0) to clamp(T0 - kv * |w|, 0, T_peak)."""
        cap = (self.zero_load_torque_nm - self.slope_nm_per_rad_s * velocity.abs()).clamp(0., self.peak_torque_nm)
        motoring = (torque * velocity) > 0.
        limited = torque.sign() * torch.minimum(torque.abs(), cap)
        if self.braking_retains_full_cap:
            return torch.where(motoring, limited, torque.clamp(-self.peak_torque_nm, self.peak_torque_nm))
        return limited

    def summary(self):
        stats = lambda x: [float(x.min()), float(x.mean()), float(x.max())]
        w0 = self.zero_load_torque_nm / self.slope_nm_per_rad_s.clamp_min(1.e-6)
        return dict(
            model=self.cfg["model"],
            apply_stage=self.apply_stage,
            peak_torque_nm=self.peak_torque_nm,
            braking_retains_full_cap=self.braking_retains_full_cap,
            zero_load_torque_nm=stats(self.zero_load_torque_nm),
            slope_nm_per_rad_s=stats(self.slope_nm_per_rad_s),
            zero_torque_speed_rad_s=stats(w0),
        )


def control_substeps(spec, physics_dt, decimation):
    """How many native plant steps occur per calibrated controller sample."""
    if not spec:
        return 1
    feedback_dt = spec["physics_dt_s"]
    substeps = round(feedback_dt/physics_dt)
    if substeps < 1 or not math.isclose(substeps*physics_dt, feedback_dt, abs_tol=1.e-9, rel_tol=0.):
        raise ValueError("The calibrated 200 Hz real2sim feedback requires whole native substeps")
    if decimation % substeps:
        raise ValueError("Policy and feedback clocks need aligned sample boundaries")
    if "leg_transmission" in spec and not math.isclose(
            physics_dt, 1./spec["leg_transmission"]["native_physics_hz"], abs_tol=1.e-9, rel_tol=0.):
        raise ValueError("The V11 elastic plant requires the native physics clock declared in its contract")
    return substeps


def friction_keys(spec):
    """Axis order L hip, L knee, R hip, R knee. v3 shares hip/knee across sides; v3.1 is per motor."""
    if spec["leg_friction"].get("per_motor"):
        return ("left_hip", "left_knee", "right_hip", "right_knee")
    return ("hip", "knee", "hip", "knee")


def sample(shape, nominal, low, high, amplitude, device):
    """amplitude=0 keeps nominal; 1 is uniform over [low, high]."""
    nominal = torch.as_tensor(nominal, device=device, dtype=torch.float32)
    low = torch.as_tensor(low, device=device, dtype=torch.float32)
    high = torch.as_tensor(high, device=device, dtype=torch.float32)
    u = low+(high-low)*torch.rand(shape, device=device)
    return nominal+amplitude*(u-nominal)


def friction_settings(spec):
    row = spec["leg_friction"]
    return dict(enabled=True, model_path=row["model_path"], model_sha256=row["model_sha256"])


def sample_friction(spec, count, amplitude, device):
    """(count, 4) Coulomb torques in hip, knee, hip, knee order."""
    row = spec["leg_friction"]
    order = friction_keys(spec)
    return sample((count, 4), [row["nominal_nm"][j] for j in order],
                  [row["range_nm"][j][0] for j in order], [row["range_nm"][j][1] for j in order],
                  amplitude, device)


def sample_armature_scale(spec, count, amplitude, device):
    row = spec["leg_armature"]
    bound = torch.tensor([row["hip_fraction"], row["knee_fraction"]]*2, device=device)
    return 1.+amplitude*bound*torch.empty(count, 4, device=device).uniform_(-1., 1.)


def sample_armature(spec, count, amplitude, device, default_base):
    row = spec["leg_armature"]
    if "nominal_kg_m2" in row:
        base = torch.tensor(row["nominal_kg_m2"], device=device, dtype=torch.float32)
    else:
        base = float(default_base)
    return base*sample_armature_scale(spec, count, amplitude, device)


def sample_native_leg_friction(spec, count, amplitude, device):
    """Per-env (static, dynamic, viscous) tensors of shape (count, 4) for PhysX."""
    model = spec["coupled_leg_model"]
    nom = spec["leg_friction"].get("nominal_scale", 1.)
    low, high = spec["leg_friction"]["scale_range"]
    scale = sample((count, 4), nom, low, high, amplitude, device)
    static = torch.tensor(model["static_friction_nm"], device=device, dtype=torch.float32) * scale
    dynamic = torch.tensor(model["dynamic_friction_nm"], device=device, dtype=torch.float32) * scale
    viscous = torch.tensor(model["viscous_friction_nm_s_per_rad"], device=device, dtype=torch.float32).expand(count, -1).clone()
    return static, dynamic, viscous


class JointFitSpringForce:
    """Piecewise-linear side-specific additive spring force correction over the base curve."""

    def __init__(self, model, device):
        self.knots = torch.tensor(model["spring_correction_knots_m"], device=device, dtype=torch.float32)
        self.correction = torch.tensor(model["spring_correction_n"], device=device, dtype=torch.float32)

    def __call__(self, gas, compression, scale, offset):
        x = compression.clamp(self.knots[0], self.knots[-1])
        correction = torch.stack([
            gas.interpolate(self.knots, row, x[:, side])
            for side, row in enumerate(self.correction)
        ], dim=1)
        return gas.physical_force(x) * scale + offset + correction


def sample_spring_force_params(spec, count, amplitude, device):
    """Per-env independent L/R (force_scale, force_offset_n) tensors of shape (count, 2)."""
    gas = spec["gas_spring_plant"]
    base_scale = torch.tensor(gas["force_scale"], device=device, dtype=torch.float32).unsqueeze(0)
    base_offset = torch.tensor(gas["force_offset_n"], device=device, dtype=torch.float32).unsqueeze(0)
    scale = base_scale.expand(count, -1).clone()
    offset = base_offset.expand(count, -1).clone()
    if (dr := gas.get("force_scale_delta_range")) is not None:
        scale = scale + sample((count, 2), 0., dr[0], dr[1], amplitude, device)
    if (orng := gas.get("force_offset_range_n")) is not None:
        offset = offset + sample((count, 2), 0., orng[0], orng[1], amplitude, device)
    return scale, offset


def sample_spring_dissipation(spec, count, amplitude, device):
    """Per-env (slider_coulomb_n, slider_damping_n_s_per_m) tensors of shape (count, 2)."""
    model = spec["coupled_leg_model"]
    gas = spec["gas_spring_plant"]
    f_nom = gas.get("slider_friction_nominal_scale", 1.)
    d_nom = gas.get("slider_damping_nominal_scale", 1.)
    f_lo, f_hi = gas["slider_friction_scale_range"]
    d_lo, d_hi = gas["slider_damping_scale_range"]
    f_scale = sample((count, 2), f_nom, f_lo, f_hi, amplitude, device)
    d_scale = sample((count, 2), d_nom, d_lo, d_hi, amplitude, device)
    friction = torch.tensor(model["spring_slider_friction_n"], device=device, dtype=torch.float32) * f_scale
    damping = torch.tensor(model["spring_slider_damping_n_s_per_m"], device=device, dtype=torch.float32) * d_scale
    return friction, damping


def quantize_uniform(value, quantum):
    return torch.round(value/quantum)*quantum


def loaded_torque_efficiency_nominal(spec, device):
    """Return (1, 6) nominal motor efficiency in [LH, LK, LW, RH, RK, RW] ACTIVE order."""
    eff = (spec or {}).get("loaded_torque_efficiency")
    if not eff:
        return torch.ones(1, 6, device=device, dtype=torch.float32)
    leg = eff["leg_nominal"]
    wheel = eff["wheel_nominal"]
    return torch.tensor([[leg[0], leg[1], wheel[0], leg[2], leg[3], wheel[1]]], device=device, dtype=torch.float32)


def apply_chassis_calibration(spec, masses, inertias, coms, body_names):
    """Apply calibrated nominal total mass and base-link CoM offset before DR."""
    cal = (spec or {}).get("chassis_calibration")
    if not cal:
        return None
    base_id = body_names.index("base_link")
    nominal_total = float(masses[0].sum())
    base_mass = float(masses[0, base_id])
    target_total = float(cal["target_total_mass_kg"])
    target_base = target_total - (nominal_total - base_mass)
    if target_base <= 0. or base_mass <= 0.:
        raise ValueError("Invalid base mass when applying chassis_calibration")
    base_scale = target_base / base_mass
    masses[:, base_id] = masses[:, base_id] * base_scale
    inertias[:, base_id] = inertias[:, base_id] * base_scale
    com_offset = coms.new_tensor(cal["base_com_offset_m"])
    coms[:, base_id, :3] = coms[:, base_id, :3] + com_offset
    return dict(
        cad_total_mass_kg=nominal_total,
        target_total_mass_kg=target_total,
        base_mass_scale=base_scale,
        calibrated_base_mass_kg=float(masses[0, base_id]),
        base_com_offset_m=list(cal["base_com_offset_m"]),
    )


class PolicyActionDelay:
    """Discrete 200 Hz queueing delay between policy submission and PD target consumption."""

    def __init__(self, spec, count, device, physics_dt, amplitude):
        if abs(physics_dt - spec["physics_dt_s"]) > 1.e-9:
            raise ValueError("PolicyActionDelay requires aligned 200 Hz feedback clock")
        params = spec["leg_feedback"]["real_parameters"]
        row = params["policy_action_delay_ms"]
        self.delay_ms = sample((count, 1), row["nominal"], *row["range"], amplitude, device)
        self.delay_ticks = torch.round(self.delay_ms * 1.e-3 / physics_dt).long().clamp(0, MAX_POLICY_ACTION_TICKS).squeeze(-1)
        self.fraction = None
        if spec.get("schema") == V29_COUPLED_SCHEMA:
            ticks = self.delay_ms * 1.e-3 / physics_dt
            self.delay_ticks = ticks.floor().long().squeeze(-1).clamp_max(MAX_POLICY_ACTION_TICKS-1)
            self.fraction = ticks - self.delay_ticks[:, None]
        self.replaces_policy_frame_age = bool(params.get("policy_action_delay_replaces_frame_age", False))
        self.history_leg = torch.zeros(MAX_POLICY_ACTION_TICKS + 1, count, 4, device=device)
        self.history_wheel = torch.zeros(MAX_POLICY_ACTION_TICKS + 1, count, 2, device=device)
        self.pending = torch.ones(count, dtype=torch.bool, device=device)
        self._env_ids = torch.arange(count, device=device, dtype=torch.long)

    def reset(self, env_ids):
        self.pending[env_ids] = True
        self.history_leg[:, env_ids] = 0.
        self.history_wheel[:, env_ids] = 0.

    def apply(self, leg_actions, wheel_actions):
        replay = getattr(self, "apply_replay", None)
        return self._apply(leg_actions, wheel_actions) if replay is None else replay(leg_actions, wheel_actions)

    def _apply(self, leg_actions, wheel_actions):
        pending = self.pending[None, :, None]
        self.history_leg.copy_(torch.where(pending, leg_actions[None], self.history_leg))
        self.history_wheel.copy_(torch.where(pending, wheel_actions[None], self.history_wheel))
        self.pending.zero_()
        self.history_leg.copy_(torch.cat((leg_actions[None], self.history_leg[:-1])))
        self.history_wheel.copy_(torch.cat((wheel_actions[None], self.history_wheel[:-1])))
        legs = self.history_leg[self.delay_ticks, self._env_ids]
        wheels = self.history_wheel[self.delay_ticks, self._env_ids]
        if self.fraction is not None:
            older = self.delay_ticks + 1
            legs = torch.lerp(legs, self.history_leg[older, self._env_ids], self.fraction)
            wheels = torch.lerp(wheels, self.history_wheel[older, self._env_ids], self.fraction)
        return legs, wheels

    def summary(self):
        stats = lambda x: [float(x.min()), float(x.mean()), float(x.max())]
        return dict(
            delay_ms=stats(self.delay_ms),
            delay_ticks=stats(self.delay_ticks.float() if self.fraction is None
                              else self.delay_ticks + self.fraction[:, 0]),
            replaces_policy_frame_age=self.replaces_policy_frame_age,
        )


class DelayedMotor:
    """Exact first-order response to delayed, held inputs, averaged over one PD tick."""

    def __init__(self, ticks, tau_ms, dt):
        # The delayed command changes once inside the interval. Integrate the
        # older and newer constant inputs separately, including fractional ticks.
        self.index = ticks.floor().long().clamp_max(int(MAX_ACTUATION_TICKS)-1)
        self.env = torch.arange(len(ticks), device=ticks.device)[:, None]
        self.axis = torch.arange(ticks.shape[1], device=ticks.device)[None, :]
        self.f = ticks - self.index
        self.tau = tau_ms * .001 / dt
        self.old_decay = torch.exp(-self.f / self.tau)
        self.new_decay = torch.exp(-(1. - self.f) / self.tau)
        self.state = torch.zeros_like(ticks)

    def mean(self, history):
        older = history[self.index+1, self.env, self.axis]
        newer = history[self.index, self.env, self.axis]
        mid = older + self.old_decay * (self.state - older)
        end = newer + self.new_decay * (mid - newer)
        # Integral of y = u - tau * dy/dt.
        result = torch.lerp(newer, older, self.f) + self.tau * (self.state - end)
        self.state.copy_(end)
        return result


class WheelGroundDynamics:
    """Loaded ground wheel actuation lag and backlash/stiction deadband on L/R wheel torque."""

    def __init__(self, spec, count, device, physics_dt, amplitude):
        if abs(physics_dt - spec["physics_dt_s"]) > 1.e-9:
            raise ValueError("WheelGroundDynamics requires aligned 200 Hz feedback clock")
        cfg = spec["wheel_ground_dynamics"]
        d_row = cfg["extra_actuation_delay_ms"]
        b_row = cfg["torque_deadband_nm"]
        self.shared_bus_delay = bool(cfg.get("shared_bus_delay", False))
        self.per_wheel_delay_jitter_ms = float(cfg.get("per_wheel_delay_jitter_ms", 0.0))

        def draw_wheel_timing(row):
            if not self.shared_bus_delay:
                return sample((count, 2), row["nominal"], *row["range"], amplitude, device)
            bus = sample((count, 1), row["nominal"], *row["range"], amplitude, device)
            if self.per_wheel_delay_jitter_ms > 0.0:
                jitter = (
                    amplitude * self.per_wheel_delay_jitter_ms
                    * torch.empty((count, 2), device=device).uniform_(-1.0, 1.0)
                )
                return (bus + jitter).clamp(float(row["range"][0]), float(row["range"][1]))
            return bus.expand(count, 2).clone()

        self.delay_ms = draw_wheel_timing(d_row)
        self.deadband_nm = sample((count, 2), b_row["nominal"], *b_row["range"], amplitude, device)
        self.delay_ticks = (self.delay_ms * 1.e-3 / physics_dt).clamp(0., float(MAX_WHEEL_GROUND_DELAY_TICKS))
        self.history = torch.zeros(MAX_WHEEL_GROUND_DELAY_TICKS + 2, count, 2, device=device)
        self._env_ids = torch.arange(count, device=device, dtype=torch.long)[:, None]
        self._axis_ids = torch.arange(2, device=device, dtype=torch.long)[None, :]

        self.motor = None
        if spec.get("schema") == V29_COUPLED_SCHEMA:
            self.tau_ms = sample((count, 2), cfg["torque_time_constant_ms"]["nominal"],
                                 *cfg["torque_time_constant_ms"]["range"], amplitude, device)
            self.age_ms = draw_wheel_timing(cfg["feedback_age_ms"])
            self.age_ticks = self.age_ms * .001 / physics_dt
            self.motor = DelayedMotor(self.delay_ticks, self.tau_ms, physics_dt)
            self.previous = torch.zeros_like(self.delay_ms)
            self.pending = torch.ones(count, device=device, dtype=torch.bool)

    def feedback(self, velocity, *, commit):
        if self.motor is None:
            return velocity
        measured = torch.where(self.pending[:, None], velocity,
                               torch.lerp(velocity, self.previous, self.age_ticks))
        if commit:
            self.previous.copy_(velocity)
            self.pending.zero_()
        return measured

    def reset(self, env_ids):
        self.history[:, env_ids] = 0.
        if self.motor is not None:
            self.motor.state[env_ids] = 0.
            self.pending[env_ids] = True

    def apply(self, torque):
        self.history = torch.cat((torque[None], self.history[:-1]))
        if self.motor is not None:
            applied = self.motor.mean(self.history)
            return applied.sign() * (applied.abs() - self.deadband_nm).clamp_min(0.)
        idx0 = self.delay_ticks.floor().long().clamp(0, MAX_WHEEL_GROUND_DELAY_TICKS)
        weight = self.delay_ticks - idx0.to(self.delay_ticks.dtype)
        first = self.history[idx0, self._env_ids, self._axis_ids]
        second = self.history[idx0 + 1, self._env_ids, self._axis_ids]
        delayed = (1. - weight) * first + weight * second
        return delayed.sign() * (delayed.abs() - self.deadband_nm).clamp_min(0.)

    def summary(self):
        stats = lambda x: [float(x.min()), float(x.mean()), float(x.max())]
        result = dict(
            extra_actuation_delay_ms=stats(self.delay_ms),
            extra_delay_ticks=stats(self.delay_ticks),
            torque_deadband_nm=stats(self.deadband_nm),
            **(dict(torque_time_constant_ms=stats(self.tau_ms), feedback_age_ms=stats(self.age_ms))
               if self.motor is not None else {}),
        )
        if self.shared_bus_delay:
            result["shared_bus_delay"] = True
            result["per_wheel_delay_jitter_ms"] = self.per_wheel_delay_jitter_ms
        return result


class LegFeedbackTiming:
    """Per-environment DM feedback and actuation timing on four leg axes.

    Call update() once per 200 Hz feedback tick before the PD, actuate() on the PD
    output, and observe() at the policy boundary. All tensors are N x 4 in
    hip, knee, hip, knee order.
    """

    def __init__(self, spec, count, device, physics_dt, amplitude):
        if abs(physics_dt-spec["physics_dt_s"]) > 1e-9:
            raise ValueError("real2sim v3 timing is calibrated for 200 Hz physics only")
        p = spec["leg_feedback"]["real_parameters"]
        m = spec["leg_feedback"]["sim_mapping"]
        draw = lambda row: sample((count, 1), row["nominal"], *row["range"], amplitude, device)
        self.per_side_delay = bool(p.get("per_side_delay", False))
        draw_delay = (
            (lambda row: sample((count, 2), row["nominal"], *row["range"], amplitude, device).repeat_interleave(2, dim=1))
            if self.per_side_delay else draw
        )
        self.tau_ms = draw(p["velocity_filter_tau_ms"])
        self.age_ms = draw_delay(p["feedback_age_ms"])
        segmented = spec.get("schema") == V29_COUPLED_SCHEMA
        if segmented:
            row = p["actuation_delay_ms"]
            # Shared bus jitter per side, four distinct unloaded nominal axes.
            draw_ms = sample((count, 2), 0., *row["range"], 1., device).repeat_interleave(2, dim=1)
            nominal = torch.as_tensor(row["nominal"], device=device)
            self.act_ms = nominal + amplitude * (draw_ms - nominal)
        else:
            self.act_ms = draw_delay(p["actuation_delay_ms"])
        tau = (self.tau_ms+m["filter_tau_offset_ms"]).clamp_min(.5)*1e-3
        self.alpha = 1.-torch.exp(-physics_dt/tau)
        self.feedback_ticks = ((self.age_ms+m["zoh_equivalent_ms"])*1e-3/physics_dt).clamp(0., MAX_FEEDBACK_TICKS)
        self.observation_ticks = (self.age_ms*1e-3/physics_dt).clamp(0., 1.)
        self.actuation_ticks = (self.act_ms*1e-3/physics_dt).clamp(0., MAX_ACTUATION_TICKS)
        self.quantum = float(p["velocity_quantum_rad_s"])
        self.position_quantum = self.velocity_limit = None
        if (encoder := spec.get("dm_feedback")) is not None:
            self.position_quantum = 2.*encoder["position_range_rad"]/((1 << encoder["position_bits"])-1)
            self.velocity_limit = float(encoder["velocity_range_rad_s"])
            self.quantum = 2.*self.velocity_limit/((1 << encoder["velocity_bits"])-1)
        self.torque_tc_cfg = p.get("torque_time_constant_ms")
        self.torque_tc_ms = None
        self.torque_decay = None
        if isinstance(self.torque_tc_cfg, dict):
            nom = self.torque_tc_cfg["nominal"]
            if isinstance(nom, (int, float)):
                nom = [float(nom)] * 4
            lo, hi = self.torque_tc_cfg["range"]
            self.torque_tc_ms = sample((count, 4), nom, [lo] * 4, [hi] * 4, amplitude, device)
            tau_s = self.torque_tc_ms * 1.e-3
            decay = torch.where(tau_s > 0., torch.exp(-physics_dt / tau_s.clamp_min(1.e-9)), torch.zeros_like(tau_s))
            if bool((decay > 0.).any()):
                self.torque_decay = decay
        elif self.torque_tc_cfg is not None:
            self.torque_tc_ms = list(self.torque_tc_cfg)
            tau_s = torch.tensor(self.torque_tc_ms, device=device, dtype=torch.float32).unsqueeze(0) * 1.e-3
            decay = torch.where(tau_s > 0., torch.exp(-physics_dt / tau_s.clamp_min(1.e-9)), torch.zeros_like(tau_s))
            if bool((decay > 0.).any()):
                self.torque_decay = decay
        self.motor = DelayedMotor(self.actuation_ticks, self.torque_tc_ms, physics_dt) if segmented else None
        self.filtered = torch.zeros(count, 4, device=device)
        self.relative_ms = draw(p["velocity_relative_delay_ms"]) if "velocity_relative_delay_ms" in p else None
        self.relative_ticks = None if self.relative_ms is None else self.relative_ms * (.001 / physics_dt)
        self.history_q = torch.zeros(3, count, 4, device=device)  # index 0 newest
        self.history_v = torch.zeros_like(self.history_q)
        self.history_torque = torch.zeros(int(MAX_ACTUATION_TICKS) + 1, count, 4, device=device)
        self.filtered_torque = torch.zeros(count, 4, device=device)
        self.pending = torch.ones(count, dtype=torch.bool, device=device)

    def reset(self, env_ids):
        # State is re-seeded lazily from the first post-reset sample, after
        # every subclass has finished writing its reset pose.
        self.pending[env_ids] = True
        self.history_torque[:, env_ids] = 0.
        self.filtered_torque[env_ids] = 0.
        if self.motor is not None:
            self.motor.state[env_ids] = 0.

    def quantize(self, value):
        if self.velocity_limit is not None:
            limit = self.velocity_limit
            return torch.round((value.clamp(-limit, limit)+limit)/self.quantum)*self.quantum-limit
        return quantize_uniform(value, self.quantum)

    def quantize_position(self, value):
        if self.position_quantum is None:
            return value
        return quantize_uniform(value, self.position_quantum)

    @staticmethod
    def interpolate(history, ticks):
        max_idx = float(history.shape[0] - 2)
        index = ticks.floor().clamp(0., max_idx)
        weight = ticks - index
        if ticks.shape[-1] == 1:
            idx0 = index.reshape(-1).long()
            batch = torch.arange(history.shape[1], device=history.device, dtype=torch.long)
            first = history[idx0, batch]
            second = history[idx0 + 1, batch]
        else:
            idx0 = index.long()
            batch = torch.arange(history.shape[1], device=history.device, dtype=torch.long)[:, None]
            axis = torch.arange(history.shape[2], device=history.device, dtype=torch.long)[None, :]
            first = history[idx0, batch, axis]
            second = history[idx0 + 1, batch, axis]
        return (1. - weight) * first + weight * second

    def _seed(self, q, dq):
        pending = self.pending[:, None]
        self.filtered.copy_(torch.where(pending, dq, self.filtered))
        self.history_q.copy_(torch.where(pending[None], q[None], self.history_q))
        self.history_v.copy_(torch.where(pending[None], dq[None], self.history_v))
        self.history_torque.masked_fill_(pending[None], 0.)
        self.filtered_torque.masked_fill_(pending, 0.)
        self.pending.zero_()

    def update(self, q, dq):
        """True leg state -> (q_meas, dq_meas) used by the PD."""
        replay = getattr(self, "update_replay", None)
        return self._update(q, dq) if replay is None else replay(q, dq)

    def _update(self, q, dq):
        q = self.quantize_position(q)
        self._seed(q, dq)
        updated = self.filtered + self.alpha*(dq-self.filtered)
        measured = updated if self.relative_ticks is None else torch.lerp(
            updated, self.filtered, self.relative_ticks)
        self.filtered.copy_(updated)
        self.history_q.copy_(torch.cat((q[None], self.history_q[:-1])))
        self.history_v.copy_(torch.cat((measured[None], self.history_v[:-1])))
        return (self.interpolate(self.history_q, self.feedback_ticks),
                self.quantize(self.interpolate(self.history_v, self.feedback_ticks)))

    def observe(self, dq):
        """Policy-boundary DM velocity from the current true state, uncommitted."""
        peek = self.filtered+self.alpha*(dq-self.filtered)
        if self.relative_ticks is not None:
            peek = torch.lerp(peek, self.filtered, self.relative_ticks)
        w = self.observation_ticks
        value = self.quantize((1.-w)*peek+w*self.history_v[0])
        return torch.where(self.pending[:, None], self.quantize(dq), value)

    def observe_position(self, q):
        """Unwrapped encoder position at the policy boundary with feedback age only."""
        current = self.quantize_position(q)
        sample = self.quantize_position(torch.lerp(current, self.history_q[0], self.observation_ticks))
        return torch.where(self.pending[:, None], current, sample)

    def actuate(self, torque):
        replay = getattr(self, "actuate_replay", None)
        return self._actuate(torque) if replay is None else replay(torque)

    def _actuate(self, torque):
        self.history_torque.copy_(torch.cat((torque[None], self.history_torque[:-1])))
        if self.motor is not None:
            return self.motor.mean(self.history_torque)
        applied = self.interpolate(self.history_torque, self.actuation_ticks)
        if self.torque_decay is not None:
            updated = self.torque_decay*self.filtered_torque + (1.-self.torque_decay)*applied
            self.filtered_torque.copy_(updated)
            return updated
        return applied

    def summary(self):
        stats = lambda x: [float(x.min()), float(x.mean()), float(x.max())]
        result = dict(velocity_filter_tau_ms=stats(self.tau_ms), feedback_age_ms=stats(self.age_ms),
                      actuation_delay_ms=stats(self.act_ms), feedback_delay_ticks=stats(self.feedback_ticks),
                      actuation_delay_ticks=stats(self.actuation_ticks), velocity_quantum_rad_s=self.quantum)
        if self.relative_ms is not None:
            result["velocity_relative_delay_ms"] = stats(self.relative_ms)
        if self.per_side_delay:
            result["per_side_delay"] = True
        if isinstance(self.torque_tc_ms, torch.Tensor):
            result["torque_time_constant_ms"] = stats(self.torque_tc_ms)
        elif self.torque_tc_ms is not None:
            result["torque_time_constant_ms"] = list(self.torque_tc_ms)
        if self.position_quantum is not None:
            result.update(position_quantum_rad=self.position_quantum, velocity_full_scale_rad_s=self.velocity_limit)
        return result
