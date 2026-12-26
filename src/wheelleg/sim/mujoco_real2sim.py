"""Unified real2sim contract applicator for MuJoCo closed-chain cross-validation.

Reads the exact same single-source-of-truth contract JSONs used by Isaac
(`contracts/wheelbipe_coupled_real2sim_v30.json` + `contracts/wheelbipe_real2sim_v30.json`)
so all 7 parameter groups match Isaac without duplicating constants:
  1. Motor zero / joint angle references (from model_spec / coupled plant)
  2. Calibrated chassis mass (23.0 kg) and longitudinal CoM offset (-0.003 m) + mj_setConst
  3. Side-specific gas spring curve, 7-knot additive corrections, force_scale/offset
  4. Leg rotor inertia, joint friction, slider friction/damping, DM8009 lag + high-speed envelope
  5. Wheel inertia and directional fwd/rev moving passive losses (wheel_response_v30.json)
  6. Wheel segmented torque delay, time constant, deadband, feedback age, 1-RPM quantization
  7. Dual-schedule PD gains, 5-frame 50 Hz obs history, action delay, DM velocity filter/age/quantization
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from wheelleg.sim import real2sim
from wheelleg.hardware.model import ROOT
from wheelleg.config import DEFAULT_PROFILE, specification

LEG_JOINTS = ("L_joint1", "LL_joint1", "R_joint1", "RR_joint1")
WHEEL_JOINTS = ("L_joint3", "R_joint3")
SPRING_SLIDES = ("L_spring_slide", "R_spring_slide")


def load_unified_params(profile_name: str = DEFAULT_PROFILE, root: Path = ROOT) -> dict:
    """Resolve all 7 unified Isaac/MuJoCo parameter groups from the versioned contract."""
    spec = specification(profile_name)
    r2s = real2sim.load(spec["real2sim"], root=root)
    coupled = r2s["coupled_leg_model"]
    wheel_model = json.loads((root / r2s["wheel_response"]["model_path"]).read_text())
    gas_model = json.loads((root / r2s["gas_spring_plant"]["model_path"]).read_text())
    ctrl = spec["control"]
    leg_fb = r2s["leg_feedback"]["real_parameters"]
    leg_map = r2s["leg_feedback"]["sim_mapping"]
    wg = r2s["wheel_ground_dynamics"]
    cal = r2s["chassis_calibration"]
    env_cfg = r2s.get("leg_high_speed_envelope")
    return {
        "profile": profile_name,
        "real2sim_contract": r2s["contract_path"],
        "real2sim_sha256": r2s["contract_file_sha256"],
        "physics_dt_s": float(r2s["physics_dt_s"]),
        "policy_hz": int(spec["policy_hz"]),
        "chassis_calibration": {
            "target_total_mass_kg": float(cal["target_total_mass_kg"]),
            "base_com_offset_m": [float(v) for v in cal["base_com_offset_m"]],
        },
        "gas_spring": {
            "compression_knots_m": [float(v) for v in gas_model["compression_knots_m"]],
            "force_knots_n": [float(v) for v in gas_model["force_knots_n"]],
            "force_scale": [float(v) for v in r2s["gas_spring_plant"]["force_scale"]],
            "force_offset_n": [float(v) for v in r2s["gas_spring_plant"]["force_offset_n"]],
            "correction_knots_m": [float(v) for v in coupled["spring_correction_knots_m"]],
            "correction_n": [[float(v) for v in row] for row in coupled["spring_correction_n"]],
            "slider_friction_n": [float(v) for v in coupled["spring_slider_friction_n"]],
            "slider_damping_n_s_per_m": [float(v) for v in coupled["spring_slider_damping_n_s_per_m"]],
        },
        "leg_plant": {
            "joint_names": list(LEG_JOINTS),
            "armature_kg_m2": [float(v) for v in coupled["armature_kg_m2"]],
            "static_friction_nm": [float(v) for v in coupled["static_friction_nm"]],
            "dynamic_friction_nm": [float(v) for v in coupled["dynamic_friction_nm"]],
            "viscous_friction_nm_s_per_rad": [float(v) for v in coupled["viscous_friction_nm_s_per_rad"]],
            "actuation_delay_ms": [float(v) for v in leg_fb["actuation_delay_ms"]["nominal"]],
            "torque_time_constant_ms": [float(v) for v in leg_fb["torque_time_constant_ms"]["nominal"]],
            "velocity_filter_tau_ms": float(leg_fb["velocity_filter_tau_ms"]["nominal"])
                                      + float(leg_map["filter_tau_offset_ms"]),
            "feedback_age_ms": float(leg_fb["feedback_age_ms"]["nominal"]),
            "policy_action_delay_ms": float(leg_fb["policy_action_delay_ms"]["nominal"]),
            "high_speed_envelope": (
                {
                    "enabled": bool(env_cfg.get("enabled", True)),
                    "model": env_cfg["model"],
                    "apply_stage": env_cfg.get("apply_stage", "post_lag"),
                    "peak_torque_nm": float(env_cfg["peak_torque_nm"]),
                    "zero_load_torque_nm": float(env_cfg["zero_load_torque_nm"]["nominal"]),
                    "slope_nm_per_rad_s": float(env_cfg["slope_nm_per_rad_s"]["nominal"]),
                    "braking_retains_full_cap": bool(env_cfg.get("braking_retains_full_cap", True)),
                }
                if env_cfg is not None else None
            ),
        },
        "wheel_plant": {
            "model_path": r2s["wheel_response"]["model_path"],
            "gear_ratio": float(wheel_model["gear_ratio"]),
            "software_torque_cap_nm": float(wheel_model["software_torque_cap_nm"]),
            "additional_armature_kg_m2": [
                float(wheel_model["axes"][jn]["additional_armature_kg_m2"]) for jn in WHEEL_JOINTS
            ],
            "directional_fit": {
                jn: wheel_model["axes"][jn]["directional_fit"] for jn in WHEEL_JOINTS
            },
            "zero_torque_speed_rad_s": [
                [float(v) for v in wheel_model["axes"][jn]["high_speed_envelope"]["zero_torque_speed_rad_s"]]
                for jn in WHEEL_JOINTS
            ],
            "extra_actuation_delay_ms": float(wg["extra_actuation_delay_ms"]["nominal"]),
            "torque_time_constant_ms": float(wg["torque_time_constant_ms"]["nominal"]),
            "torque_deadband_nm": float(wg["torque_deadband_nm"]["nominal"]),
            "feedback_age_ms": float(wg["feedback_age_ms"]["nominal"]),
            "velocity_quantum_rad_s": float(r2s["wheel_speed_quantum_rad_s"]),
        },
        "control": {
            "leg_kp": ctrl["leg_kp_nm_per_rad"],
            "leg_kd": ctrl["leg_kd_nm_s_per_rad"],
            "jump_pd_schedule": ctrl.get("jump_pd_schedule"),
            "history_frames": int(spec["motion"]["history_frames"]),
            "frame_dim": int(spec["motion"]["frame_dim"]),
            "dm_position_bits": int(r2s["dm_feedback"]["position_bits"]),
            "dm_velocity_bits": int(r2s["dm_feedback"]["velocity_bits"]),
            "dm_velocity_range_rad_s": float(r2s["dm_feedback"]["velocity_range_rad_s"]),
        },
    }


def apply_to_mujoco_model(model, data, params: dict) -> dict:
    """Apply unified real2sim mass/CoM, armature, and friction directly to a MuJoCo MjModel.

    Calls `mujoco.mj_setConst(model, data)` so subtree masses/inertias/CoM caches
    are recomputed cleanly (avoiding the stale 21.442 kg cache bug).
    """
    import mujoco

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if base_id < 0:
        raise ValueError("MuJoCo model missing base_link body")
    nominal_total = float(model.body_mass.sum())
    base_mass = float(model.body_mass[base_id])
    target_total = params["chassis_calibration"]["target_total_mass_kg"]
    target_base = target_total - (nominal_total - base_mass)
    scale = target_base / base_mass
    model.body_mass[base_id] = target_base
    model.body_inertia[base_id] *= scale
    model.body_ipos[base_id] += np.asarray(params["chassis_calibration"]["base_com_offset_m"], dtype=np.float64)

    def dof_adr(name: str) -> int:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"MuJoCo model missing joint: {name}")
        return int(model.jnt_dofadr[jid])

    for i, jn in enumerate(LEG_JOINTS):
        adr = dof_adr(jn)
        model.dof_armature[adr] = params["leg_plant"]["armature_kg_m2"][i]
        model.dof_frictionloss[adr] = params["leg_plant"]["dynamic_friction_nm"][i]
        model.dof_damping[adr] = params["leg_plant"]["viscous_friction_nm_s_per_rad"][i]

    for i, jn in enumerate(WHEEL_JOINTS):
        adr = dof_adr(jn)
        model.dof_armature[adr] = params["wheel_plant"]["additional_armature_kg_m2"][i]

    for i, jn in enumerate(SPRING_SLIDES):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            adr = int(model.jnt_dofadr[jid])
            model.dof_frictionloss[adr] = params["gas_spring"]["slider_friction_n"][i]

    mujoco.mj_setConst(model, data)
    return {
        "cad_total_mass_kg": nominal_total,
        "target_total_mass_kg": float(model.body_mass.sum()),
        "subtree_base_mass_kg": float(model.body_subtreemass[base_id]),
        "base_com_offset_m": list(params["chassis_calibration"]["base_com_offset_m"]),
        "leg_armature_kg_m2": list(params["leg_plant"]["armature_kg_m2"]),
        "wheel_additional_armature_kg_m2": list(params["wheel_plant"]["additional_armature_kg_m2"]),
    }


def apply_high_speed_envelope_np(torque: np.ndarray, velocity: np.ndarray, env_cfg: dict | None) -> np.ndarray:
    """NumPy equivalent of `real2sim.LegHighSpeedEnvelope.apply` for MuJoCo parity."""
    if not env_cfg or not env_cfg.get("enabled", True):
        return torque
    peak = float(env_cfg["peak_torque_nm"])
    t0 = float(env_cfg["zero_load_torque_nm"])
    slope = float(env_cfg["slope_nm_per_rad_s"])
    cap = np.clip(t0 - slope * np.abs(velocity), 0.0, peak)
    motoring = (torque * velocity) > 0.0
    limited = np.sign(torque) * np.minimum(np.abs(torque), cap)
    if env_cfg.get("braking_retains_full_cap", True):
        return np.where(motoring, limited, np.clip(torque, -peak, peak))
    return limited
