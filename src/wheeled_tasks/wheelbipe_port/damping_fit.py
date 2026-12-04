"""Fit passive losses on the fixed v2.0.2 CAD and quasi-static spring curve."""
from __future__ import annotations

from copy import deepcopy
import itertools
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import nnls

from .damping_recording import (
    Linkage, MIN_HIGH_ROD_SPEED_M_S, MIN_SPEED_RAD_S, MODES, VARIANTS, sha256,
)
from .training_contract import DEFAULT_LEG_ARMATURE_KG_M2


ROOT = Path(__file__).resolve().parents[3]
BASELINE = ROOT / "contracts/wheelbipe_real2sim_v20.json"
ELASTIC_BASELINE = ROOT / "contracts/wheelbipe_real2sim_v11.json"
TABLE = ROOT / "model/wheelbipe_port_v202/reset_kinematics.json"
SCHEMA = "wheelbipe-leg-damping-candidate-v1"
FRICTION_BAND = .05


def required_strokes():
    return {(waveform, band, direction, variant)
            for waveform, variants in VARIANTS.items()
            for band, direction, variant in itertools.product((1, 2, 3), (-1, 1), variants)}


def baseline_plant(asset, *, device="cpu"):
    from ..chassis.gas_spring_compensation import GasSpringCompensation
    from .real2sim import load

    spec = load(BASELINE)
    settings = deepcopy(asset.runtime["v5_control"]["gas_spring_compensation"])
    gas = spec["gas_spring_plant"]
    settings.update(model_file=gas["model_path"], model_sha256=gas["model_sha256"])
    return spec, GasSpringCompensation(settings, root=ROOT, device=device)


def baseline_axis(spec, side):
    names = [side + "_" + joint for joint in ("hip", "knee")]
    return {"coulomb_nm": [spec["leg_friction"]["nominal_nm"][n] for n in names],
            "motor_viscous_nm_s_rad": [0., 0.], "gas_viscous_n_s_m": [0., 0.],
            "gas_quadratic_n_s2_m2": [0., 0.], "armature_kg_m2": [DEFAULT_LEG_ARMATURE_KG_M2] * 2,
            "actuation_delay_s": spec["leg_feedback"]["real_parameters"]["actuation_delay_ms"]["nominal"] * .001}


def gas_damping(coeff, quadratic, compression_speed):
    """Positive extension force opposes positive compression speed, and vice versa."""
    compression_speed = np.asarray(compression_speed)
    direction = (compression_speed < 0).astype(int)
    return (np.asarray(coeff)[direction] + np.asarray(quadratic)[direction] * np.abs(compression_speed)) * compression_speed


def motor_loss(p, velocity):
    return (np.asarray(p["coulomb_nm"]) * np.clip(velocity / FRICTION_BAND, -1., 1.)
            + np.asarray(p["motor_viscous_nm_s_rad"]) * velocity)


def static_force(model, compression):
    """NumPy view of the sealed v3.2 physical curve for the CPU inverse dynamics."""
    s = np.clip(compression, float(model.geometry_compression_min), float(model.geometry_compression_max))
    x = model.model["compression_knots_m"]
    f = model.model["force_knots_n"]
    ext = model.model["force_extension"]
    low = ext["low_compression_anchor_m"]
    force = np.interp(s, x, f)
    force = np.where(s < low, np.interp(low, x, f) + ext["low_compression_slope_n_per_m"] * (s - low), force)
    return np.where(s > x[-1], f[-1] + ext["high_compression_slope_n_per_m"] * (s - x[-1]), force)


class InverseDynamics:
    """Project CAD tree inertial and gravity torques through the closed-chain tangent."""

    def __init__(self, asset, linkage, gravity):
        import mujoco

        self.mj = mujoco
        tree = ET.parse(asset.bundle / asset.manifest["urdf"])
        for link in tree.getroot().findall("link"):
            for child in [*link.findall("visual"), *link.findall("collision")]:
                link.remove(child)
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
        if self.model.nv != self.model.nq or self.model.nv != len(linkage.names):
            raise ValueError("CAD tree DOFs differ from the authenticated closed-chain table")
        self.indices = [self.model.joint(n).dofadr[0] for n in linkage.names]
        if sorted(self.indices) != list(range(self.model.nv)):
            raise ValueError("Non-scalar DOF in fixed-base CAD tree")
        self.model.opt.gravity[:] = gravity
        self.data = mujoco.MjData(self.model)
        self.effort = np.zeros(self.model.nv)
        self.linkage = linkage

    def effort_required(self, q, dq, ddq):
        position, velocity, acceleration, tangent = self.linkage.state(q, dq, ddq)
        result = np.empty_like(q)
        for i, (pos, vel, acc) in enumerate(zip(position, velocity, acceleration)):
            self.data.qpos[self.indices] = pos
            self.data.qvel[self.indices] = vel
            self.data.qacc[self.indices] = acc
            self.mj.mj_fwdPosition(self.model, self.data)
            self.mj.mj_fwdVelocity(self.model, self.data)
            self.mj.mj_rne(self.model, self.data, 1, self.effort)
            # Keep the documented passive hinge/slider numerical prior once.
            result[i] = tangent[i].T @ (self.effort[self.indices] + .002 * self._passive(vel))
        return result

    def _passive(self, velocity):
        result = velocity.copy()
        result[self.linkage.active] = 0.
        return result


def design(dq, ddq, speed, jacobian):
    """Nonnegative terms: motor Coulomb, viscous, armature; directional spring drag."""
    matrix = np.zeros((len(dq), 2, 10))
    for axis in range(2):
        matrix[:, axis, axis] = np.clip(dq[:, axis] / FRICTION_BAND, -1., 1.)
        matrix[:, axis, 2 + axis] = dq[:, axis]
        matrix[:, axis, 4 + axis] = ddq[:, axis]
    for direction in range(2):
        pressure_rate = np.where((speed < 0) == direction, speed, 0.)
        matrix[:, :, 6 + direction] = -jacobian * pressure_rate[:, None]
        matrix[:, :, 8 + direction] = matrix[:, :, 6 + direction] * np.abs(speed[:, None])
    return matrix


def solve_stages(stages, *, quadratic=False):
    if not stages:
        raise ValueError("No usable fit stages")
    end = 10 if quadratic else 8
    fit = []
    for row in stages:
        x, y = row["matrix"][..., :end], row["target"]
        weight = 1. / np.sqrt(len(y))
        fit.append((x.reshape(-1, end) * weight, y.ravel() * weight))
    matrix = np.concatenate([x for x, _ in fit])
    target = np.concatenate([y for _, y in fit])
    scale = np.linalg.norm(matrix, axis=0)
    if np.any(scale < 1.e-10):
        raise ValueError("Unexcited motor, inertia or directional spring coefficient")
    scaled = matrix / scale
    condition = float(np.linalg.cond(scaled))
    if condition > 250.:
        raise ValueError(f"Motor and spring losses are not independently observable (condition {condition:.1f})")
    coefficient = nnls(scaled, target)[0] / scale
    if not quadratic:
        coefficient = np.r_[coefficient, 0., 0.]
    return coefficient, condition


def stage_response(recording, stage, linkage, plant=None, dynamics=None, delay=0.):
    """Audit actual speed and compute a torque residual only for fit stages."""
    start, end = stage["start"], stage["end"]
    t = np.arange(start, end, .002)
    q, dq, ddq = recording.kinematics(t)
    compression, speed, jacobian = linkage.spring(q, dq)
    beta = linkage.beta(q)
    relative_speed = np.gradient(beta, .002)
    common_speed = (1. if recording.side == "right" else -1.) * dq[:, 0]
    waveform = stage["waveform"]
    actual = common_speed if waveform == 14 else relative_speed
    leg_speed = float(np.percentile(np.abs(actual), 95))
    result = {"actual_speed_p95_rad_s": leg_speed, "slider_speed_p95_m_s": float(np.percentile(np.abs(speed), 95))}
    if waveform in MODES and not recording.legacy:
        config = recording.parameters["frequency_sweep"]["ros__parameters"]
        key = "theta" if waveform == 14 else "beta"
        variant = stage["variant"]
        if stage["band"] not in (1, 2, 3) or stage["direction"] not in (-1, 1) or variant not in VARIANTS[waveform]:
            raise ValueError("Invalid stage speed band, direction or geometry")
        band = stage["band"] - 1
        target = config[f"joint_damping_{key}_speeds_rad_s"][band]
        directed_speed = actual * stage["direction"]
        speed_min = max(.8 * target, MIN_SPEED_RAD_S[waveform][band])
        if np.mean(directed_speed >= speed_min) < .15:
            raise ValueError("Measured directional speed fell below the required band")
        low, high = config["joint_damping_beta_deg"]
        if waveform == 14:
            center = (low, (low + high) / 2., high)[VARIANTS[waveform].index(variant)]
            if (result["slider_speed_p95_m_s"] > .015 or np.ptp(beta) > .035
                    or abs(np.rad2deg(np.median(beta)) - center) > 2.):
                raise ValueError("Measured knee missed its fixed-shape work point")
        elif np.ptp(beta) < .8 * np.deg2rad(high - low):
            raise ValueError("Measured knee travel fell below 80% of the commanded span")
        if waveform == 16:
            sign = 1. if variant == "same_sign" else -1.
            coupled_speed = common_speed * stage["direction"] * sign
            if np.mean((directed_speed >= speed_min) & (coupled_speed >= .12 * config["joint_damping_theta_speeds_rad_s"][band])) < .15:
                raise ValueError("Measured hip and knee failed to move in the required coupled direction")
        if waveform != 14 and band == 2 and np.mean(-speed * stage["direction"] >= MIN_HIGH_ROD_SPEED_M_S) < .15:
            raise ValueError("Measured high-band gas-spring speed fell below 0.15 m/s")
    if dynamics is not None:
        # Movement below the encoder's usable bandwidth is kept in replay, not used to infer dry friction.
        use = (np.arange(len(t)) >= 8) & (np.arange(len(t)) < len(t) - 8)
        use &= np.max(np.abs(dq), axis=1) >= .075
        if np.count_nonzero(use) < 30:
            raise ValueError("Insufficient moving encoder samples")
        q, dq, ddq = q[use], dq[use], ddq[use]
        nominal = dynamics.effort_required(q, dq, ddq) - jacobian[use] * static_force(plant, compression[use])[:, None]
        result.update(matrix=design(dq, ddq, speed[use], jacobian[use]),
                      target=recording.encoded_effort(t[use] - delay) - nominal)
    return result


def identify(asset, recordings, *, quadratic=False):
    spec, plant = baseline_plant(asset)
    table = json.loads(TABLE.read_text())
    if not recordings or len({r.raw_sha256 for r in recordings}) != len(recordings):
        raise ValueError("Fit acquisitions must have different raw hashes")
    if any(r.split != "fit" or r.fixture != "horizontal" for r in recordings):
        raise ValueError("Only separate horizontal fit acquisitions may determine the damping parameters")
    sides, audit = {}, {}
    for side in ("left", "right"):
        selected = [r for r in recordings if r.side == side]
        linkage = Linkage(asset, table, side)
        params = baseline_axis(spec, side)
        stages, excluded, scope = [], [], set()
        for record in selected:
            inverse = InverseDynamics(asset, linkage, record.gravity)
            for stage in record.stages():
                if stage["waveform"] not in MODES:
                    continue
                try:
                    if stage["issues"]:
                        raise ValueError(", ".join(stage["issues"]))
                    response = stage_response(record, stage, linkage, plant, inverse, params["actuation_delay_s"])
                except ValueError as error:
                    excluded.append({"stage": stage["id"], "recording_sha256": record.raw_sha256, "reason": str(error)})
                    continue
                response["temperature_c"] = stage["rotor_temperature_c"]
                stages.append(response)
                scope.add((stage["waveform"], stage["band"], stage["direction"], stage["variant"]))
        missed = sorted(required_strokes() - scope)
        audit[side] = {"used_stages": len(stages), "excluded": excluded, "missing_cells": missed}
        if missed:
            continue
        try:
            coeff, condition = solve_stages(stages, quadratic=quadratic)
        except ValueError as error:
            audit[side]["reason"] = str(error)
            continue
        for key, a in (("coulomb_nm", 0), ("motor_viscous_nm_s_rad", 2), ("armature_kg_m2", 4),
                       ("gas_viscous_n_s_m", 6), ("gas_quadratic_n_s2_m2", 8)):
            params[key] = coeff[a:a+2].tolist()
        pred_errors = [np.mean((row["matrix"] @ coeff - row["target"]) ** 2, axis=0) for row in stages]
        temperatures = np.asarray([row["temperature_c"] for row in stages])
        audit[side].update(design_condition=condition, residual_rmse_nm=np.sqrt(np.mean(pred_errors, axis=0)).tolist(),
                           rotor_temperature_range_c=np.stack((temperatures.min(0), temperatures.max(0)), axis=1).tolist(),
                           max_slider_p95_m_s=max(row["slider_speed_p95_m_s"] for row in stages))
        sides[side] = params
    return {"schema": SCHEMA, "runtime_admissible": False, "asset_spec_sha256": asset.spec_sha256,
            "baseline_sha256": sha256(BASELINE), "static_spring_sha256": spec["gas_spring_plant"]["model_sha256"],
            "fit_raw_sha256": [record.raw_sha256 for record in recordings],
            "fit_contract_ids": [record.manifest["contract_id"] for record in recordings],
            "calibration_sha256": sha256(TABLE), "sides": sides, "audit": audit,
            "scope": "installed leg effective losses at the tested temperature and load. Gas-rate projection also includes unseparated passive joint/seal losses. Encoded torque scale and actuation delay are priors."}


def read_candidate(path, asset, spec):
    candidate = json.loads(Path(path).read_text())
    if (candidate["schema"] != SCHEMA or candidate["asset_spec_sha256"] != asset.spec_sha256
            or candidate["baseline_sha256"] != sha256(BASELINE)
            or candidate["calibration_sha256"] != sha256(TABLE)
            or candidate["static_spring_sha256"] != spec["gas_spring_plant"]["model_sha256"]
            or candidate.get("runtime_admissible") is not False):
        raise ValueError("Candidate belongs to a different or unsealed model")
    if not candidate["fit_raw_sha256"] or not candidate["fit_contract_ids"]:
        raise ValueError("Candidate must cite its fit acquisitions")
    for side, params in candidate["sides"].items():
        if side not in ("left", "right") or set(params) != set(baseline_axis(spec, side)):
            raise ValueError("Invalid candidate leg mapping")
        for name, value in params.items():
            value = np.asarray(value, dtype=float)
            if (value.shape != (() if name == "actuation_delay_s" else (2,))
                    or not np.isfinite(value).all() or np.any(value < 0.)):
                raise ValueError(f"Invalid passive candidate parameter {name}")
        if params["actuation_delay_s"] != baseline_axis(spec, side)["actuation_delay_s"]:
            raise ValueError("The actuation delay is fixed to the baseline prior")
    return candidate
