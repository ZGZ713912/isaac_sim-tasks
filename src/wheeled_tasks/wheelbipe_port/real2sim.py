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
MAX_FEEDBACK_TICKS = 2.


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path=CONTRACT, root=ROOT):
    root = Path(root)
    spec = json.loads((root/path).read_text())
    spec["contract_path"] = str(path)
    spec["contract_file_sha256"] = digest(root/path)
    if spec.get("schema") in (V11_RIGID_SCHEMA, V11_SCHEMA, V20_RIGID_SCHEMA):
        return _load_v11(spec, root)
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


def _load_v11(spec, root):
    from wheeled_tasks.chassis.identified_wheel_response_v210 import load_wheel_response, validate_wheel_model
    from .model import BUNDLE

    link = spec["leg_plant"]
    if digest(root/link["contract_path"]) != link["contract_sha256"]:
        raise ValueError("V11 leg plant contract SHA differs")
    leg = load(link["contract_path"], root)
    if leg["schema"] != "wheelbipe-real2sim-v3" or leg.get("version") != "3.2.0":
        raise ValueError("V11 requires the identified v3.2 leg plant")
    wheel_cfg, wheel = load_wheel_response(spec["wheel_response"], root)
    if not wheel_cfg["enabled"] or not wheel_cfg["apply_aggregate_delay"]:
        raise ValueError("V11 requires the identified wheel response and its aggregate delay")
    validate_wheel_model(wheel)
    model_spec = root/BUNDLE.relative_to(ROOT)/"model_spec.json"
    if (wheel["asset_rebinding"]["model_spec_sha256"] != digest(model_spec)
            or wheel["identification_revision"]["model_version"] != "2.1.0"
            or wheel["identification_revision"]["source_csv_sha256"] != spec["wheel_source"]["raw_sweep_sha256"]
            or not all("moving_friction_positive_nm" in row for row in wheel["axes"].values())
            or wheel["controller_velocity_p_nm_per_rad_s"] != .5 or wheel["software_torque_cap_nm"] != 4.5):
        raise ValueError("V11 wheel fit differs from the CAD binding or the RMCS wheel control contract")
    encoder = spec["dm_feedback"]
    if (any(type(encoder[key]) is not int for key in ("position_bits", "velocity_bits"))
            or encoder["position_bits"] != 16 or encoder["velocity_bits"] != 12
            or not math.isclose(encoder["position_range_rad"], math.pi, rel_tol=0., abs_tol=1.e-12)
            or encoder["velocity_range_rad_s"] != 45):
        raise ValueError("V11 DM feedback encoding differs from the RMCS DM8009 decoder")
    wheel_rpm_step = spec["wheel_feedback"]["motor_velocity_quantum_rpm"]
    if wheel_rpm_step != 1:
        raise ValueError("V11 C620 velocity feedback requires the one-RPM rotor grid")
    result = dict(leg, schema=spec["schema"], contract_path=spec["contract_path"],
                contract_file_sha256=spec["contract_file_sha256"], leg_plant=link,
                wheel_response=wheel_cfg, dm_feedback=encoder,
                wheel_speed_quantum_rad_s=wheel_rpm_step*math.tau/(60.*wheel["gear_ratio"]))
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


def quantize_uniform(value, quantum):
    return torch.round(value/quantum)*quantum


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
        self.tau_ms, self.age_ms, self.act_ms = (draw(p[k]) for k in
            ("velocity_filter_tau_ms", "feedback_age_ms", "actuation_delay_ms"))
        tau = (self.tau_ms+m["filter_tau_offset_ms"]).clamp_min(.5)*1e-3
        self.alpha = 1.-torch.exp(-physics_dt/tau)
        self.feedback_ticks = ((self.age_ms+m["zoh_equivalent_ms"])*1e-3/physics_dt).clamp(0., MAX_FEEDBACK_TICKS)
        self.observation_ticks = (self.age_ms*1e-3/physics_dt).clamp(0., 1.)
        self.actuation_ticks = (self.act_ms*1e-3/physics_dt).clamp(0., 1.)
        self.quantum = float(p["velocity_quantum_rad_s"])
        self.position_quantum = self.velocity_limit = None
        if (encoder := spec.get("dm_feedback")) is not None:
            self.position_quantum = 2.*encoder["position_range_rad"]/((1 << encoder["position_bits"])-1)
            self.velocity_limit = float(encoder["velocity_range_rad_s"])
            self.quantum = 2.*self.velocity_limit/((1 << encoder["velocity_bits"])-1)
        self.filtered = torch.zeros(count, 4, device=device)
        self.history_q = torch.zeros(3, count, 4, device=device)  # index 0 newest
        self.history_v = torch.zeros_like(self.history_q)
        self.previous_torque = torch.zeros(count, 4, device=device)
        self.pending = torch.ones(count, dtype=torch.bool, device=device)

    def reset(self, env_ids):
        # State is re-seeded lazily from the first post-reset sample, after
        # every subclass has finished writing its reset pose.
        self.pending[env_ids] = True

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
        index = ticks.floor().clamp(0., MAX_FEEDBACK_TICKS-1.)
        weight = ticks-index
        first = torch.where(index < .5, history[0], history[1])
        second = torch.where(index < .5, history[1], history[2])
        return (1.-weight)*first+weight*second

    def _seed(self, q, dq):
        ids = self.pending.nonzero().flatten()
        if len(ids):
            self.filtered[ids] = dq[ids]
            self.history_q[:, ids] = q[ids]
            self.history_v[:, ids] = dq[ids]
            self.previous_torque[ids] = 0.
            self.pending[ids] = False

    def update(self, q, dq):
        """True leg state -> (q_meas, dq_meas) used by the PD."""
        q = self.quantize_position(q)
        self._seed(q, dq)
        self.filtered += self.alpha*(dq-self.filtered)
        self.history_q = torch.cat((q[None], self.history_q[:-1]))
        self.history_v = torch.cat((self.filtered[None], self.history_v[:-1]))
        return (self.interpolate(self.history_q, self.feedback_ticks),
                self.quantize(self.interpolate(self.history_v, self.feedback_ticks)))

    def observe(self, dq):
        """Policy-boundary DM velocity from the current true state, uncommitted."""
        peek = self.filtered+self.alpha*(dq-self.filtered)
        w = self.observation_ticks
        value = self.quantize((1.-w)*peek+w*self.history_v[0])
        return torch.where(self.pending[:, None], self.quantize(dq), value)

    def observe_position(self, q):
        """Unwrapped encoder position at the policy boundary with feedback age only."""
        current = self.quantize_position(q)
        sample = self.quantize_position(torch.lerp(current, self.history_q[0], self.observation_ticks))
        return torch.where(self.pending[:, None], current, sample)

    def actuate(self, torque):
        b = self.actuation_ticks
        applied = (1.-b)*torque+b*self.previous_torque
        self.previous_torque = torque.clone()
        return applied

    def summary(self):
        stats = lambda x: [float(x.min()), float(x.mean()), float(x.max())]
        result = dict(velocity_filter_tau_ms=stats(self.tau_ms), feedback_age_ms=stats(self.age_ms),
                      actuation_delay_ms=stats(self.act_ms), feedback_delay_ticks=stats(self.feedback_ticks),
                      actuation_delay_ticks=stats(self.actuation_ticks), velocity_quantum_rad_s=self.quantum)
        if self.position_quantum is not None:
            result.update(position_quantum_rad=self.position_quantum, velocity_full_scale_rad_s=self.velocity_limit)
        return result
