"""Real2Sim physical parameter randomization, spring fits, and chassis calibration."""
from __future__ import annotations

import math
import torch

from .plant_config import (
    COUPLED_SCHEMAS,
    JOINT_FIT_SCHEMAS,
    V11_SCHEMA,
    friction_keys,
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


