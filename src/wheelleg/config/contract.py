"""Explicit physical settings and optional closed-chain gap diagnostics."""
from __future__ import annotations

import math

CONSTRAINT_DIAGNOSTIC_SCOPE = "policy observation boundaries only; not a per-physics-step maximum"
DEFAULT_LEG_ARMATURE_KG_M2 = 0.015795


def projection_penalty(value):
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("Target-projection penalty must be finite and nonnegative")
    return value


def leg_pd_gains(kp, kd):
    kp, kd = float(kp), float(kd)
    if not math.isfinite(kp) or kp <= 0.0 or not math.isfinite(kd) or kd < 0.0:
        raise ValueError("Leg PD requires finite Kp>0 and Kd>=0")
    return kp, kd


def resolve_leg_pd_gains(kp, kd):
    """Resolve shared gains or ordered (hip, knee) gains for each motor pair."""
    def pair(value):
        if isinstance(value, dict):
            if set(value) != {"hip", "knee"}:
                raise ValueError("Split leg PD requires both hip and knee gains")
            return value["hip"], value["knee"]
        if isinstance(value, tuple):
            return value
        return value, value

    if not isinstance(kp, (dict, tuple)) and not isinstance(kd, (dict, tuple)):
        return leg_pd_gains(kp, kd)
    hip_kp, knee_kp = pair(kp)
    hip_kd, knee_kd = pair(kd)
    hip = leg_pd_gains(hip_kp, hip_kd)
    knee = leg_pd_gains(knee_kp, knee_kd)
    return (hip[0], knee[0]), (hip[1], knee[1])


def target_overtravel_rad(value):
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 0.35:
        raise ValueError("Virtual pair-target overtravel must be within 0..0.35 rad")
    return value


def leg_armature_kg_m2(value):
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("Leg armature must be finite and nonnegative in kg*m^2")
    return value


def constraint_limit_m(millimetres):
    if millimetres is None:
        return None
    value = float(millimetres)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("Closed-chain limit must be finite and positive in millimetres")
    return value / 1000.0


def check_constraint_gap(gap_m, limit_m, context):
    if not math.isfinite(gap_m):
        raise ValueError(f"{context} native loop diagnostic is nonfinite")
    if limit_m is not None and gap_m > limit_m:
        raise ValueError(f"{context} native loop gap {gap_m}m exceeds {limit_m}m or is nonfinite")
