"""Decoupled identified-plant dynamics injection for MuJoCo full-vehicle sim2sim.

Reuses the repository's pure-PyTorch/NumPy identified models:
  - IdentifiedWheelResponse (inertia/armature, moving friction, 24V envelope, 5.5/3.5ms delay)
  - Gas spring force curve + C1 endpoint extrapolation (connect6 slide OR tendon4 spatial)
  - LegMotorFriction (DM joint Coulomb friction)
  - GimbalMotion (optional yaw velocity / pitch position servo disturbance)
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from wheeled_tasks.chassis.gimbal_motion import GimbalMotion, motion_contract
from wheeled_tasks.chassis.identified_wheel_response import IdentifiedWheelResponse
from wheeled_tasks.chassis.leg_motor_friction import LegMotorFriction

ROOT = Path(__file__).resolve().parents[2]
ACTIVE_JOINTS = ("L_joint1", "LL_joint1", "L_joint3", "R_joint1", "RR_joint1", "R_joint3")
LEG_JOINTS = ("L_joint1", "LL_joint1", "R_joint1", "RR_joint1")
WHEEL_JOINTS = ("L_joint3", "R_joint3")
SPRING_SLIDES = ("L_spring_slide", "R_spring_slide")


class TabulatedGasSpring:
    """Gas spring force evaluator matching `gas_spring_model.json` (with C1 extrapolation)."""

    def __init__(self, json_path: str | Path, gain: float = 1.0):
        data = json.loads(Path(json_path).read_text())
        self.knots = np.asarray(data["compression_knots_m"], dtype=np.float64)
        self.forces = np.asarray(data["force_knots_n"], dtype=np.float64)
        self.gain = float(gain) * float(data.get("default_gain", 1.0))
        ext = data.get("force_extension", {})
        self.low_rate = float(ext.get("low_compression_rate_per_m", 0.0))
        self.high_slope = float(ext.get("high_compression_slope_n_per_m", 0.0))
        self.s_min_geom = 0.0
        self.s_max_geom = 0.08

    def force(self, compression_m: float) -> float:
        s = float(np.clip(compression_m, self.s_min_geom, self.s_max_geom))
        if s < self.knots[0]:
            f = float(self.forces[0]) * math.exp(self.low_rate * (s - float(self.knots[0])))
        elif s > self.knots[-1]:
            f = float(self.forces[-1]) + self.high_slope * (s - float(self.knots[-1]))
        else:
            f = float(np.interp(s, self.knots, self.forces))
        return self.gain * max(0.0, f)


@dataclass
class IdentifiedPaths:
    wheel_model: Path | None = None
    gas_spring_model: Path | None = None
    gas_spring_binding: Path | None = None
    leg_friction_model: Path | None = None
    gimbal_motion: Path | None = None
    manifest: Path | None = None


def resolve_identified_paths(
    identified_dir: str | Path | None,
    usd_path: str | Path,
    *,
    wheel_model: str | Path | None = None,
    gas_spring_model: str | Path | None = None,
    leg_friction: str | Path | None = None,
) -> IdentifiedPaths:
    base = Path(identified_dir).resolve() if identified_dir else Path(usd_path).resolve().parent
    default_v202 = ROOT / "model/wheel_leg_v2.0.2/friction_v1/isaac"

    def pick(override, rel, fallback=None):
        if override is not None:
            return Path(override).resolve(strict=True)
        cand = base / rel
        if cand.is_file():
            return cand
        if fallback is not None and fallback.is_file():
            return fallback
        return None

    wheel = pick(wheel_model, "wheel_model.json", default_v202 / "wheel_model.json")
    spring = pick(gas_spring_model, "gas_spring_model.json", default_v202 / "gas_spring_model.json")
    spring_binding = pick(None, "gas_spring_binding.json", default_v202 / "gas_spring_binding.json")
    manifest = base / "manifest.json" if (base / "manifest.json").is_file() else (default_v202 / "manifest.json")

    friction = Path(leg_friction).resolve(strict=True) if leg_friction else None
    if friction is None:
        rt_file = base / "runtime.json"
        if rt_file.is_file():
            rt = json.loads(rt_file.read_text())
            lcfg = rt.get("leg_motor_friction", {})
            if lcfg.get("enabled") and lcfg.get("model_path"):
                p = ROOT / lcfg["model_path"]
                if p.is_file():
                    friction = p
        elif "friction_v1" in str(base) or "friction_v1" in str(usd_path):
            p = ROOT / "model/dm_leg_friction_20261031/model.json"
            if p.is_file():
                friction = p

    gimbal = base / "gimbal_motion.json" if (base / "gimbal_motion.json").is_file() else None
    return IdentifiedPaths(
        wheel_model=wheel,
        gas_spring_model=spring,
        gas_spring_binding=spring_binding,
        leg_friction_model=friction,
        gimbal_motion=gimbal,
        manifest=manifest if manifest.is_file() else None,
    )


class IdentifiedPlant:
    """Injects identified wheel, gas-spring, leg-friction, and gimbal dynamics into MuJoCo."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        formulation: str,
        spring_free_length_m: dict[str, float],
        paths: IdentifiedPaths,
        control_dt: float,
        seed: int = 106,
        gimbal_disturbance: bool = False,
        enable_wheel_response: bool = True,
        enable_leg_friction: bool = True,
    ):
        self.model = model
        self.formulation = formulation
        self.spring_free_length_m = dict(spring_free_length_m)
        self.control_dt = float(control_dt)
        self.gimbal_disturbance = gimbal_disturbance
        self.enable_wheel_response = enable_wheel_response
        self.enable_leg_friction = enable_leg_friction

        jnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
        self.jadr = {n: int(model.jnt_qposadr[i]) for i, n in enumerate(jnames) if n}
        self.dadr = {n: int(model.jnt_dofadr[i]) for i, n in enumerate(jnames) if n}

        # Wheel response & additional armature
        self.wheel_response: IdentifiedWheelResponse | None = None
        if paths.wheel_model is not None and enable_wheel_response:
            wdata = json.loads(paths.wheel_model.read_text())
            for wname in WHEEL_JOINTS:
                if wname in self.dadr and wname in wdata.get("axes", {}):
                    model.dof_armature[self.dadr[wname]] = float(
                        wdata["axes"][wname]["additional_armature_kg_m2"]
                    )
            wheel_sha = hashlib.sha256(paths.wheel_model.read_bytes()).hexdigest()
            self.wheel_response = IdentifiedWheelResponse(
                1,
                "cpu",
                control_dt,
                {
                    "enabled": True,
                    "model_path": str(paths.wheel_model),
                    "model_sha256": wheel_sha,
                    "apply_aggregate_delay": True,
                },
                root=ROOT,
            )

        # Gas spring
        self.gas_spring = TabulatedGasSpring(paths.gas_spring_model) if paths.gas_spring_model else None
        binding = json.loads(paths.gas_spring_binding.read_text()) if paths.gas_spring_binding else {}
        self.spring_s0 = {
            jn: float(binding.get(jn, {}).get("compression_at_q_zero_m", 0.06972766256835417))
            for jn in SPRING_SLIDES
        }
        self.spring_sign = {
            jn: float(binding.get(jn, {}).get("effort_sign", 1.0))
            for jn in SPRING_SLIDES
        }
        self.spring_full_ext = {
            side: float(binding.get(f"{side}_spring_slide", {}).get("full_extension_pin_distance_m", 0.232))
            for side in ("L", "R")
        }
        self.ten_ids = {
            side: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, f"{side}_gas_spring")
            for side in ("L", "R")
        }

        # Leg friction
        self.leg_friction: LegMotorFriction | None = None
        if paths.leg_friction_model is not None and enable_leg_friction:
            fric_sha = hashlib.sha256(paths.leg_friction_model.read_bytes()).hexdigest()
            self.leg_friction = LegMotorFriction(
                1,
                "cpu",
                {
                    "enabled": True,
                    "model_path": str(paths.leg_friction_model),
                    "model_sha256": fric_sha,
                },
                root=ROOT,
            )

        # Gimbal (if movable in MJCF)
        self.has_movable_gimbal = "M_joint1" in self.jadr and "M_joint2" in self.jadr
        self.gimbal: GimbalMotion | None = None
        if self.has_movable_gimbal:
            cfg = json.loads(paths.gimbal_motion.read_text()) if paths.gimbal_motion else motion_contract()
            self.gimbal = GimbalMotion(1, "cpu", control_dt, cfg, seed)

        self._last_wheel_passive = np.zeros(2, dtype=np.float64)
        self._last_leg_friction = np.zeros(4, dtype=np.float64)
        self._last_gimbal_effort = np.zeros(2, dtype=np.float64)
        self._ten_j_buf = np.zeros((1, model.nv), dtype=np.float64)

    def reset(self) -> None:
        if self.wheel_response is not None:
            self.wheel_response.reset()
        if self.gimbal is not None:
            self.gimbal.reset(torch.arange(1, dtype=torch.long))
        self._last_wheel_passive.fill(0.0)
        self._last_leg_friction.fill(0.0)
        self._last_gimbal_effort.fill(0.0)

    def step_control_rate(self, data: mujoco.MjData, active_torques_6: np.ndarray) -> np.ndarray:
        """Apply wheel delay/envelope + compute leg friction & gimbal effort at control_dt."""
        # active_torques_6 order: [L_joint1, LL_joint1, L_joint3, R_joint1, RR_joint1, R_joint3]
        tau = torch.tensor(active_torques_6, dtype=torch.float32).unsqueeze(0)
        dq_active = torch.tensor(
            [[data.qvel[self.dadr[n]] for n in ACTIVE_JOINTS]], dtype=torch.float32
        )
        if self.wheel_response is not None:
            tau = self.wheel_response.apply_torque(tau, dq_active)
            self._last_wheel_passive[:] = self.wheel_response.passive_effort[0].numpy()
        else:
            self._last_wheel_passive.fill(0.0)

        if self.leg_friction is not None:
            dq_legs = torch.tensor([[data.qvel[self.dadr[n]] for n in LEG_JOINTS]], dtype=torch.float32)
            self._last_leg_friction[:] = self.leg_friction.effort(dq_legs)[0].numpy()
        else:
            self._last_leg_friction.fill(0.0)

        if self.has_movable_gimbal:
            gq = np.array([data.qpos[self.jadr["M_joint1"]], data.qpos[self.jadr["M_joint2"]]])
            gdq = np.array([data.qvel[self.dadr["M_joint1"]], data.qvel[self.dadr["M_joint2"]]])
            if self.gimbal_disturbance and self.gimbal is not None:
                eff = self.gimbal.step(
                    torch.tensor(gq, dtype=torch.float32).unsqueeze(0),
                    torch.tensor(gdq, dtype=torch.float32).unsqueeze(0),
                    torch.ones(1, dtype=torch.bool),
                )
                self._last_gimbal_effort[:] = eff[0].numpy()
            else:
                # Hold gimbal cleanly at zero
                self._last_gimbal_effort[0] = float(np.clip(-0.5 * gdq[0], -2.0, 2.0))
                self._last_gimbal_effort[1] = float(np.clip(20.0 * (0.0 - gq[1]) - 0.5 * gdq[1], -10.0, 10.0))

        return tau[0].numpy().astype(np.float64)

    def apply_physics_step(self, data: mujoco.MjData, motor_torques_6: np.ndarray) -> None:
        """Apply motor torques, passive friction, gimbal torques, and continuous gas-spring forces."""
        data.qfrc_applied[:] = 0.0
        for idx, jname in enumerate(ACTIVE_JOINTS):
            data.qfrc_applied[self.dadr[jname]] += float(motor_torques_6[idx])
        for idx, jname in enumerate(LEG_JOINTS):
            data.qfrc_applied[self.dadr[jname]] += float(self._last_leg_friction[idx])
        for idx, jname in enumerate(WHEEL_JOINTS):
            data.qfrc_applied[self.dadr[jname]] += float(self._last_wheel_passive[idx])
        if self.has_movable_gimbal:
            data.qfrc_applied[self.dadr["M_joint1"]] += float(self._last_gimbal_effort[0])
            data.qfrc_applied[self.dadr["M_joint2"]] += float(self._last_gimbal_effort[1])

        if self.gas_spring is not None:
            if self.formulation == "connect6":
                for jname in SPRING_SLIDES:
                    if jname in self.jadr:
                        s = self.spring_s0[jname] - float(data.qpos[self.jadr[jname]])
                        f = self.gas_spring.force(s)
                        data.qfrc_applied[self.dadr[jname]] += self.spring_sign[jname] * f
            elif self.formulation == "tendon4":
                for side in ("L", "R"):
                    tid = self.ten_ids.get(side, -1)
                    if tid >= 0:
                        s = self.spring_full_ext[side] - float(data.ten_length[tid])
                        f = self.gas_spring.force(s)
                        adr = int(self.model.ten_J_rowadr[tid])
                        nnz = int(self.model.ten_J_rownnz[tid])
                        cols = self.model.ten_J_colind[adr : adr + nnz]
                        vals = data.ten_J[adr : adr + nnz]
                        data.qfrc_applied[cols] += f * vals
