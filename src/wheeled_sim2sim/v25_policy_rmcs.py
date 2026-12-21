"""V25 ONNX policy runner and RMCS-aligned controller / fallen-recovery state machine.

Matches:
  - RMCS `wheel-leg-infantry-v25.yaml` & `V25_coupled_real2sim_20000.deployment.json`
  - `rmcs_core/src/controller/chassis/wheel_leg/joint_coordinates.hpp`
  - `rmcs_core/src/controller/chassis/wheel_leg/joint_control.hpp`
  - `rmcs_core/src/controller/chassis/wheel_leg/recovery.{hpp,cpp}`
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort

# Control order: [L_joint1, LL_joint1, R_joint1, RR_joint1, L_joint3, R_joint3]
# Active order (plant/USD): [L_joint1, LL_joint1, L_joint3, R_joint1, RR_joint1, R_joint3]
CONTROL_JOINTS = ("L_joint1", "LL_joint1", "R_joint1", "RR_joint1", "L_joint3", "R_joint3")
ACTIVE_JOINTS = ("L_joint1", "LL_joint1", "L_joint3", "R_joint1", "RR_joint1", "R_joint3")
CONTROL_TO_ACTIVE = [0, 1, 4, 2, 3, 5]
ACTIVE_TO_CONTROL = [0, 1, 3, 4, 2, 5]
POLICY_FROM_CONTROL = [0, 2, 1, 3, 4, 5]
CONTROL_FROM_POLICY = [0, 2, 1, 3, 4, 5]

POLICY_REFERENCE_LEGS = np.array(
    [-0.42, 0.13722330866417465, 0.42, -0.13721605817245947], dtype=np.float64
)
RUNNING_TORQUE_BOUNDS = np.array(
    [[-0.14084732125908495, 1.4282761689185115], [-0.14084732125908495, 1.4282761689185115]],
    dtype=np.float64,
)
MECHANICAL_BOUNDS = np.array(
    [[-0.14089326779459427, 1.4282761689183354], [-0.14084732125908661, 1.4283102010167998]],
    dtype=np.float64,
)
LEG_TORQUE_LIMIT = 40.0
WHEEL_TORQUE_LIMIT = 4.5
HINGE_MARGIN = 0.03


def _wrap_pi(x: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(x), np.cos(x))


def pd_and_limit_torque(
    target_ctrl: np.ndarray,
    q_ctrl: np.ndarray,
    dq_ctrl: np.ndarray,
    leg_kp: np.ndarray,
    leg_kd: np.ndarray,
) -> np.ndarray:
    """Exact port of `joint_control.hpp` `pd_torque` + `limit_torque` (in model coordinates)."""
    tau = np.zeros(6, dtype=np.float64)
    tau[:4] = leg_kp * (target_ctrl[:4] - q_ctrl[:4]) - leg_kd * dq_ctrl[:4]
    tau[4:] = np.clip(0.5 * (target_ctrl[4:] - dq_ctrl[4:]), -WHEEL_TORQUE_LIMIT, WHEEL_TORQUE_LIMIT)

    tau[:4] = np.clip(tau[:4], -LEG_TORQUE_LIMIT, LEG_TORQUE_LIMIT)
    for side in range(2):
        hip = 2 * side
        knee = hip + 1
        sign = 1.0 if side == 0 else -1.0
        relative = sign * (q_ctrl[knee] - q_ctrl[hip])
        outward = sign * (tau[knee] - tau[hip])
        if (relative >= RUNNING_TORQUE_BOUNDS[side, 1] - HINGE_MARGIN and outward > 0.0) or (
            relative <= RUNNING_TORQUE_BOUNDS[side, 0] + HINGE_MARGIN and outward < 0.0
        ):
            tau[hip] += sign * outward * 0.5
            tau[knee] -= sign * outward * 0.5
    max_abs = float(np.max(np.abs(tau[:4])))
    if max_abs > LEG_TORQUE_LIMIT:
        tau[:4] *= LEG_TORQUE_LIMIT / max_abs
    tau[4:] = np.clip(tau[4:], -WHEEL_TORQUE_LIMIT, WHEEL_TORQUE_LIMIT)
    return tau


@dataclass
class V25Contract:
    policy_hz: float
    history_frames: int
    frame_size: int
    scales: np.ndarray
    joint_select: list[int]
    leg_action_scale: float
    wheel_action_scale: float
    wheel_target_limit: float
    leg_kp: np.ndarray
    leg_kd: np.ndarray

    @classmethod
    def load(cls, onnx_path: Path, deployment_json: Path | None, ort_meta: dict[str, str]) -> "V25Contract":
        scales_meta = ort_meta.get("rmcs_observation_scales")
        default_scales = (
            np.fromstring(scales_meta, sep=",", dtype=np.float32)
            if scales_meta
            else np.ones(35, dtype=np.float32)
        )
        if deployment_json is not None and deployment_json.is_file():
            doc = json.loads(deployment_json.read_text())
            dc = doc["deployment_contract"]
            obs = dc.get("observation", {})
            doc_meta = doc.get("metadata", {})
            if "scales" in obs:
                scales = np.asarray(obs["scales"], dtype=np.float32)
            elif "rmcs_observation_scales" in doc_meta:
                scales = np.fromstring(doc_meta["rmcs_observation_scales"], sep=",", dtype=np.float32)
            else:
                scales = default_scales

            if "leg_kp_Nm_per_rad" in dc:
                kp2 = dc["leg_kp_Nm_per_rad"]
                kd2 = dc["leg_kd_Nm_per_rad_s"]
                leg_kp = np.array([kp2[0], kp2[1], kp2[0], kp2[1]], dtype=np.float64)
                leg_kd = np.array([kd2[0], kd2[1], kd2[0], kd2[1]], dtype=np.float64)
            elif "yaml_pd" in dc:
                yp = dc["yaml_pd"]
                leg_kp = np.array([yp["hip_kp"], yp["knee_kp"], yp["hip_kp"], yp["knee_kp"]], dtype=np.float64)
                leg_kd = np.array([yp["hip_kd"], yp["knee_kd"], yp["hip_kd"], yp["knee_kd"]], dtype=np.float64)
            else:
                leg_kp = np.array([65.0, 60.0, 65.0, 60.0], dtype=np.float64)
                leg_kd = np.array([2.2, 1.8, 2.2, 1.8], dtype=np.float64)

            return cls(
                policy_hz=float(dc.get("policy_hz", ort_meta.get("policy_hz", 50.0))),
                history_frames=int(obs.get("history_frames", 5)),
                frame_size=int(obs.get("frame_size", obs.get("frame_dim", len(scales)))),
                scales=scales,
                joint_select=list(obs.get("joint_select", POLICY_FROM_CONTROL)),
                leg_action_scale=float(dc.get("leg_action_scale", 0.5)),
                wheel_action_scale=float(dc.get("wheel_action_scale", 10.0)),
                wheel_target_limit=float(dc.get("wheel_target_limit_rad_s", 90.0)),
                leg_kp=leg_kp,
                leg_kd=leg_kd,
            )
        # Fallback to ONNX custom metadata
        return cls(
            policy_hz=float(ort_meta.get("policy_hz", 50.0)),
            history_frames=5,
            frame_size=len(default_scales),
            scales=default_scales,
            joint_select=list(POLICY_FROM_CONTROL),
            leg_action_scale=0.5,
            wheel_action_scale=10.0,
            wheel_target_limit=90.0,
            leg_kp=np.array([65.0, 60.0, 65.0, 60.0], dtype=np.float64),
            leg_kd=np.array([2.2, 1.8, 2.2, 1.8], dtype=np.float64),
        )


class V25PolicyRunner:
    """Runs V25 ONNX inference with exact 5-frame oldest-first history & RMCS scaling."""

    def __init__(self, onnx_path: str | Path, deployment_json: str | Path | None = None):
        self.onnx_path = Path(onnx_path).resolve(strict=True)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.in_name = self.session.get_inputs()[0].name
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        dep_path = Path(deployment_json).resolve() if deployment_json else None
        self.contract = V25Contract.load(self.onnx_path, dep_path, meta)
        self.history: deque[np.ndarray] = deque(maxlen=self.contract.history_frames)
        self.prev_raw_ctrl = np.zeros(6, dtype=np.float64)

    def reset(self) -> None:
        self.history.clear()
        self.prev_raw_ctrl.fill(0.0)

    def build_frame(
        self,
        *,
        vx: float,
        wz: float,
        height_cmd: float,
        gyro_b: np.ndarray,
        gravity_b: np.ndarray,
        q_ctrl: np.ndarray,
        dq_ctrl: np.ndarray,
        jump_active: bool = False,
        jump_apex: float = 0.46,
        jump_elapsed: float = 0.0,
    ) -> np.ndarray:
        frame = np.zeros(self.contract.frame_size, dtype=np.float32)
        frame[0] = float(vx)
        frame[1] = 0.0
        frame[2] = float(wz)
        frame[3] = float(np.clip(height_cmd, 0.0, 1.0))
        frame[4:7] = np.clip(gyro_b, -100.0, 100.0)
        frame[7:10] = gravity_b

        pos_ctrl = np.zeros(6, dtype=np.float64)
        pos_ctrl[:4] = _wrap_pi(q_ctrl[:4] - POLICY_REFERENCE_LEGS)
        sel = self.contract.joint_select
        frame[10:16] = pos_ctrl[sel]
        frame[16:22] = np.clip(dq_ctrl[sel], -200.0, 200.0)
        frame[22:28] = self.prev_raw_ctrl[sel]
        if jump_active:
            frame[28] = 0.0
            frame[32] = 1.0
            frame[33] = float(jump_apex)
            frame[34] = float(np.clip(jump_elapsed, 0.0, 5.0))
        else:
            frame[28] = 1.0  # ordinary non-jump mode
        frame *= self.contract.scales
        return np.clip(frame, -100.0, 100.0).astype(np.float32)

    def step(
        self,
        *,
        vx: float,
        wz: float,
        height_cmd: float,
        gyro_b: np.ndarray,
        gravity_b: np.ndarray,
        q_ctrl: np.ndarray,
        dq_ctrl: np.ndarray,
        jump_active: bool = False,
        jump_apex: float = 0.46,
        jump_elapsed: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        frame = self.build_frame(
            vx=vx,
            wz=wz,
            height_cmd=height_cmd,
            gyro_b=gyro_b,
            gravity_b=gravity_b,
            q_ctrl=q_ctrl,
            dq_ctrl=dq_ctrl,
            jump_active=jump_active,
            jump_apex=jump_apex,
            jump_elapsed=jump_elapsed,
        )
        if not self.history:
            for _ in range(self.contract.history_frames):
                self.history.append(frame.copy())
        else:
            self.history.append(frame)

        obs = np.concatenate(list(self.history), axis=0).reshape(1, -1).astype(np.float32)
        raw_pol = self.session.run(None, {self.in_name: obs})[0][0].astype(np.float64)

        ctrl_from_policy = np.argsort(self.contract.joint_select)
        raw_ctrl = raw_pol[ctrl_from_policy]
        # Wheel clip in RMCS YAML: scale=10.0, clip=[-90, 90] -> raw clip [-9, 9]
        max_w_raw = self.contract.wheel_target_limit / max(self.contract.wheel_action_scale, 1e-6)
        raw_ctrl[4:] = np.clip(raw_ctrl[4:], -max_w_raw, max_w_raw)
        self.prev_raw_ctrl = raw_ctrl.copy()

        target_ctrl = np.zeros(6, dtype=np.float64)
        target_ctrl[:4] = POLICY_REFERENCE_LEGS + raw_ctrl[:4] * self.contract.leg_action_scale
        target_ctrl[4:] = np.clip(
            raw_ctrl[4:] * self.contract.wheel_action_scale,
            -self.contract.wheel_target_limit,
            self.contract.wheel_target_limit,
        )
        return target_ctrl, raw_ctrl


class RmcsRecoveryStateMachine:
    """Port of RMCS `JointReferenceRecoveryController` + `WheelLegController` handoff."""

    FOLD = np.array(
        [-0.25197165154877471, -0.11799796974413002, 0.25197032674734215, 0.11796511585937414],
        dtype=np.float64,
    )
    INSERTION_FOLD = np.array(
        [-0.14375041390283763, -0.22623551337777834, 0.14374835281990206, 0.22619916469284207],
        dtype=np.float64,
    )
    THRUST = np.array(
        [-0.74951799031281752, 0.37956728120704325, 0.74951877198684191, -0.37959303715815201],
        dtype=np.float64,
    )
    SUPPORT = np.array(
        [-0.40505537676965336, 0.057993679319272018, 0.40505537676965336, -0.058022700299903765],
        dtype=np.float64,
    )

    def __init__(self, dt: float = 0.005, leg_kp: np.ndarray | None = None, leg_kd: np.ndarray | None = None):
        self.dt = float(dt)
        self.leg_kp = leg_kp if leg_kp is not None else np.array([65.0, 60.0, 65.0, 60.0])
        self.leg_kd = leg_kd if leg_kd is not None else np.array([2.2, 1.8, 2.2, 1.8])
        self.phase = "RL"
        self.phase_time = 0.0
        self.total_time = 0.0
        self.target_legs = POLICY_REFERENCE_LEGS.copy()
        self.ready_ticks = 0

    def reset(self, q_ctrl: np.ndarray, active: bool) -> None:
        self.phase = "FOLD" if active else "RL"
        self.phase_time = 0.0
        self.total_time = 0.0
        self.target_legs = q_ctrl[:4].copy()
        self.ready_ticks = 0

    @staticmethod
    def capture_blockers(
        q_ctrl: np.ndarray,
        dq_ctrl: np.ndarray,
        gravity_b: np.ndarray,
        gyro_b: np.ndarray,
        reference: np.ndarray,
    ) -> int:
        blockers = 0
        if -gravity_b[2] < math.cos(math.pi / 6.0):
            blockers |= 1 << 1  # tilt
        upright = -gravity_b[2] >= math.cos(0.2)
        if np.linalg.norm(gyro_b) > (2.0 if upright else 1.0):
            blockers |= 1 << 2  # gyro
        if np.max(np.abs(dq_ctrl[:4])) > 4.0:
            blockers |= 1 << 3  # leg_velocity
        if np.max(np.abs(dq_ctrl[4:])) > 20.0:
            blockers |= 1 << 4  # wheel_velocity
        if np.max(np.abs(_wrap_pi(reference - q_ctrl[:4]))) > 0.45:
            blockers |= 1 << 5  # reference
        for side in range(2):
            hip = 2 * side
            sign = 1.0 if side == 0 else -1.0
            rel = sign * (q_ctrl[hip + 1] - q_ctrl[hip])
            if rel < MECHANICAL_BOUNDS[side, 0] or rel > MECHANICAL_BOUNDS[side, 1]:
                blockers |= 1 << 6  # hinge
        return blockers

    def _paired_goal(self, goal: np.ndarray, q_legs: np.ndarray) -> np.ndarray:
        out = goal.copy()
        for side in range(2):
            h = 2 * side
            turns = round((q_legs[h] - out[h]) / (2.0 * math.pi))
            out[h : h + 2] += turns * (2.0 * math.pi)
        return out

    def _slew_toward(self, goal: np.ndarray, q_legs: np.ndarray, speed: float) -> float:
        paired = self._paired_goal(goal, self.target_legs)
        diff = paired - self.target_legs
        step = speed * self.dt
        self.target_legs = self.target_legs + np.clip(diff, -step, step)
        return float(np.max(np.abs(diff)))

    def step(
        self,
        q_ctrl: np.ndarray,
        dq_ctrl: np.ndarray,
        gravity_b: np.ndarray,
        gyro_b: np.ndarray,
        height_m: float,
    ) -> tuple[str, np.ndarray]:
        """Returns (phase, target_ctrl_6)."""
        if self.phase == "RL":
            return "RL", np.zeros(6, dtype=np.float64)

        self.phase_time += self.dt
        self.total_time += self.dt
        tilt = math.acos(float(np.clip(-gravity_b[2], -1.0, 1.0)))

        if self.phase == "FOLD":
            err = self._slew_toward(self.FOLD, q_ctrl[:4], speed=4.0)
            if err < 0.08 or self.phase_time > 1.2:
                if abs(gravity_b[1]) > 0.65:
                    self.phase = "SIDE"
                elif gravity_b[2] > 0.2:
                    self.phase = "ORBIT"
                else:
                    self.phase = "THRUST"
                self.phase_time = 0.0
        elif self.phase == "SIDE":
            side_sign = 1.0 if gravity_b[1] > 0.0 else -1.0
            goal = self.INSERTION_FOLD.copy()
            goal[0:2] += side_sign * 0.9
            goal[2:4] -= side_sign * 0.9
            self._slew_toward(goal, q_ctrl[:4], speed=4.0)
            if abs(gravity_b[1]) < 0.45 or self.phase_time > 1.5:
                self.phase = "FOLD"
                self.phase_time = 0.0
        elif self.phase == "ORBIT":
            dir_s = 1.0 if gravity_b[0] >= 0.0 else -1.0
            self.target_legs[0:2] += dir_s * 4.0 * self.dt
            self.target_legs[2:4] -= dir_s * 4.0 * self.dt
            if gravity_b[2] < -0.35 or self.phase_time > 2.0:
                self.phase = "THRUST"
                self.phase_time = 0.0
        elif self.phase == "THRUST":
            pitch = math.atan2(float(gravity_b[0]), float(-gravity_b[2]))
            axes = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)
            goal = self.SUPPORT - pitch * axes
            err = self._slew_toward(goal, q_ctrl[:4], speed=4.0)
            if tilt < math.radians(25.0) or (tilt < math.radians(35.0) and err < 0.25) or self.phase_time > 2.0:
                self.phase = "CAPTURE"
                self.phase_time = 0.0
        elif self.phase == "CAPTURE":
            pitch = math.atan2(float(gravity_b[0]), float(-gravity_b[2]))
            axes = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)
            goal = POLICY_REFERENCE_LEGS - 0.5 * pitch * axes
            self._slew_toward(goal, q_ctrl[:4], speed=3.0)
            if (tilt < math.radians(30.0) and 0.18 <= height_m <= 0.42) or self.phase_time > 2.5:
                self.phase = "RL"
                return "RL", np.zeros(6, dtype=np.float64)

        if self.total_time > 8.0:
            self.phase = "RL"
            return "RL", np.zeros(6, dtype=np.float64)

        # Wheel pitch-stabilization during recovery
        pitch_err = math.atan2(float(gravity_b[0]), float(-gravity_b[2]))
        wheel_cmd = float(np.clip(16.0 * pitch_err + 2.5 * gyro_b[1], -30.0, 30.0))
        target_ctrl = np.zeros(6, dtype=np.float64)
        target_ctrl[:4] = self.target_legs
        target_ctrl[4] = wheel_cmd
        target_ctrl[5] = -wheel_cmd
        return self.phase, target_ctrl
