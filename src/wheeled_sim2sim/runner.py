"""Core MuJoCo simulation runner for V25 ONNX sim2sim cross-validation."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

from .identified_plant import IdentifiedPlant, resolve_identified_paths
from .usd_to_mjcf import convert_usd_to_mjcf
from .v25_policy_rmcs import (
    ACTIVE_TO_CONTROL,
    CONTROL_JOINTS,
    CONTROL_TO_ACTIVE,
    RmcsRecoveryStateMachine,
    V25PolicyRunner,
    pd_and_limit_torque,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ONNX = Path("/home/noir/Documents/workspace/RMCS/rmcs_ws/src/rmcs_rl/models/wheel_leg/V25_coupled_real2sim_20000.onnx")
DEFAULT_DEPLOYMENT_JSON = Path("/home/noir/Documents/workspace/RMCS/rmcs_ws/src/rmcs_rl/model_receipts/wheel_leg/V25_coupled_real2sim_20000.deployment.json")
DEFAULT_USD = ROOT / "model/wheel_leg_v2.0.2/friction_v1/isaac/robot.usda"


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def spawn_quat_for_pose(pose: str) -> tuple[float, tuple[float, float, float, float]]:
    if pose == "standing":
        return 0.32, (1.0, 0.0, 0.0, 0.0)
    if pose == "belly_down":
        # Pitch forward 80 deg, drop cleanly from 0.36 m without ground penetration
        a = math.radians(80.0) * 0.5
        return 0.36, (math.cos(a), 0.0, math.sin(a), 0.0)
    if pose == "left":
        a = math.radians(90.0) * 0.5
        return 0.36, (math.cos(a), math.sin(a), 0.0, 0.0)
    if pose == "right":
        a = math.radians(-90.0) * 0.5
        return 0.36, (math.cos(a), math.sin(a), 0.0, 0.0)
    if pose == "inverted":
        return 0.36, (0.0, 1.0, 0.0, 0.0)
    raise ValueError(f"Unknown spawn pose: {pose}")


@dataclass
class SimConfig:
    usd_path: Path = DEFAULT_USD
    identified_dir: Path | None = None
    onnx_path: Path = DEFAULT_ONNX
    deployment_json: Path | None = DEFAULT_DEPLOYMENT_JSON
    formulation: str = "connect6"
    physics_hz: int = 2000
    control_hz: int = 200
    solref: str = "0.002 1"
    solimp: str = "0.95 0.99 0.001"
    ground_friction: str = "0.4 0.005 0.0001"
    scene: str = "flat"
    spawn: str = "standing"
    gimbal_disturbance: bool = False
    enable_wheel_response: bool = True
    enable_leg_friction: bool = True
    wheel_model: Path | None = None
    gas_spring_model: Path | None = None
    leg_friction: Path | None = None
    seed: int = 106


@dataclass
class SimSummary:
    seconds: float
    steps: int
    formulation: str
    usd_path: str
    control_hz: int
    physics_hz: int
    survived: bool
    fell_at_s: float | None
    recovered_at_s: float | None
    mean_height_m: float
    min_height_m: float
    vx_mae_m_s: float
    wz_mae_rad_s: float
    max_tilt_deg: float
    max_eq_viol_m: float
    mean_eq_viol_m: float
    trajectory: list[dict] = field(default_factory=list)


class MuJoCoV25Env:
    """Single-robot MuJoCo closed-chain environment with V25 ONNX + RMCS recovery."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.build = convert_usd_to_mjcf(
            cfg.usd_path,
            formulation=cfg.formulation,
            solref=cfg.solref,
            solimp=cfg.solimp,
            ground_friction=cfg.ground_friction,
            scene=cfg.scene,
        )
        self.model = mujoco.MjModel.from_xml_path(str(self.build.xml_path))
        self.model.opt.timestep = 1.0 / float(cfg.physics_hz)
        self.data = mujoco.MjData(self.model)

        self.paths = resolve_identified_paths(
            cfg.identified_dir,
            cfg.usd_path,
            wheel_model=cfg.wheel_model,
            gas_spring_model=cfg.gas_spring_model,
            leg_friction=cfg.leg_friction,
        )
        self.control_dt = 1.0 / float(cfg.control_hz)
        self.physics_per_control = max(1, round(cfg.physics_hz / cfg.control_hz))
        self.plant = IdentifiedPlant(
            self.model,
            formulation=cfg.formulation,
            spring_free_length_m=self.build.spring_free_length_m,
            paths=self.paths,
            control_dt=self.control_dt,
            seed=cfg.seed,
            gimbal_disturbance=cfg.gimbal_disturbance,
            enable_wheel_response=cfg.enable_wheel_response,
            enable_leg_friction=cfg.enable_leg_friction,
        )
        self.policy = V25PolicyRunner(cfg.onnx_path, cfg.deployment_json)
        self.policy_dt = 1.0 / float(self.policy.contract.policy_hz)
        self.control_per_policy = max(1, round(self.policy_dt / self.control_dt))

        self.recovery = RmcsRecoveryStateMachine(
            dt=self.control_dt,
            leg_kp=self.policy.contract.leg_kp,
            leg_kd=self.policy.contract.leg_kd,
        )

        manifest = json.loads(self.paths.manifest.read_text()) if self.paths.manifest else {}
        self.nominal_q = manifest.get("nominal_joint_pos", {})
        self.nominal_h = float(manifest.get("nominal_base_height_m", 0.32))

        self.jnames = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(self.model.njnt)]
        self.jadr = {n: int(self.model.jnt_qposadr[i]) for i, n in enumerate(self.jnames) if n}
        self.dadr = {n: int(self.model.jnt_dofadr[i]) for i, n in enumerate(self.jnames) if n}

        self.target_ctrl = np.zeros(6, dtype=np.float64)
        self.motor_torques_active = np.zeros(6, dtype=np.float64)
        self.sim_time = 0.0
        self.control_tick = 0
        self.recovered_at_s: float | None = None

    def reset(self, spawn: str | None = None) -> None:
        pose = spawn or self.cfg.spawn
        mujoco.mj_resetData(self.model, self.data)
        h_nom, quat = spawn_quat_for_pose(pose)
        self.data.qpos[0:2] = (0.0, 0.0)
        self.data.qpos[2] = self.nominal_h if pose == "standing" else h_nom
        self.data.qpos[3:7] = quat
        for jname, val in self.nominal_q.items():
            if jname in self.jadr:
                self.data.qpos[self.jadr[jname]] = float(val)
        mujoco.mj_forward(self.model, self.data)

        self.plant.reset()
        self.policy.reset()
        q_ctrl, _ = self.read_ctrl_state()
        is_fallen = pose != "standing"
        self.recovery.reset(q_ctrl, active=is_fallen)
        self.target_ctrl[:4] = q_ctrl[:4]
        self.target_ctrl[4:] = 0.0
        self.motor_torques_active.fill(0.0)
        self.sim_time = 0.0
        self.control_tick = 0
        self.recovered_at_s = None if is_fallen else 0.0

        # Let fallen pose settle briefly on ground before recovery starts
        if is_fallen:
            for _ in range(int(0.5 / self.model.opt.timestep)):
                self.plant.apply_physics_step(self.data, np.zeros(6))
                mujoco.mj_step(self.model, self.data)
            q_ctrl, _ = self.read_ctrl_state()
            self.recovery.reset(q_ctrl, active=True)

    def read_ctrl_state(self) -> tuple[np.ndarray, np.ndarray]:
        q = np.array([self.data.qpos[self.jadr[n]] for n in CONTROL_JOINTS], dtype=np.float64)
        dq = np.array([self.data.qvel[self.dadr[n]] for n in CONTROL_JOINTS], dtype=np.float64)
        return q, dq

    def read_imu(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        R = quat_to_rot(self.data.qpos[3:7])
        gravity_b = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        gyro_b = self.data.qvel[3:6].copy()
        vel_b = R.T @ self.data.qvel[0:3]
        height = float(self.data.qpos[2])
        return gyro_b, gravity_b, vel_b, height

    def eq_violation_m(self) -> float:
        if self.model.neq <= 0:
            return 0.0
        return float(np.max(np.abs(self.data.efc_pos[: self.model.neq * 3])))

    def step_policy_tick(
        self,
        vx_cmd: float,
        wz_cmd: float,
        height_cmd: float,
        *,
        jump_active: bool = False,
        jump_apex: float = 0.46,
        jump_elapsed: float = 0.0,
    ) -> dict:
        """Advance one policy period (20 ms for 50 Hz) = N control ticks x M physics substeps."""
        for _ in range(self.control_per_policy):
            q_ctrl, dq_ctrl = self.read_ctrl_state()
            gyro_b, gravity_b, vel_b, height = self.read_imu()

            if self.recovery.phase != "RL":
                phase, rec_target = self.recovery.step(q_ctrl, dq_ctrl, gravity_b, gyro_b, height)
                if phase == "RL":
                    self.recovered_at_s = self.sim_time
                    self.policy.reset()
                    self.target_ctrl, _ = self.policy.step(
                        vx=vx_cmd,
                        wz=wz_cmd,
                        height_cmd=height_cmd,
                        gyro_b=gyro_b,
                        gravity_b=gravity_b,
                        q_ctrl=q_ctrl,
                        dq_ctrl=dq_ctrl,
                        jump_active=jump_active,
                        jump_apex=jump_apex,
                        jump_elapsed=jump_elapsed,
                    )
                else:
                    self.target_ctrl = rec_target
            elif self.control_tick % self.control_per_policy == 0:
                self.target_ctrl, _ = self.policy.step(
                    vx=vx_cmd,
                    wz=wz_cmd,
                    height_cmd=height_cmd,
                    gyro_b=gyro_b,
                    gravity_b=gravity_b,
                    q_ctrl=q_ctrl,
                    dq_ctrl=dq_ctrl,
                    jump_active=jump_active,
                    jump_apex=jump_apex,
                    jump_elapsed=jump_elapsed,
                )

            tau_ctrl = pd_and_limit_torque(
                self.target_ctrl,
                q_ctrl,
                dq_ctrl,
                self.policy.contract.leg_kp,
                self.policy.contract.leg_kd,
            )
            tau_active_req = tau_ctrl[CONTROL_TO_ACTIVE]
            self.motor_torques_active = self.plant.step_control_rate(self.data, tau_active_req)

            for _ in range(self.physics_per_control):
                self.plant.apply_physics_step(self.data, self.motor_torques_active)
                mujoco.mj_step(self.model, self.data)
                self.sim_time += self.model.opt.timestep
            self.control_tick += 1

        gyro_b, gravity_b, vel_b, height = self.read_imu()
        tilt_deg = math.degrees(math.acos(float(np.clip(-gravity_b[2], -1.0, 1.0))))
        return {
            "t": self.sim_time,
            "phase": self.recovery.phase,
            "height_m": height,
            "vx_m_s": float(vel_b[0]),
            "wz_rad_s": float(gyro_b[2]),
            "vx_cmd": float(vx_cmd),
            "wz_cmd": float(wz_cmd),
            "height_cmd": float(height_cmd),
            "tilt_deg": tilt_deg,
            "eq_viol_m": self.eq_violation_m(),
            "tau_peak_nm": float(np.max(np.abs(self.motor_torques_active))),
        }


def run_episode(
    cfg: SimConfig,
    *,
    seconds: float = 10.0,
    command_fn: Callable[[float], tuple[float, float, float]] | None = None,
    push_every_s: float | None = None,
    record_trajectory: bool = False,
) -> SimSummary:
    env = MuJoCoV25Env(cfg)
    env.reset()
    cmd_fn = command_fn or (lambda _t: (0.0, 0.0, 0.305))
    total_ticks = int(round(seconds / env.policy_dt))

    heights, vx_errs, wz_errs, tilts, eq_viols = [], [], [], [], []
    traj = []
    fell_at_s: float | None = None
    next_push = push_every_s if push_every_s else float("inf")

    for _ in range(total_ticks):
        vx_c, wz_c, h_c = cmd_fn(env.sim_time)
        if env.sim_time >= next_push:
            ang = float(np.random.uniform(0.0, 2.0 * math.pi))
            dv = float(np.random.uniform(0.25, 0.45))
            env.data.qvel[0] += dv * math.cos(ang)
            env.data.qvel[1] += dv * math.sin(ang)
            next_push += float(push_every_s)

        info = env.step_policy_tick(vx_c, wz_c, h_c)
        heights.append(info["height_m"])
        tilts.append(info["tilt_deg"])
        eq_viols.append(info["eq_viol_m"])
        if info["phase"] == "RL":
            vx_errs.append(abs(info["vx_m_s"] - vx_c))
            wz_errs.append(abs(info["wz_rad_s"] - wz_c))
            if fell_at_s is None and (info["height_m"] < 0.14 or info["tilt_deg"] > 65.0):
                fell_at_s = info["t"]
        if record_trajectory:
            traj.append(info)

    return SimSummary(
        seconds=seconds,
        steps=total_ticks,
        formulation=cfg.formulation,
        usd_path=str(cfg.usd_path),
        control_hz=cfg.control_hz,
        physics_hz=cfg.physics_hz,
        survived=fell_at_s is None and (env.recovery.phase == "RL"),
        fell_at_s=fell_at_s,
        recovered_at_s=env.recovered_at_s,
        mean_height_m=float(np.mean(heights)),
        min_height_m=float(np.min(heights)),
        vx_mae_m_s=float(np.mean(vx_errs)) if vx_errs else float("nan"),
        wz_mae_rad_s=float(np.mean(wz_errs)) if wz_errs else float("nan"),
        max_tilt_deg=float(np.max(tilts)),
        max_eq_viol_m=float(np.max(eq_viols)),
        mean_eq_viol_m=float(np.mean(eq_viols)),
        trajectory=traj,
    )
