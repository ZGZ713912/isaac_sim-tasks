#!/usr/bin/env python3
"""1.0x real-time keyboard teleop for V25 ONNX in MuJoCo (hold-to-move WASD + HUD)."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import glfw
import mujoco
import numpy as np

from wheeled_sim2sim.broadcaster import FoxgloveBroadcaster, Ros2ValueBroadcaster
from wheeled_sim2sim.runner import (
    DEFAULT_DEPLOYMENT_JSON,
    DEFAULT_ONNX,
    DEFAULT_USD,
    MuJoCoV25Env,
    SimConfig,
)
from wheeled_sim2sim.v25_policy_rmcs import ACTIVE_TO_CONTROL


def _slew(val: float, target: float, rate: float, dt: float) -> float:
    diff = target - val
    step = rate * dt
    if abs(diff) <= step:
        return target
    return val + math.copysign(step, diff)


def run_glfw_teleop(
    env: MuJoCoV25Env,
    vx_max: float,
    wz_max: float,
    spin_rad_s: float,
    jump_apex: float,
    jump_duration: float,
    foxglove: FoxgloveBroadcaster | None = None,
    ros2_pub: Ros2ValueBroadcaster | None = None,
) -> None:
    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW")
    win = glfw.create_window(1280, 800, "MuJoCo V25 Sim2Sim (1.0x Real-Time Teleop)", None, None)
    if not win:
        glfw.terminate()
        raise RuntimeError("Failed to create GLFW window")
    glfw.make_context_current(win)
    glfw.swap_interval(0)

    cam = mujoco.MjvCamera()
    opt = mujoco.MjvOption()
    scene = mujoco.MjvScene(env.model, maxgeom=10000)
    context = mujoco.MjrContext(env.model, mujoco.mjtFontScale.mjFONTSCALE_150)
    mujoco.mjv_defaultCamera(cam)
    mujoco.mjv_defaultOption(opt)
    cam.distance = 1.6
    cam.elevation = -20.0
    cam.azimuth = 135.0

    state = {
        "vx": 0.0,
        "wz": 0.0,
        "height": 0.305,
        "spin_mode": "NORMAL",  # NORMAL | SPIN_L | SPIN_R
        "jump_active": False,
        "jump_elapsed": 0.0,
        "paused": False,
        "mouse_btn": None,
        "last_xy": (0.0, 0.0),
    }

    def key_cb(_w, key, _scancode, action, _mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_SPACE:
            # Space = trigger jump
            if not state["jump_active"]:
                state["jump_active"] = True
                state["jump_elapsed"] = 0.0
        elif key == glfw.KEY_Z:
            # Z = toggle CCW (left) spin
            state["spin_mode"] = "NORMAL" if state["spin_mode"] == "SPIN_L" else "SPIN_L"
        elif key == glfw.KEY_C:
            # C = toggle CW (right) spin
            state["spin_mode"] = "NORMAL" if state["spin_mode"] == "SPIN_R" else "SPIN_R"
        elif key == glfw.KEY_X:
            # X = switch back to normal mode (cancel spin/jump, zero velocity)
            state["spin_mode"] = "NORMAL"
            state["jump_active"] = False
            state["jump_elapsed"] = 0.0
            state["vx"] = 0.0
            state["wz"] = 0.0
        elif key == glfw.KEY_V:
            state["vx"] = 0.0
            state["wz"] = 0.0
            state["spin_mode"] = "NORMAL"
        elif key == glfw.KEY_P:
            state["paused"] = not state["paused"]
        elif key == glfw.KEY_R:
            env.reset("standing")
            state["vx"] = 0.0
            state["wz"] = 0.0
            state["height"] = 0.305
            state["spin_mode"] = "NORMAL"
            state["jump_active"] = False
            state["jump_elapsed"] = 0.0
        elif key == glfw.KEY_T:
            env.reset("belly_down")
            state["vx"] = 0.0
            state["wz"] = 0.0
            state["spin_mode"] = "NORMAL"
            state["jump_active"] = False
            state["jump_elapsed"] = 0.0
        elif key == glfw.KEY_F:
            ang = float(np.random.uniform(0.0, 2.0 * math.pi))
            env.data.qvel[0] += 0.35 * math.cos(ang)
            env.data.qvel[1] += 0.35 * math.sin(ang)

    def mouse_btn_cb(w, button, action, _mods):
        state["mouse_btn"] = button if action == glfw.PRESS else None
        state["last_xy"] = glfw.get_cursor_pos(w)

    def cursor_cb(w, xpos, ypos):
        if state["mouse_btn"] is None:
            return
        lx, ly = state["last_xy"]
        dx, dy = xpos - lx, ypos - ly
        state["last_xy"] = (xpos, ypos)
        ww, wh = glfw.get_window_size(w)
        if wh <= 0:
            return
        action = (
            mujoco.mjtMouse.mjMOUSE_ROTATE_V
            if state["mouse_btn"] == glfw.MOUSE_BUTTON_LEFT
            else mujoco.mjtMouse.mjMOUSE_MOVE_V
        )
        mujoco.mjv_moveCamera(env.model, action, dx / wh, dy / wh, scene, cam)

    def scroll_cb(_w, _xoff, yoff):
        mujoco.mjv_moveCamera(env.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * yoff, scene, cam)

    glfw.set_key_callback(win, key_cb)
    glfw.set_mouse_button_callback(win, mouse_btn_cb)
    glfw.set_cursor_pos_callback(win, cursor_cb)
    glfw.set_scroll_callback(win, scroll_cb)

    t_next = time.monotonic()
    rtf_wall_t0 = t_next
    rtf_sim_t0 = env.sim_time
    rtf_display = 1.0
    info = {
        "t": 0.0,
        "phase": env.recovery.phase,
        "height_m": 0.32,
        "vx_m_s": 0.0,
        "wz_rad_s": 0.0,
        "tilt_deg": 0.0,
        "eq_viol_m": 0.0,
        "tau_peak_nm": 0.0,
    }

    try:
        while not glfw.window_should_close(win):
            glfw.poll_events()

            if not state["paused"]:
                # Hold-to-move keyboard polling (smooth ramp + release return to 0)
                fwd = (1.0 if glfw.get_key(win, glfw.KEY_W) == glfw.PRESS else 0.0) - (
                    1.0 if glfw.get_key(win, glfw.KEY_S) == glfw.PRESS else 0.0
                )
                yaw = (1.0 if glfw.get_key(win, glfw.KEY_A) == glfw.PRESS else 0.0) - (
                    1.0 if glfw.get_key(win, glfw.KEY_D) == glfw.PRESS else 0.0
                )
                dh = (1.0 if glfw.get_key(win, glfw.KEY_Q) == glfw.PRESS else 0.0) - (
                    1.0 if glfw.get_key(win, glfw.KEY_E) == glfw.PRESS else 0.0
                )
                state["vx"] = _slew(state["vx"], fwd * vx_max, 3.5, env.policy_dt)
                if state["spin_mode"] == "SPIN_L":
                    state["wz"] = _slew(state["wz"], +spin_rad_s, 12.0, env.policy_dt)
                elif state["spin_mode"] == "SPIN_R":
                    state["wz"] = _slew(state["wz"], -spin_rad_s, 12.0, env.policy_dt)
                else:
                    state["wz"] = _slew(state["wz"], yaw * wz_max, 5.0, env.policy_dt)
                state["height"] = float(np.clip(state["height"] + dh * 0.25 * env.policy_dt, 0.23, 0.42))

                if state["jump_active"]:
                    state["jump_elapsed"] += env.policy_dt
                    if state["jump_elapsed"] >= jump_duration:
                        state["jump_active"] = False
                        state["jump_elapsed"] = 0.0

                info = env.step_policy_tick(
                    state["vx"],
                    state["wz"],
                    state["height"],
                    jump_active=state["jump_active"],
                    jump_apex=jump_apex,
                    jump_elapsed=state["jump_elapsed"],
                )
                if foxglove is not None or ros2_pub is not None:
                    q_c, dq_c = env.read_ctrl_state()
                    tau_c = env.motor_torques_active[ACTIVE_TO_CONTROL]
                    chassis_msg = {
                        "t": float(info["t"]),
                        "height_m": float(info["height_m"]),
                        "height_cmd": float(info["height_cmd"]),
                        "vx_m_s": float(info["vx_m_s"]),
                        "vx_cmd": float(info["vx_cmd"]),
                        "wz_rad_s": float(info["wz_rad_s"]),
                        "wz_cmd": float(info["wz_cmd"]),
                        "tilt_deg": float(info["tilt_deg"]),
                        "eq_viol_m": float(info["eq_viol_m"]),
                        "torque_peak_nm": float(info["tau_peak_nm"]),
                    }
                    joints_msg = {
                        "L_hip_q": float(q_c[0]),
                        "L_knee_q": float(q_c[1]),
                        "R_hip_q": float(q_c[2]),
                        "R_knee_q": float(q_c[3]),
                        "L_wheel_dq": float(dq_c[4]),
                        "R_wheel_dq": float(dq_c[5]),
                        "L_hip_torque": float(tau_c[0]),
                        "L_knee_torque": float(tau_c[1]),
                        "R_hip_torque": float(tau_c[2]),
                        "R_knee_torque": float(tau_c[3]),
                        "L_wheel_torque": float(tau_c[4]),
                        "R_wheel_torque": float(tau_c[5]),
                    }
                    targets_msg = {
                        "L_hip_target": float(env.target_ctrl[0]),
                        "L_knee_target": float(env.target_ctrl[1]),
                        "R_hip_target": float(env.target_ctrl[2]),
                        "R_knee_target": float(env.target_ctrl[3]),
                        "L_wheel_target": float(env.target_ctrl[4]),
                        "R_wheel_target": float(env.target_ctrl[5]),
                    }
                    if foxglove is not None:
                        foxglove.publish(1, chassis_msg)
                        foxglove.publish(2, joints_msg)
                        foxglove.publish(3, targets_msg)
                    if ros2_pub is not None:
                        ros2_pub.publish_dict({**chassis_msg, **joints_msg, **targets_msg})

                # Strict 1.0x real-time monotonic wall-clock pacer
                t_next += env.policy_dt
                now = time.monotonic()
                if t_next > now:
                    time.sleep(t_next - now)
                elif now - t_next > 0.2:
                    t_next = now

                if now - rtf_wall_t0 >= 0.5:
                    rtf_display = (env.sim_time - rtf_sim_t0) / max(1e-6, now - rtf_wall_t0)
                    rtf_wall_t0 = now
                    rtf_sim_t0 = env.sim_time
            else:
                t_next = time.monotonic()

            cam.lookat[0] = env.data.qpos[0]
            cam.lookat[1] = env.data.qpos[1]
            cam.lookat[2] = max(0.15, float(env.data.qpos[2]))

            fb_w, fb_h = glfw.get_framebuffer_size(win)
            vp = mujoco.MjrRect(0, 0, fb_w, fb_h)
            mujoco.mjv_updateScene(env.model, env.data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
            mujoco.mjr_render(vp, scene, context)

            jump_str = f"JUMP({state['jump_elapsed']:.2f}s)" if state["jump_active"] else "IDLE"
            left_txt = (
                f"RTF: {rtf_display:.2f}x  |  Phase: {info['phase']}  |  Mode: {state['spin_mode']}  |  Jump: {jump_str}\n"
                f"vx: {info['vx_m_s']:+.2f} / {state['vx']:+.2f} m/s\n"
                f"wz: {info['wz_rad_s']:+.2f} / {state['wz']:+.2f} rad/s\n"
                f"h : {info['height_m']:.3f} / {state['height']:.3f} m"
            )
            right_txt = (
                f"Form: {env.cfg.formulation} ({env.cfg.control_hz}Hz/{env.cfg.physics_hz}Hz)\n"
                f"Tilt: {info['tilt_deg']:.1f} deg | EqViol: {info['eq_viol_m']:.2e} m\n"
                f"Keys: WASD move | Q/E h | Space JUMP | Z/C spin L/R | X normal | V stop | F push | R/T reset | P pause"
            )
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, vp, left_txt, "", context)
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, vp, right_txt, "", context)
            glfw.swap_buffers(win)
    finally:
        glfw.terminate()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--usd", type=Path, default=DEFAULT_USD)
    p.add_argument("--identified-dir", type=Path, default=None)
    p.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    p.add_argument("--deployment-json", type=Path, default=None, help="Optional; auto-matched from --onnx stem if omitted")
    p.add_argument("--formulation", choices=("connect6", "tendon4"), default="connect6")
    p.add_argument("--physics-hz", type=int, default=2000)
    p.add_argument("--control-hz", type=int, choices=(200, 1000), default=200)
    p.add_argument("--scene", choices=("arena", "flat"), default="arena")
    p.add_argument("--spawn", choices=("standing", "belly_down", "left", "right", "inverted"), default="standing")
    p.add_argument("--vx-max", type=float, default=2.5)
    p.add_argument("--wz-max", type=float, default=2.5)
    p.add_argument("--spin-rpm", type=float, default=100.0, help="Spin yaw rate in RPM for Z/C keys")
    p.add_argument("--jump-apex", type=float, default=0.46, help="Jump apex height in meters for Space key")
    p.add_argument("--jump-duration", type=float, default=3.7, help="Jump request window duration in seconds")
    p.add_argument("--foxglove", action=argparse.BooleanOptionalAction, default=True, help="Start Foxglove WebSocket server")
    p.add_argument("--foxglove-port", type=int, default=8765)
    p.add_argument("--ros2", action="store_true", help="Also publish ROS2 std_msgs/Float64 topics (requires rclpy)")
    p.add_argument("--gimbal-disturbance", action="store_true")
    p.add_argument("--native-viewer", action="store_true", help="Use mujoco.viewer.launch_passive instead of GLFW HUD")
    p.add_argument("--headless-smoke", type=float, default=None, help="Run N seconds at 1.0x real-time without GUI")
    args = p.parse_args()

    dep_json = args.deployment_json
    if dep_json is None:
        sib = args.onnx.with_suffix(".deployment.json")
        rmcs_rec = ROOT.parent / "RMCS/rmcs_ws/src/rmcs_rl/model_receipts/wheel_leg" / f"{args.onnx.stem}.deployment.json"
        if sib.is_file():
            dep_json = sib
        elif rmcs_rec.is_file():
            dep_json = rmcs_rec
        elif args.onnx == DEFAULT_ONNX:
            dep_json = DEFAULT_DEPLOYMENT_JSON

    cfg = SimConfig(
        usd_path=args.usd,
        identified_dir=args.identified_dir,
        onnx_path=args.onnx,
        deployment_json=dep_json,
        formulation=args.formulation,
        physics_hz=args.physics_hz,
        control_hz=args.control_hz,
        scene=args.scene,
        spawn=args.spawn,
        gimbal_disturbance=args.gimbal_disturbance,
    )
    env = MuJoCoV25Env(cfg)
    env.reset()

    if args.headless_smoke is not None:
        t0 = time.monotonic()
        t_next = t0
        ticks = int(round(args.headless_smoke / env.policy_dt))
        for _ in range(ticks):
            env.step_policy_tick(0.0, 0.0, 0.305)
            t_next += env.policy_dt
            s = t_next - time.monotonic()
            if s > 0:
                time.sleep(s)
        wall = time.monotonic() - t0
        rtf = env.sim_time / max(1e-6, wall)
        print(f"[teleop smoke] sim={env.sim_time:.2f}s wall={wall:.2f}s RTF={rtf:.3f}x")
        return

    if args.native_viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(env.model, env.data)
        t_next = time.monotonic()
        try:
            while viewer.is_running():
                env.step_policy_tick(0.0, 0.0, 0.305)
                viewer.sync()
                t_next += env.policy_dt
                s = t_next - time.monotonic()
                if s > 0:
                    time.sleep(s)
        finally:
            viewer.close()
        return

    foxglove = None
    if args.foxglove and args.headless_smoke is None:
        foxglove = FoxgloveBroadcaster(port=args.foxglove_port)
        foxglove.start()
        print(f"[foxglove] WebSocket listening at ws://localhost:{args.foxglove_port} (topics: /mujoco/chassis, /mujoco/joints, /mujoco/targets)")

    ros2_pub = None
    if args.ros2:
        ros2_pub = Ros2ValueBroadcaster()
        print("[ros2] Publishing std_msgs/Float64 topics under /mujoco/*")

    try:
        run_glfw_teleop(
            env,
            args.vx_max,
            args.wz_max,
            args.spin_rpm * math.tau / 60.0,
            args.jump_apex,
            args.jump_duration,
            foxglove=foxglove,
            ros2_pub=ros2_pub,
        )
    finally:
        if foxglove is not None:
            foxglove.close()
        if ros2_pub is not None:
            ros2_pub.close()


if __name__ == "__main__":
    main()
