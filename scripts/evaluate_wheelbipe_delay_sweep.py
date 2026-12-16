#!/usr/bin/env python3
"""Open-loop omega_x gain and closed-loop Isaac Sim delay-sweep acceptance test.

Evaluates a Wheelbipe 50 Hz policy (exported ONNX or RSL-RL ``.pt`` checkpoint) on:
1. Open-loop recursive ``9.5 Hz`` ``omega_x -> leg/wheel`` raw-action RMS-to-RMS gain
   at ``0.1 / 1.0 / 2.0 rad/s`` (matching the ``onnx_1217`` baseline metric where
   V23 ~ 0.097, V24 ~ 0.476, V25 ~ 0.578).
2. Closed-loop nominal standing (``0.305 m``, initial roll trigger, 200 Hz physics/PD,
   50 Hz policy, TGS 64/0) under extra ``cmd`` (action-to-PD), ``torque``
   (motor-effort-to-plant), ``imu`` (gyro + gravity observation), and combined
   (``all``) delays (default ``0, 10, 15, 20 ms``), with optional short 9.5 Hz
   ``omega_x`` pulse trigger (1.20-1.40 s).

Pass ``--open-loop-only`` to run the open-loop gain probe on CPU without Isaac Lab.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FRAME_DIM = 35
HISTORY_FRAMES = 5
GYRO_X_INDEX = 4
GYRO_X_SCALE = 0.5
PREV_ACTION_SLICE = slice(22, 28)
VALID_CHANNELS = ("cmd", "torque", "imu", "all")


def parse_delay_list(spec: str) -> list[int]:
    """Parse a comma-separated list of non-negative extra delays in ms (multiples of 5)."""
    values: list[int] = []
    for raw in spec.split(","):
        token = raw.strip()
        if not token:
            continue
        val = int(token)
        if val < 0:
            raise ValueError(f"Delay must be non-negative: {val}")
        values.append(val)
    if not values:
        raise ValueError("At least one extra delay value is required")
    return sorted(set(values))


def parse_channels(spec: str) -> list[str]:
    channels = [c.strip().lower() for c in spec.split(",") if c.strip()]
    if not channels or any(c not in VALID_CHANNELS for c in channels):
        raise ValueError(f"Channels must be drawn from {VALID_CHANNELS}, got {spec!r}")
    seen: list[str] = []
    for c in channels:
        if c not in seen:
            seen.append(c)
    return seen


def build_delay_cases(extra_delays_ms: list[int], channels: list[str]) -> list[dict]:
    """Build deduplicated (name, cmd_ms, torque_ms, imu_ms) delay sweep cases."""
    cases: list[dict] = []
    seen: set[tuple[int, int, int]] = set()
    for d in extra_delays_ms:
        if d == 0:
            key = (0, 0, 0)
            if key not in seen:
                seen.add(key)
                cases.append(dict(name="nominal_0ms", channel="nominal", extra_ms=0,
                                  cmd_ms=0, torque_ms=0, imu_ms=0))
            continue
        for ch in channels:
            cmd_ms = d if ch in ("cmd", "all") else 0
            torque_ms = d if ch in ("torque", "all") else 0
            imu_ms = d if ch in ("imu", "all") else 0
            key = (cmd_ms, torque_ms, imu_ms)
            if key in seen:
                continue
            seen.add(key)
            cases.append(dict(name=f"{ch}_{d}ms", channel=ch, extra_ms=d,
                              cmd_ms=cmd_ms, torque_ms=torque_ms, imu_ms=imu_ms))
    return cases


def hann_band_rms_and_peak(
    signal: np.ndarray,
    fs: float,
    band: tuple[float, float] = (8.0, 12.0),
) -> tuple[float, float]:
    """Return channel-mean band-limited RMS and peak frequency using a Hann window."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n = arr.shape[0]
    if n < 4:
        return 0.0, float("nan")
    centered = arr - arr.mean(axis=0, keepdims=True)
    window = np.hanning(n)
    w_energy = float(np.sum(window * window))
    if w_energy <= 0.0:
        return 0.0, float("nan")
    spec = np.fft.rfft(centered * window[:, None], axis=0)
    psd = (np.abs(spec) ** 2) / (n * w_energy)
    if n % 2 == 0:
        psd[1:-1] *= 2.0
    else:
        psd[1:] *= 2.0
    freqs = np.fft.rfftfreq(n, d=1.0 / float(fs))
    mask = (freqs >= float(band[0])) & (freqs <= float(band[1]))
    if not bool(mask.any()):
        return 0.0, float("nan")
    band_power = psd[mask].sum(axis=0)
    rms = float(np.sqrt(np.mean(band_power)))
    mean_psd = psd[mask].mean(axis=1)
    peak_hz = float(freqs[mask][int(np.argmax(mean_psd))]) if float(mean_psd.max()) > 0.0 else float("nan")
    return rms, peak_hz


def default_standing_base_frame(height_m: float = 0.305) -> np.ndarray:
    """Construct a synthetic nominal standing 35D policy frame (zero velocity, upright)."""
    frame = np.zeros(FRAME_DIM, dtype=np.float32)
    frame[3] = float(height_m) * 5.0
    frame[9] = -1.0
    frame[28] = 1.0
    return frame


def measure_open_loop_wx_gain(
    policy_fn,
    base_frame: np.ndarray,
    *,
    amplitudes: tuple[float, ...] = (0.1, 1.0, 2.0),
    freq_hz: float = 9.5,
    policy_hz: float = 50.0,
    warmup_steps: int = 100,
    drive_steps: int = 100,
    measure_steps: int = 100,
    gyro_x_scale: float = GYRO_X_SCALE,
    gyro_x_index: int = GYRO_X_INDEX,
) -> dict:
    """Measure recursive 9.5 Hz ``omega_x -> 4-leg / 2-wheel`` RMS-to-RMS gain.

    ``policy_fn`` accepts ``float32`` arrays of shape ``(B, 175)`` in newest-first
    frame order (slot 0 newest) and returns ``(B, 6)`` raw actions
    ``[LH, RH, LK, RK, LW, RW]``.
    """
    base = np.asarray(base_frame, dtype=np.float32).reshape(FRAME_DIM).copy()
    base[gyro_x_index] = 0.0
    amps = np.asarray(amplitudes, dtype=np.float64)
    batch = len(amps)
    total = int(warmup_steps) + int(drive_steps) + int(measure_steps)
    hist = np.broadcast_to(base[None, None, :], (batch, HISTORY_FRAMES, FRAME_DIM)).copy()
    last_action = np.broadcast_to(base[None, PREV_ACTION_SLICE], (batch, 6)).copy()
    outputs = np.empty((total, batch, 6), dtype=np.float64)

    for step in range(total):
        frame = np.broadcast_to(base[None, :], (batch, FRAME_DIM)).copy()
        frame[:, PREV_ACTION_SLICE] = last_action
        if step >= warmup_steps:
            t = (step - warmup_steps) / float(policy_hz)
            frame[:, gyro_x_index] = (gyro_x_scale * amps * math.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
        hist[:, 1:, :] = hist[:, :-1, :]
        hist[:, 0, :] = frame
        action = np.asarray(policy_fn(hist.reshape(batch, HISTORY_FRAMES * FRAME_DIM)), dtype=np.float32)
        if action.shape != (batch, 6):
            raise ValueError(f"Expected policy output shape {(batch, 6)}, got {action.shape}")
        outputs[step] = action
        last_action = action

    tail = outputs[warmup_steps + drive_steps:]
    std = np.std(tail, axis=0)
    leg_rms = np.sqrt(np.mean(std[:, :4] ** 2, axis=-1))
    wheel_rms = np.sqrt(np.mean(std[:, 4:6] ** 2, axis=-1))
    in_rms = amps / math.sqrt(2.0)
    leg_gain = leg_rms / in_rms
    wheel_gain = wheel_rms / in_rms
    by_amp = {}
    for i, a in enumerate(amps):
        by_amp[f"{float(a):g}"] = dict(
            amplitude_rad_s=float(a),
            leg_rms_gain=float(leg_gain[i]),
            wheel_rms_gain=float(wheel_gain[i]),
        )
    return dict(
        freq_hz=float(freq_hz),
        by_amplitude=by_amp,
        max_leg_rms_gain=float(np.max(leg_gain)),
        max_wheel_rms_gain=float(np.max(wheel_gain)),
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_policy_runner(onnx_path: Path | None = None, checkpoint_path: Path | None = None):
    """Load an ONNX or RSL-RL checkpoint into a newest-first ``(B, 175) -> (B, 6)`` callable."""
    if (onnx_path is None) == (checkpoint_path is None):
        raise ValueError("Specify exactly one of --onnx or --checkpoint")
    if onnx_path is not None:
        import onnxruntime as ort

        path = Path(onnx_path).resolve(strict=True)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        meta = dict(session.get_modelmeta().custom_metadata_map or {})
        input_name = session.get_inputs()[0].name
        history_order = meta.get("rmcs_history_order", "oldest_first")

        def run_onnx(obs_newest_first: np.ndarray) -> np.ndarray:
            arr = np.asarray(obs_newest_first, dtype=np.float32)
            if history_order == "oldest_first":
                arr = arr.reshape(-1, HISTORY_FRAMES, FRAME_DIM)[:, ::-1, :].reshape(-1, HISTORY_FRAMES * FRAME_DIM).copy()
            return np.asarray(session.run(None, {input_name: arr})[0], dtype=np.float32)

        return run_onnx, dict(kind="onnx", path=str(path), sha256=_sha256(path),
                              history_order=history_order, metadata=meta)

    import torch
    import torch.nn as nn

    path = Path(checkpoint_path).resolve(strict=True)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
    linear_indices = sorted(
        int(k.split(".")[1]) for k in state
        if k.startswith("actor.") and k.endswith(".weight") and state[k].ndim == 2
    )
    if not linear_indices:
        raise ValueError(f"No actor linear weights found in checkpoint {path}")
    layers: list[nn.Module] = []
    for pos, idx in enumerate(linear_indices):
        w = state[f"actor.{idx}.weight"]
        b = state.get(f"actor.{idx}.bias")
        lin = nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
        lin.weight.data.copy_(w)
        if b is not None:
            lin.bias.data.copy_(b)
        layers.append(lin)
        if pos + 1 < len(linear_indices):
            layers.append(nn.ELU())
    actor = nn.Sequential(*layers).eval()
    obs_mean = obs_std = None
    if isinstance(payload, dict) and "obs_norm_state_dict" in payload:
        norm = payload["obs_norm_state_dict"]
        if isinstance(norm, dict) and "_mean" in norm and "_std" in norm:
            obs_mean = norm["_mean"].float()
            obs_std = norm["_std"].float()

    def run_pt(obs_newest_first: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            x = torch.as_tensor(obs_newest_first, dtype=torch.float32)
            if obs_mean is not None and obs_std is not None:
                x = (x - obs_mean) / obs_std.clamp_min(1e-6)
            return actor(x).cpu().numpy().astype(np.float32)

    return run_pt, dict(kind="checkpoint", path=str(path), sha256=_sha256(path),
                        actor_linear_indices=linear_indices,
                        iter=int(payload.get("iter", -1)) if isinstance(payload, dict) else -1)


def format_markdown_table(receipt: dict) -> str:
    lines = ["### Open-Loop 9.5 Hz omega_x RMS Gain"]
    lines.append("| Amplitude (rad/s) | Leg RMS Gain | Wheel RMS Gain |")
    lines.append("|---:|---:|---:|")
    ol = receipt["open_loop_gain"]
    for row in ol["by_amplitude"].values():
        lines.append(f"| {row['amplitude_rad_s']:g} | {row['leg_rms_gain']:.4f} | {row['wheel_rms_gain']:.4f} |")
    if receipt.get("cases"):
        band = receipt["band_hz"]
        lines.append("")
        lines.append(f"### Closed-Loop Standing Delay Sweep ({band[0]:g}-{band[1]:g} Hz RMS, {receipt['window_s'][0]:g}-{receipt['window_s'][1]:g} s)")
        lines.append("| Case | cmd/trq/imu (ms) | Resets | Roll RMS (deg) | Pitch RMS (deg) | Gyro X RMS (rad/s) | Peak Hz | Leg Act RMS | Status |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
        for c in receipt["cases"]:
            delays = f"{c['cmd_ms']}/{c['torque_ms']}/{c['imu_ms']}"
            pk = f"{c['gyro_x_peak_hz']:.2f}" if math.isfinite(c["gyro_x_peak_hz"]) else "nan"
            lines.append(
                f"| {c['name']} | {delays} | {c['resets']}/{c['num_envs']} | "
                f"{c['roll_rms_deg']:.4f} | {c['pitch_rms_deg']:.4f} | "
                f"{c['gyro_x_rms_rad_s']:.4f} | {pk} | {c['leg_action_rms']:.4f} | "
                f"{'PASS' if c['passed'] else 'FAIL'} |"
            )
    return "\n".join(lines)


def run_closed_loop_sweep(args, policy_fn, cases: list[dict]):
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from wheeled_tasks.wheelbipe_port.model import expose_source

    expose_source()
    from isaaclab.app import AppLauncher

    app = AppLauncher(dict(headless=True, device=args.device, enable_cameras=False)).app
    env = None
    try:
        import torch
        from wheeled_tasks.wheelbipe_port.config import WheelbipePortFlatCfg
        from wheeled_tasks.wheelbipe_port.environment import WheelbipePortEnv
        from wheeled_tasks.wheelbipe_port.motion import PolicyHistory
        from wheeled_tasks.wheelbipe_port.training_profile import (
            apply_phase, apply_simulation_clock, configure_profile, specification,
        )

        k = int(args.num_envs_per_case)
        total_envs = len(cases) * k
        cmd_ticks_list: list[int] = []
        trq_ticks_list: list[int] = []
        imu_ticks_list: list[int] = []
        for c in cases:
            cmd_ticks_list.extend([round(c["cmd_ms"] / 5.0)] * k)
            trq_ticks_list.extend([round(c["torque_ms"] / 5.0)] * k)
            imu_ticks_list.extend([round(c["imu_ms"] / 5.0)] * k)
        max_ticks = max([0, *cmd_ticks_list, *trq_ticks_list, *imu_ticks_list])
        fifo_len = max(max_ticks + 2, 8)
        initial_roll = float(args.initial_roll_deg)

        spec = specification(args.training_profile)
        total_updates = int(spec["total_updates"])
        cfg = WheelbipePortFlatCfg()
        cfg.scene.num_envs = total_envs
        cfg.seed = int(args.seed)
        cfg.sim.device = args.device
        cfg.episode_length_s = float(args.seconds) + 2.0
        cfg.port_randomization_profile = "nominal"
        cfg.port_randomization_strength = 0.0
        cfg.use_leg_random_start = False
        configure_profile(cfg, args.training_profile)
        apply_simulation_clock(cfg, 200)
        cfg.sim.physx.solver_type = 1
        cfg.robot_cfg.spawn.articulation_props.solver_position_iteration_count = 64
        cfg.robot_cfg.spawn.articulation_props.solver_velocity_iteration_count = 0
        cfg.port_start_completed_updates = total_updates
        apply_phase(cfg, total_updates)

        class DelaySweepStandEnv(WheelbipePortEnv):
            def _on_command_updated(self):
                self.command.zero_()
                self.height_cmd.fill_(float(args.height_m))
                self.command_generator.vel_command_b.zero_()
                self.command_generator.is_standing_env.zero_()
                self.command_generator.is_heading_env.zero_()
                self.command_generator.special_mode_id.fill_(-1)

            def _custom_reset_random(self, ids):
                super()._custom_reset_random(ids)
                if not self._port_ready:
                    return
                length = self.motor_effort.new_full((len(ids), 2), float(args.height_m) - 0.055)
                q = self.reset_lookup.sample(length, torch.zeros_like(length))
                root = self.robot.data.root_state_w[ids].clone()
                root[:, :3] = self.terrain.env_origins[ids]
                half = root.new_full((len(ids),), math.radians(initial_roll) * 0.5)
                root[:, 3:7] = torch.stack((half.cos(), half.sin(), half * 0.0, half * 0.0), dim=-1)
                root[:, 7:] = 0.0
                root[:, 2] += 0.002 - self.collision_support.minimum_z(q, root[:, 3:7])
                self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
                self.robot.write_root_state_to_sim(root, env_ids=ids)
                self.predefined_reset_ground_zero_torque_until_time[ids] = 0.0

            def _get_ctrl_mode_obs_raw(self):
                raw = super()._get_ctrl_mode_obs_raw()
                raw.zero_()
                raw[:, 0] = 1.0
                return raw

            def _apply_motor_control(self, q, dq):
                if not hasattr(self, "sweep_cmd_delay"):
                    return super()._apply_motor_control(q, dq)
                i = self.sweep_tick
                slot = i % fifo_len
                legs, wheels = self.leg_actions, self.wheel_actions
                self.sweep_cmd_leg[slot] = legs
                self.sweep_cmd_wheel[slot] = wheels
                src = (i - self.sweep_cmd_delay).clamp_min(0) % fifo_len
                self.leg_actions = self.sweep_cmd_leg[src, self.sweep_lanes]
                self.wheel_actions = self.sweep_cmd_wheel[src, self.sweep_lanes]
                try:
                    super()._apply_motor_control(q, dq)
                finally:
                    self.leg_actions, self.wheel_actions = legs, wheels
                self.sweep_torque_fifo[slot] = self.motor_effort
                tsrc = (i - self.sweep_trq_delay) % fifo_len
                delayed_effort = self.sweep_torque_fifo[tsrc, self.sweep_lanes]
                self.motor_effort.copy_(
                    torch.where((i >= self.sweep_trq_delay)[:, None], delayed_effort, 0.0))

            def _apply_action(self):
                super()._apply_action()
                if not hasattr(self, "sweep_native"):
                    return
                d = self.robot.data
                g = d.projected_gravity_b
                roll = torch.atan2(g[:, 1], -g[:, 2]).rad2deg()
                pitch = torch.atan2(-g[:, 0], -g[:, 2]).rad2deg()
                self.sweep_native[self.sweep_tick] = torch.cat(
                    (torch.stack((roll, pitch), dim=1), d.root_ang_vel_b), dim=1)
                if getattr(self, "ekf_imu", None) is not None:
                    imu_g, imu_grav = self.ekf_imu.observe()
                else:
                    imu_g, imu_grav = d.root_ang_vel_b, g
                slot = self.sweep_tick % fifo_len
                self.sweep_imu_gyro[slot] = imu_g
                self.sweep_imu_grav[slot] = imu_grav
                self.sweep_tick += 1

        env = DelaySweepStandEnv(cfg)
        if not (math.isclose(env.step_dt, 0.02) and math.isclose(env.physics_dt, 0.005)):
            raise RuntimeError(f"Expected 50 Hz policy / 200 Hz physics, got {env.step_dt}/{env.physics_dt}")
        steps = int(round(float(args.seconds) / env.step_dt))
        history = PolicyHistory(total_envs, HISTORY_FRAMES, FRAME_DIM, env.device)

        env.sweep_cmd_delay = torch.tensor(cmd_ticks_list, device=env.device, dtype=torch.long)
        env.sweep_trq_delay = torch.tensor(trq_ticks_list, device=env.device, dtype=torch.long)
        env.sweep_imu_delay = torch.tensor(imu_ticks_list, device=env.device, dtype=torch.long)
        env.sweep_lanes = torch.arange(total_envs, device=env.device, dtype=torch.long)
        env.sweep_cmd_leg = torch.zeros((fifo_len, total_envs, 4), device=env.device)
        env.sweep_cmd_wheel = torch.zeros((fifo_len, total_envs, 2), device=env.device)
        env.sweep_torque_fifo = torch.zeros((fifo_len, total_envs, 6), device=env.device)
        env.sweep_imu_gyro = torch.zeros((fifo_len, total_envs, 3), device=env.device)
        env.sweep_imu_grav = torch.zeros((fifo_len, total_envs, 3), device=env.device)
        env.sweep_native = torch.empty((steps * 4, total_envs, 5), device=env.device)
        env.sweep_tick = 0

        actions_log = np.empty((steps, total_envs, 6), dtype=np.float32)
        frames_log = np.empty((steps, k, FRAME_DIM), dtype=np.float32)
        reset_counts = np.zeros(total_envs, dtype=np.int64)
        imu_has_delay = env.sweep_imu_delay > 0

        with torch.inference_mode():
            obs, _ = env.reset(seed=int(args.seed))
            history.reset(torch.arange(total_envs, device=env.device))
            init_frame = obs["policy"]
            env.sweep_imu_gyro[:] = init_frame[:, 4:7] / GYRO_X_SCALE
            env.sweep_imu_grav[:] = init_frame[:, 7:10]
            for step in range(steps):
                frame = obs["policy"].clone()
                if step > 0 and bool(imu_has_delay.any()):
                    last_tick = env.sweep_tick - 1
                    src = (last_tick - env.sweep_imu_delay).clamp_min(0) % fifo_len
                    dg = env.sweep_imu_gyro[src, env.sweep_lanes] * GYRO_X_SCALE
                    dgrav = env.sweep_imu_grav[src, env.sweep_lanes]
                    frame[:, 4:7] = torch.where(imu_has_delay[:, None], dg, frame[:, 4:7])
                    frame[:, 7:10] = torch.where(imu_has_delay[:, None], dgrav, frame[:, 7:10])
                t_s = step * env.step_dt
                if args.pulse and 1.20 <= t_s < 1.40:
                    pulse_wx = float(args.pulse_amplitude) * math.sin(2.0 * math.pi * 9.5 * (t_s - 1.20))
                    frame[:, GYRO_X_INDEX] += GYRO_X_SCALE * pulse_wx
                frames_log[step] = frame[:k].cpu().numpy()
                hist = history.update(frame, env.common_step_counter)
                act = policy_fn(hist.cpu().numpy())
                if not np.isfinite(act).all():
                    raise RuntimeError(f"Non-finite policy action at step {step}")
                actions_log[step] = act
                obs, _, term, trunc, _ = env.step(torch.from_numpy(act).to(env.device))
                done = term | trunc
                if bool(done.any()):
                    reset_counts += done.cpu().numpy().astype(np.int64)
                    history.reset(done.nonzero().flatten())

        native = env.sweep_native.cpu().numpy()
        bg_lo = min(steps // 4, int(round(1.0 / env.step_dt)))
        bg_hi = max(bg_lo + 1, min(steps, int(round(2.0 / env.step_dt))))
        base_frame = frames_log[bg_lo:bg_hi].mean(axis=(0, 1))
        base_frame[GYRO_X_INDEX] = 0.0

        versions = {}
        for pkg in ("isaacsim", "isaaclab", "onnxruntime", "torch"):
            try:
                versions[pkg] = importlib_metadata.version(pkg)
            except importlib_metadata.PackageNotFoundError:
                pass
        if env is not None:
            env.close()
            env = None
        return native, actions_log, reset_counts, base_frame, versions, dict(
            leg_kp=cfg.port_leg_kp, leg_kd=cfg.port_leg_kd, total_updates=total_updates,
        ), app
    except BaseException:
        if env is not None:
            env.close()
        app.close(skip_cleanup=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--onnx", type=Path, help="Path to exported ONNX policy")
    src.add_argument("--checkpoint", type=Path, help="Path to RSL-RL .pt checkpoint")
    parser.add_argument("--training-profile", default="foundation-jump-v28")
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--extra-delays-ms", default="0,10,15,20")
    parser.add_argument("--channels", default="cmd,torque,imu,all")
    parser.add_argument("--num-envs-per-case", type=int, default=4)
    parser.add_argument("--initial-roll-deg", type=float, default=1.0)
    parser.add_argument("--height-m", type=float, default=0.305)
    parser.add_argument("--pulse", action="store_true", help="Inject 0.20 s 9.5 Hz omega_x pulse at 1.20-1.40 s")
    parser.add_argument("--pulse-amplitude", type=float, default=1.5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=214)
    parser.add_argument("--open-loop-only", action="store_true", help="Skip Isaac Sim closed-loop sweep")
    parser.add_argument("--max-roll-rms-deg", type=float, default=0.5)
    parser.add_argument("--max-gyro-x-rms", type=float, default=0.15)
    parser.add_argument("--max-leg-gain", type=float, default=0.18)
    parser.add_argument("--max-resets", type=int, default=0)
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any acceptance check fails")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON receipt path (or directory)")
    args = parser.parse_args()

    extra_delays = parse_delay_list(args.extra_delays_ms)
    channels = parse_channels(args.channels)
    cases = build_delay_cases(extra_delays, channels)
    policy_fn, policy_meta = load_policy_runner(args.onnx, args.checkpoint)
    band = (8.0, 12.0)

    case_results: list[dict] = []
    versions: dict[str, str] = {}
    env_meta: dict = {}
    win_lo = min(2.0, max(0.2, args.seconds * 0.25))
    win_hi = float(args.seconds)

    app = None
    if args.open_loop_only:
        base_frame = default_standing_base_frame(args.height_m)
        bg_kind = "synthetic_nominal"
    else:
        native, actions_log, reset_counts, base_frame, versions, env_meta, app = run_closed_loop_sweep(
            args, policy_fn, cases)
        bg_kind = "isaac_nominal"
        k = int(args.num_envs_per_case)
        p_lo, p_hi = int(round(win_lo * 200.0)), int(round(win_hi * 200.0))
        a_lo, a_hi = int(round(win_lo * 50.0)), int(round(win_hi * 50.0))
        for idx, c in enumerate(cases):
            sl = slice(idx * k, (idx + 1) * k)
            resets = int((reset_counts[sl] > 0).sum())
            alive = np.flatnonzero(reset_counts[sl] == 0) + idx * k
            if len(alive) == 0:
                roll_rms = pitch_rms = gx_rms = gx_pk = leg_rms = wheel_rms = float("nan")
            else:
                seg = native[p_lo:p_hi, alive, :]
                roll_rms, _ = hann_band_rms_and_peak(seg[:, :, 0], 200.0, band)
                pitch_rms, _ = hann_band_rms_and_peak(seg[:, :, 1], 200.0, band)
                gx_rms, gx_pk = hann_band_rms_and_peak(seg[:, :, 2], 200.0, band)
                aseg = actions_log[a_lo:a_hi, alive, :]
                leg_rms, _ = hann_band_rms_and_peak(aseg[:, :, :4].reshape(aseg.shape[0], -1), 50.0, band)
                wheel_rms, _ = hann_band_rms_and_peak(aseg[:, :, 4:6].reshape(aseg.shape[0], -1), 50.0, band)
            passed = (
                resets <= int(args.max_resets)
                and math.isfinite(roll_rms) and roll_rms <= float(args.max_roll_rms_deg)
                and math.isfinite(gx_rms) and gx_rms <= float(args.max_gyro_x_rms)
            )
            case_results.append(dict(
                **c,
                num_envs=k,
                resets=resets,
                roll_rms_deg=roll_rms,
                pitch_rms_deg=pitch_rms,
                gyro_x_rms_rad_s=gx_rms,
                gyro_x_peak_hz=gx_pk,
                leg_action_rms=leg_rms,
                wheel_action_rms=wheel_rms,
                passed=passed,
            ))

    open_loop = measure_open_loop_wx_gain(policy_fn, base_frame)
    open_loop["background"] = bg_kind
    open_loop_passed = open_loop["max_leg_rms_gain"] <= float(args.max_leg_gain)
    overall_passed = open_loop_passed and all(c["passed"] for c in case_results)

    commit = None
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        pass

    receipt = dict(
        schema="wheelbipe-delay-sweep-v1",
        training_profile=args.training_profile,
        source_commit=commit,
        policy=policy_meta,
        env=env_meta,
        versions=versions,
        seconds=float(args.seconds),
        window_s=[win_lo, win_hi],
        band_hz=list(band),
        initial_roll_deg=float(args.initial_roll_deg),
        pulse=dict(enabled=bool(args.pulse), amplitude_rad_s=float(args.pulse_amplitude),
                   window_s=[1.20, 1.40], freq_hz=9.5),
        thresholds=dict(
            max_roll_rms_deg=float(args.max_roll_rms_deg),
            max_gyro_x_rms=float(args.max_gyro_x_rms),
            max_leg_gain=float(args.max_leg_gain),
            max_resets=int(args.max_resets),
        ),
        open_loop_gain=open_loop,
        open_loop_passed=open_loop_passed,
        cases=case_results,
        passed=overall_passed,
    )

    out_path = args.output
    if out_path.suffix != ".json":
        out_path.mkdir(parents=True, exist_ok=True)
        out_path = out_path / "delay_sweep_receipt.json"
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(format_markdown_table(receipt), flush=True)
    print(f"\nOverall: {'PASS' if overall_passed else 'FAIL'} | Receipt: {out_path}", flush=True)
    exit_code = 1 if (args.strict and not overall_passed) else 0
    if app is not None:
        # Omniverse SimulationApp.close(skip_cleanup=True) may terminate directly with code 0;
        # always write/flush the receipt first, and preserve non-zero --strict exit codes.
        if exit_code != 0:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(exit_code)
        app.close(skip_cleanup=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
