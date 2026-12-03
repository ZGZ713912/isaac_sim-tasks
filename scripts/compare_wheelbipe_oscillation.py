#!/usr/bin/env python3
"""Compare the fixed-actor physics traces with the corresponding RMCS log window."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import signal

FS = 200.
CAP = 4.5
CAP_THRESHOLD = 4.49
MODE_BAND = (10., 12.)


def summarize(encoder, pitch, wheel):
    common = encoder.reshape(-1, 2, 2).mean(axis=2)
    command = np.clip(wheel, -CAP, CAP)
    values = np.column_stack((common, pitch, command))
    b, a = signal.butter(1, [6., 14.], btype="bandpass", fs=FS)
    filtered = signal.lfilter(b, a, values-values[:1], axis=0)[round(.3*FS):]
    power = np.mean(filtered**2, axis=0)
    nperseg = min(round(2.*FS), len(values))
    f, psd = signal.welch(values, fs=FS, nperseg=nperseg, nfft=4096, detrend="linear", axis=0)
    band = (f >= 6.) & (f <= 25.)
    peaks = [float(f[band][psd[band][:, pair].mean(axis=1).argmax()])
             for pair in ([0, 1], [2], [3, 4])]
    coherence, phase = [], []
    for side in range(2):
        pair = [command[:, side], common[:, side]]
        args = dict(fs=FS, nperseg=min(200, len(values)), nfft=2048, detrend="linear")
        cross_hz, cross = signal.csd(*pair, **args)
        with np.errstate(divide="ignore", invalid="ignore"):
            _, coh = signal.coherence(*pair, **args)
        i = np.abs(cross_hz-peaks[-1]).argmin()
        coherence.append(float(coh[i]) if np.isfinite(coh[i]) else 0.)
        phase.append(float(np.angle(cross[i], deg=True)))
    rms = np.sqrt([power[:2].mean(), power[2], power[3:].mean()])
    return dict(
        leg_common_band_rms_rad_s=float(rms[0]), pitch_band_rms_rad_s=float(rms[1]),
        wheel_command_band_rms_nm=float(rms[2]),
        wheel_near_cap_fraction=float((np.abs(command) >= CAP_THRESHOLD).mean()),
        leg_peak_hz=peaks[0], pitch_peak_hz=peaks[1], wheel_peak_hz=peaks[2],
        wheel_to_encoder_coherence=coherence, wheel_to_encoder_phase_deg=phase,
    )


def reference(path, interval):
    prefix = "/wheel_leg/"
    keys = [*(f"state/velocity[{i}]" for i in range(4)), "imu/angular_velocity/y",
            "left_wheel/control_torque", "right_wheel/control_torque"]
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        indices = [header.index(prefix+key) for key in keys]
        stamp = header.index("/predefined/timestamp")
        state = header.index(prefix+"rl/state")
        flags = {key: 1. for key in ("rl/action_applied", "rl/healthy", "rl/valid", "state/valid", "control_ready")}
        flags["rl/fault_latched"] = 0.
        active_flags = {header.index(prefix+key): value for key, value in flags.items() if prefix+key in header}
        cmd = [header.index(prefix+"rl/input/command/"+axis) for axis in ("x", "y", "z")]
        height = header.index(prefix+"rl/input/height")
        first = None
        sample_rows, clock, commands = [], [], []
        for row in rows:
            if len(row) != len(header):
                continue
            t = float(row[stamp])
            if first is None:
                first = t
            t -= first
            if (interval[0] <= t < interval[1] and float(row[state]) == 3.
                    and all(float(row[i]) == value for i, value in active_flags.items())):
                sample_rows.append([float(row[i]) for i in indices])
                clock.append(t)
                commands.append([float(row[i]) for i in (*cmd, height)])
    samples = np.asarray(sample_rows)
    if len(samples) < 300 or not np.isfinite(samples).all() or not np.allclose(
            np.diff(clock), 1./FS, atol=.0015, rtol=0.):
        raise ValueError("The reference needs a contiguous valid 200 Hz policy window")
    return dict(recording=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                window_s=interval, samples=len(samples), command_and_height_median=np.median(commands, axis=0).tolist(),
                **summarize(samples[:, :4], samples[:, 4], samples[:, 5:]))


def assess_lane(x, channels, sample_range, target_speed, effort_limit, backlash_deg):
    get = lambda name: x[:, channels[name]]
    age = get("age_s")
    elapsed = np.arange(len(age))/FS
    select = (elapsed >= sample_range[0]) & (elapsed < sample_range[1])
    samples = len(age[select])
    result = dict(samples=samples, finite=bool(np.isfinite(x[select]).all()))
    if not result["finite"] or samples < 2*FS:
        return dict(result, settled=False, amplitude_gate=False, matches_recorded_mode=False)
    result["settled"] = bool(np.diff(age[select]).min() >= 0.
                             and (get("enabled")[select] > .5).all()
                             and (-get("projected_gravity_z")[select] >= np.cos(np.deg2rad(20.))).all())
    result["avg_forward_speed_m_s"] = float(get("vx_actual_m_s")[select].mean())
    forces = [get(side+"_wheel_force_n")[select] for side in ("left", "right")]
    result["bilateral_force_above_2n_fraction"] = float((np.asarray(forces) > 2.).all(axis=0).mean())
    result["expected_speed"] = abs(result["avg_forward_speed_m_s"]-target_speed) <= .25
    twist = x[select, channels["left_hip_twist_rad"]:channels["right_knee_twist_rad"]+1]
    result["max_transmission_twist_deg"] = float(np.rad2deg(np.max(np.abs(twist))))
    gap = np.asarray(backlash_deg)
    open_axes = gap > 0.
    if open_axes.any():
        result["backlash_inside_gap_fraction"] = (
            np.abs(twist[:, open_axes]) < np.deg2rad(.5*gap[open_axes])).mean(axis=0).tolist()
    if effort_limit is not None:
        native_request = x[select, channels["left_hip_previous_native_request_nm"]:
                                   channels["right_knee_previous_native_request_nm"]+1]
        result["leg_native_request_over_limit_fraction"] = float((np.abs(native_request) > effort_limit).mean())
    encoder = x[select, channels["left_hip_encoder_rad_s"]:channels["right_knee_encoder_rad_s"]+1]
    wheel = x[select, channels["left_wheel_request_nm"]:channels["right_wheel_request_nm"]+1]
    result.update(summarize(encoder, get("pitch_rad_s")[select], wheel))
    result["amplitude_gate"] = (result.get("leg_common_band_rms_rad_s", 0.) >= .5
                                and result.get("wheel_near_cap_fraction", 0.) > .1)
    peaks = [result.get(name+"_peak_hz", 0.) for name in ("leg", "pitch", "wheel")]
    result["frequency_gate"] = (all(MODE_BAND[0] <= f <= MODE_BAND[1] for f in peaks)
                                and max(peaks)-min(peaks) <= 1.)
    result["matches_recorded_mode"] = (result["settled"] and result["expected_speed"]
                                       and result["amplitude_gate"] and result["frequency_gate"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim", type=Path, required=True)
    p.add_argument("--recording", type=Path, required=True)
    p.add_argument("--record-window", type=float, nargs=2, required=True)
    p.add_argument("--sim-window", type=float, nargs=2, default=(4., 10.))
    p.add_argument("--require-case", help="Require the named case to qualify in every repeat")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    receipt = json.loads((a.sim/"receipt.json").read_text())
    trace_dt = receipt.get("feedback_dt_s", receipt["physics_dt_s"])
    if receipt["status"] != "complete" or receipt["ppo_updates"] or abs(trace_dt-1./FS) > 1.e-9:
        p.error("Expected a completed zero-PPO 200 Hz simulation")
    x = np.load(a.sim/"trace.npz")["signals"]
    if list(x.shape) != receipt["trace_shape"] or x.shape[1] != receipt["repeats"]*len(receipt["cases"]):
        p.error("Simulation channels or lane counts do not match the receipt")
    if a.sim_window[1] > len(x)/FS or a.sim_window[0] < 0. or a.sim_window[1]-a.sim_window[0] < 2.:
        p.error("Select at least two full seconds of the physics trace")
    channels = {channel: i for i, channel in enumerate(receipt["channels"])}
    measured = reference(a.recording, a.record_window)
    rows = []
    for i, case in enumerate(receipt["cases"]):
        n = receipt["repeats"]
        lanes = [assess_lane(x[:, j], channels, a.sim_window, receipt["command"][0],
                             receipt.get("native_leg_effort_limit_nm"), case.get("backlash_total_deg", [0.]*4))
                 for j in range(i*n, (i+1)*n)]
        rows.append(dict(case=case, qualifying_lanes=sum(row["matches_recorded_mode"] for row in lanes),
                         amplitude_lanes=sum(row["amplitude_gate"] and row["settled"] for row in lanes),
                         lanes=lanes))
    result = dict(simulator=str(a.sim), sim_window_s=a.sim_window, actor_sha256=receipt["checkpoint_sha256"],
                  reference=measured, cases=rows)
    if a.require_case:
        chosen = next((row for row in rows if row["case"]["name"] == a.require_case), None)
        result["required_case"] = a.require_case
        result["passed"] = chosen is not None and chosen["qualifying_lanes"] == receipt["repeats"]
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(dict(reference=measured, cases=len(rows),
                          matching_cases=[r["case"]["name"] for r in rows if r["qualifying_lanes"]]),
                     indent=2, allow_nan=False))
    return 0 if result.get("passed", True) else 2


if __name__ == "__main__":
    raise SystemExit(main())
