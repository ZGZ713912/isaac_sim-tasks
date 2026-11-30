"""Timing and scoring for the fixed-base leg damping experiment."""
from __future__ import annotations

import itertools

import numpy as np

from .damping_fit import required_strokes
from .damping_recording import encoder_kinematics, previous_samples


LIMIT = .05
FLOORS = {"angle_rad": .02, "speed_rad_s": .44, "beta_rad": .02,
          "compression_m": .002, "slider_speed_m_s": .003, "encoded_command_nm": 1.}


def error_metric(reference, prediction, scale):
    reference = np.asarray(reference)
    prediction = np.asarray(prediction)
    scale = float(scale)
    if reference.shape != prediction.shape:
        raise ValueError("Measured and simulated channels have different shapes")
    residual = prediction - reference
    if residual.size < 20 or not np.isfinite(residual).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Insufficient finite samples to score this channel")
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    p95 = float(np.percentile(np.abs(residual), 95))
    return {"samples": residual.size, "rmse": rmse, "p95_abs": p95,
            "mean_error": float(residual.mean()), "scale": float(scale),
            "nrmse": rmse / scale, "p95_relative": p95 / scale,
            "passed": rmse / scale < LIMIT and p95 / scale < LIMIT}


def dynamic_scale(reference, key):
    floor = FLOORS[key]
    if key in ("angle_rad", "beta_rad", "compression_m", "encoded_command_nm"):
        span = np.ptp(np.percentile(reference, (5, 95)))
    else:
        span = np.percentile(np.abs(reference), 95)
    return max(floor, span)


def score_stage(record, stage, table, trace, *, closed_loop):
    start, end = stage["start"], stage["end"]
    t = trace["time_s"]
    scores = {}
    for i, axis in enumerate(("hip", "knee")):
        stamps = record.t_fb[i]
        ix = (stamps >= start) & (stamps <= end)
        original = (("angle_rad", record.q_fb[i], trace["encoder_rad"][:, i]),
                    ("speed_rad_s", record.v_fb[i], trace["encoder_speed_rad_s"][:, i]))
        for key, real, predicted in original:
            real = real[ix]
            scores[f"{axis}/{key}"] = error_metric(real, np.interp(stamps[ix], t, predicted), dynamic_scale(real, key))
        if closed_loop:
            stamps = record.t_tx[i]
            ix = (stamps >= start) & (stamps <= end)
            real = record.tau[i][ix]
            command = trace["issued_effort_nm"][:, i]
            scores[f"{axis}/encoded_command_nm"] = error_metric(
                real, command[previous_samples(trace["issued_time_s"], stamps[ix])],
                dynamic_scale(real, "encoded_command_nm"))
    tab_time = table["time_s"]
    for key, measured_key in (("beta_rad", "beta_fk_rad"), ("compression_m", "compression_fk_m"),
                              ("slider_speed_m_s", "slider_speed_fk_m_s")):
        real = table[measured_key]
        scores[measured_key] = error_metric(
            real, np.interp(tab_time, trace["fk_time_s"], trace[measured_key]), dynamic_scale(real, key))
    return scores


def coverage_gate(rows):
    required = {(fixture, side, *stroke) for fixture, side, stroke in itertools.product(
        ("horizontal", "vertical"), ("left", "right"), required_strokes())}
    observed = {}
    for row in rows:
        key = (row["fixture"], row["side"], row["waveform"], row["band"], row["direction"], row["variant"])
        if key in required:
            observed.setdefault(key, []).append(bool(row["passed"]))
    missing = sorted(required - observed.keys())
    failed = sorted(key for key, values in observed.items() if not all(values))
    return {"required_cells": len(required), "observed_cells": len(observed),
            "missing_cells": missing, "failed_cells": failed, "passed": not missing and not failed}


class Cascade:
    def __init__(self, config, side, limit):
        index = 0 if side == "left" else 1
        self.kp = np.asarray(config["joint_position_kp"], dtype=float)
        self.kv = np.asarray(config["joint_velocity_kp"], dtype=float)
        self.v_cap = np.asarray(config["joint_velocity_target_limit"], dtype=float)
        self.ki = np.asarray(config["joint_load_ki"], dtype=float)
        self.i_rate = np.asarray(config["joint_load_rate_nm_s"], dtype=float)
        self.limit = np.minimum(config["joint_torque_limit_nm"], limit)
        self.i_cap = np.minimum(config["joint_load_limit_nm"], self.limit)
        self.hardware_cap = np.asarray(config["dm_control_torque_max"])[[index, index + 2]]
        self.torque_max = np.asarray(config["dm_mit_torque_max"])[[index, index + 2]]
        self.integral = np.zeros(2)

    def request(self, q, v, reference, reference_v, probe, dt, model_sign):
        error = reference - q
        velocity = reference_v + self.kp * error
        effort = self.kv * (np.clip(velocity, -self.v_cap, self.v_cap) - v) + probe
        if 0 < dt <= .010:
            increment = np.clip(self.ki * error, -self.i_rate, self.i_rate) * dt
            total = effort + self.integral
            block = ((total >= self.limit) & (increment > 0)) | ((total <= -self.limit) & (increment < 0))
            block |= (np.abs(velocity) > self.v_cap) & (increment * self.integral >= 0)
            self.integral = np.clip(self.integral + np.where(block, 0., increment), -self.i_cap, self.i_cap)
        else:
            self.integral.fill(0.)
        torque = np.clip(effort + self.integral, -self.limit, self.limit)
        torque = np.clip(torque, -self.hardware_cap, self.hardware_cap)
        step = 2 * self.torque_max / 4095.
        # WheelLeg configures the DM codec as reversed on all four axes.
        wire_sign = -model_sign

        def encode(value):
            ticks = (value * wire_sign + self.torque_max) / step
            ticks = np.floor(np.clip(ticks, 0., 4095.) + .5)
            return (ticks * step - self.torque_max) * wire_sign

        encoded = encode(torque)
        adjust = (self.hardware_cap > .5 * step) & (np.abs(encoded) > self.hardware_cap)
        return np.where(adjust, encode(np.copysign(self.hardware_cap - step, torque)), encoded)


def build_replay_config(record):
    if record.legacy:
        return {"joint_position_kp": (40., 40.), "joint_velocity_kp": (4., 4.),
                "joint_velocity_target_limit": (8.5, 8.5), "joint_load_ki": (20., 20.),
                "joint_load_limit_nm": (16., 16.), "joint_load_rate_nm_s": (4., 4.),
                "joint_torque_limit_nm": (40., 40.), "dm_control_torque_max": (40.,) * 4,
                "dm_mit_torque_max": (54.,) * 4, "dm_mit_position_max": (12.5,) * 4,
                "dm_mit_velocity_max": (45.,) * 4}
    return {**record.parameters["frequency_sweep"]["ros__parameters"],
            **record.parameters["wheel_leg"]["ros__parameters"]}


def resampled_stage(record, stage, linkage, trace=None):
    times = np.arange(stage["start"], stage["end"], .002)
    if trace is None:
        q, dq, _ = record.kinematics(times)
    else:
        encoder = []
        for axis, stamps in enumerate(record.t_fb):
            seen = (stamps >= trace["time_s"][0]) & (stamps <= trace["time_s"][-1])
            sampled = np.interp(stamps[seen], trace["time_s"], trace["encoder_rad"][:, axis])
            encoder.append(np.interp(times, stamps[seen], sampled))
        q, dq, _ = encoder_kinematics(np.column_stack(encoder), times)
    compression, speed, _ = linkage.spring(q, dq)
    return {"time_s": times, "beta_fk_rad": linkage.beta(q),
            "compression_fk_m": compression, "slider_speed_fk_m_s": speed}
