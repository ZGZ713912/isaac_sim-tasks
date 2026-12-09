"""Input and RMCS controller reconstruction for the suspended v2.0.2 replay."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


DT = .001
PD_PERIOD_TICKS = 5
JOINTS = ("L_joint1", "LL_joint1", "R_joint1", "RR_joint1")
CAPTURES = {
    "left_large": "左腿大角度闭环扫频竖直重力.csv",
    "right_large": "右腿大角度闭环扫频竖直重力.csv",
    "right_small": "左腿小角度闭环扫频竖直重力.csv",
    "left_turn": "左腿重力多圈.csv",
    "right_turn": "右腿重力多圈.csv",
    "right_turn_repeat": "右腿重力多圈2.csv",
}
HOLDING = np.array([[19.0819, -18.3120], [-19.0823, 18.3122]])
HOLDING_DELTA = [-.140870, .001584, .258957, .493212, .713375, .924367, 1.129099, 1.329404, 1.428293]
HOLDING_SCALE = [.746355, .842154, .950536, .991115, 1., .965763, .903763, .792358, .702527]
HINGE_BOUNDS = np.array([[-.140893, 1.428276], [-.140847, 1.428310]])


@dataclass
class Capture:
    label: str
    path: Path
    side: int
    time: np.ndarray
    tick: np.ndarray
    group: np.ndarray
    q: np.ndarray
    velocity: np.ndarray
    reference: np.ndarray
    command: np.ndarray
    request: np.ndarray
    pd_update: np.ndarray
    torque: np.ndarray
    pd: np.ndarray | None
    spring: np.ndarray | None
    gravity_effort: np.ndarray | None
    gravity: np.ndarray
    gravity_feedback: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    bounds: np.ndarray
    malformed_lines: list[int]

    @property
    def turn(self):
        return self.pd is not None

    @property
    def small(self):
        return self.label == "right_small"

    @property
    def axes(self):
        return slice(2 * self.side, 2 * self.side + 2)


def read_capture(root, label):
    path = root / CAPTURES[label]
    prefix = "/wheel_leg/sweep/"
    names = {
        "time": "/predefined/timestamp", "tick": "/predefined/update_count",
        **{key: prefix + key for key in ("run_id", "state", "fault", "torque_open_loop",
                                        "frequency_hz", "turn_stage")},
        **{f"gravity_{axis}": f"/wheel_leg/state/gravity/{axis}" for axis in "xyz"},
    }
    for i, name in enumerate(("left_hip", "left_knee", "right_hip", "right_knee")):
        motor = f"/wheel_leg/{name}_joint/"
        sweep = f"{prefix}{name}_joint/"
        names.update({
            f"q{i}": f"/wheel_leg/state/position[{i}]",
            f"velocity{i}": f"/wheel_leg/state/velocity[{i}]",
            f"status{i}": motor + "status",
            f"torque{i}": motor + "torque",
            f"command{i}": motor + "control_torque",
            f"selected{i}": sweep + "selected",
            f"reference{i}": sweep + "target_angle",
            f"request{i}": sweep + "requested_torque",
            f"pd{i}": sweep + "pd_torque_model",
            f"spring{i}": sweep + "spring_torque_model",
            f"gravity_effort{i}": sweep + "gravity_torque_model",
        })
    malformed = []
    with path.open(newline="") as stream:
        header = next(csv.reader(stream))
        columns = {key: header.index(value) for key, value in names.items() if value in header}

        def complete_rows():
            for line_no, line in enumerate(stream, 2):
                if line.count(",") != len(header) - 1:
                    malformed.append(line_no)
                    continue
                yield line

        data = dict(zip(columns, np.loadtxt(complete_rows(), delimiter=",",
                    usecols=list(columns.values()), ndmin=2).T))
    sweep_rows = (data["state"] == 3) & (data["fault"] == 0) & (data["torque_open_loop"] == 0)
    active = [side for side in range(2) if sweep_rows.any()
              and all(np.all(data[f"selected{i}"][sweep_rows] == 1)
                      for i in range(2 * side, 2 * side + 2))]
    if len(active) != 1:
        raise ValueError(f"{path.name}: expected one selected leg with both axes excited")
    side = active[0]
    indices = range(2 * side, 2 * side + 2)
    time = data["time"][sweep_rows]
    tick = data["tick"][sweep_rows].astype(np.int64)
    if (len(np.unique(data["run_id"][sweep_rows])) != 1 or np.any(np.diff(tick) != 1)
            or np.any(np.diff(time) <= 0) or not np.allclose(np.median(np.diff(time)), DT, atol=1e-5)):
        raise ValueError(f"{path.name}: expected one continuous 1 kHz active run")
    if any(np.any(data[f"status{i}"][sweep_rows] != 1) for i in indices):
        raise ValueError(f"{path.name}: selected drive changed status during excitation")

    def pair(key):
        values = np.column_stack([data[f"{key}{i}"][sweep_rows] for i in indices])
        if not np.isfinite(values).all():
            raise ValueError(f"{path.name}: nonfinite active {key}")
        return values

    turn = "turn_stage" in data
    gravity_feedback = (np.column_stack([data[f"gravity_{axis}"][sweep_rows] for axis in "xyz"])
                        if turn else np.broadcast_to([0., 0., -1.], (len(time), 3)))
    gravity = gravity_feedback.mean(axis=0)
    gravity /= np.linalg.norm(gravity)
    kp, kd = ([90., 55.], [3., 1.6]) if label == "right_small" else ([135., 125.], [4.8, 4.])
    bounds = np.array([.13401, 1.229734]) if label == "right_small" else HINGE_BOUNDS[side]
    request, reference = -pair("request"), pair("reference")
    changes = np.r_[True, np.any(np.diff(request, axis=0) != 0., axis=1)]
    if np.any(np.any(np.diff(reference, axis=0) != 0., axis=1) & ~changes[1:]):
        raise ValueError(f"{path.name}: unobserved PD update with a changed target")
    # The request is held between controller updates. Infer the clock phase from
    # changes; fill intervals when quantized feedback produces an identical request.
    last_change = np.maximum.accumulate(np.where(changes, tick, 0))
    pd_update = (tick - last_change) % PD_PERIOD_TICKS == 0
    return Capture(label, path, side, time - time[0], tick,
                   data["turn_stage" if turn else "frequency_hz"][sweep_rows], pair("q"),
                   pair("velocity"), reference, -pair("command"), request, pd_update,
                   -pair("torque"), pair("pd") if turn else None, pair("spring") if turn else None,
                   pair("gravity_effort") if turn else None, gravity, gravity_feedback,
                   np.array(kp), np.array(kd), bounds, malformed)


def linear_rows(x, knots, values):
    """Linearly interpolate all columns using the same clipped brackets."""
    x = np.clip(x, knots[0], knots[-1])
    upper = np.searchsorted(knots, x, side="right").clip(1, len(knots) - 1)
    lower = upper - 1
    blend = (x - knots[lower]) / (knots[upper] - knots[lower])
    return values[lower] + blend[:, None] * (values[upper] - values[lower])


class RecoveryFeedforward:
    """Use the controller's own frozen geometry, force and support tables."""

    def __init__(self, rmcs):
        self.path = rmcs / ("rmcs_ws/src/rmcs_core/src/controller/chassis/wheel_leg/"
                            "control_data/recovery_geometry.hpp")
        header = self.path.read_text()

        def table(name, columns):
            pattern = rf"\b{name}\s*=\s*\{{+(.*?)\n\}}+;"
            match = re.search(pattern, header, re.DOTALL)
            if match is None:
                raise ValueError(f"Missing RMCS recovery {name} table")
            rows = [np.fromstring(row, sep=",") for row in re.findall(r"\{([^{}]+)\}", match[1])]
            values = np.stack(rows)
            if values.shape[1] != columns or not np.all(np.diff(values[:, 0]) > 0):
                raise ValueError(f"Invalid RMCS recovery {name} table")
            return values

        geometry = table("geometry", 5)
        self.delta_to_pose = (np.c_[geometry[:, 2] - geometry[:, 1], geometry[:, (0, 1)]],
                              np.c_[geometry[:, 3] - geometry[:, 4], geometry[:, (0, 3)]])
        self.spring_rows = (table("left", 4), table("right", 4))
        self.force = table("force", 2)
        self.support = table("support", 13)
        self.low_rate = float(re.search(r"std::exp\(([\d.]+) \* \(r\[1\]", header)[1])
        self.high_slope = float(re.search(r"force\.back\(\)\[1\] \+ ([\d.]+) \*", header)[1])

    def calculate(self, q, side, gravity):
        sign = 1 - 2 * side
        delta = sign * (q[:, 1] - q[:, 0])
        geometry = self.delta_to_pose[side]
        beta, zero = linear_rows(delta, geometry[:, 0], geometry[:, 1:]).T
        coeff = linear_rows(beta, self.support[:, 0], self.support[:, 1 + side*6:7 + side*6])
        x, y, z = coeff.reshape(-1, 2, 3).transpose(2, 0, 1)
        angle = (zero - q[:, 0]) * sign
        sine, cosine = np.sin(angle)[:, None], np.cos(angle)[:, None]
        gx, gy, gz = gravity.T[:, :, None]
        support = -9.81 * (gx * (cosine*x - sine*z) + gy*y + gz * (sine*x + cosine*z))
        rows = self.spring_rows[side]
        compression, *jacobian = linear_rows(delta, rows[:, 0], rows[:, 1:]).T
        force = np.interp(compression, self.force[:, 0], self.force[:, 1])
        low = compression < self.force[0, 0]
        high = compression > self.force[-1, 0]
        force[low] = self.force[0, 1] * np.exp(self.low_rate * (compression[low] - self.force[0, 0]))
        force[high] = self.force[-1, 1] + self.high_slope * (compression[high] - self.force[-1, 0])
        force[(delta < rows[0, 0]) | (delta > rows[-1, 0])] = 0.
        return -np.column_stack(jacobian) * force[:, None], support


def sweep_feedforward(q, side, small):
    if small:
        return HOLDING[side]
    delta = (1 - 2 * side) * (q[:, 1] - q[:, 0])
    return HOLDING[side] * np.interp(delta, HOLDING_DELTA, HOLDING_SCALE)[:, None]


def limited_command(request, previous, q, sign, bounds):
    bounded = np.clip(request, -28., 28.)
    command = np.clip(bounded, previous - .18, previous + .18)
    delta = sign * (q[:, 1] - q[:, 0])
    outward = sign * (command[:, 1] - command[:, 0])
    blocked = ((delta >= bounds[:, 1] - .03) & (outward > 0.)
               | (delta <= bounds[:, 0] + .03) & (outward < 0.))
    command[blocked] = command[blocked].mean(axis=1, keepdims=True)
    return command


def controller_audit(capture, recovery):
    """Check gains and feedforward at the logged PD update instants."""
    changed = np.flatnonzero(np.r_[False, np.any(np.diff(capture.request, axis=0) != 0., axis=1)])
    q = capture.q[changed]
    pd = capture.kp * (capture.reference[changed] - q) - capture.kd * capture.velocity[changed]
    result = {}
    if capture.turn:
        spring, support = recovery.calculate(q, capture.side, capture.gravity_feedback[changed])
        result.update(
            pd_rmse_nm=np.sqrt(np.mean((pd - capture.pd[changed])**2, axis=0)).tolist(),
            spring_ff_rmse_nm=np.sqrt(np.mean((spring - capture.spring[changed])**2, axis=0)).tolist(),
            support_ff_rmse_nm=np.sqrt(np.mean((support - capture.gravity_effort[changed])**2, axis=0)).tolist(),
        )
        request = pd + spring + support
    else:
        request = pd + sweep_feedforward(q, capture.side, capture.small)
    result["reconstructed_request_rmse_nm"] = np.sqrt(
        np.mean((request - capture.request[changed])**2, axis=0)).tolist()
    command = limited_command(capture.request[1:], capture.command[:-1], capture.q[1:],
                              np.array([1 - 2 * capture.side]), capture.bounds[None])
    result["reconstructed_command_rmse_nm"] = np.sqrt(
        np.mean((command - capture.command[1:])**2, axis=0)).tolist()
    result["pd_update_ticks"] = int(capture.pd_update.sum())
    return result
