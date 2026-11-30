"""Read the RMCS joint sweep contract and preserve the independent sample clocks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter
import yaml


SWEEP = "/wheel_leg/sweep/"
MODES = {14: "common", 15: "knee", 16: "coupled"}
VARIANTS = {14: ("folded", "middle", "extended"), 15: ("fixed_hip",), 16: ("same_sign", "opposite_sign")}
MIN_SPEED_RAD_S = {14: (.20, 1.20, 2.40), 15: (.32, 1.28, 3.60), 16: (.32, 1.28, 3.60)}
MIN_HIGH_ROD_SPEED_M_S = .15


def sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest(source)


def _digest(source):
    checksum = hashlib.sha256()
    for block in iter(lambda: source.read(1024 * 1024), b""):
        checksum.update(block)
    return checksum.hexdigest()


def previous_samples(stamps, query):
    return (np.searchsorted(stamps, query, side="right") - 1).clip(0, len(stamps) - 1)


def new_samples(sequence, stamps):
    ix = np.flatnonzero((sequence > 0) & np.r_[True, np.diff(sequence) != 0])
    if len(ix) < 2 or np.any(np.diff(sequence[ix]) <= 0) or np.any(np.diff(stamps[ix]) <= 0):
        raise ValueError("Missing, repeated or nonmonotonic event stream")
    return ix


def encoder_kinematics(q, times, *, window_s=.025):
    dt = times[1] - times[0]
    window = max(7, 2 * int(window_s / (2 * dt) + 1e-8) + 1)
    if len(times) < window or not np.allclose(np.diff(times), dt, atol=1.e-8, rtol=0):
        raise ValueError("Position derivative requires a sufficiently long uniform grid")
    return tuple(savgol_filter(q, window, 3, deriv=order, delta=dt, axis=0) for order in (0, 1, 2))


def read_columns(path, fields, *, legacy=False):
    with Path(path).open(encoding="utf-8-sig") as source:
        header = source.readline().strip().split(",")
        if len(header) != len(set(header)) or any(name not in header for name in fields):
            raise ValueError(f"Missing/duplicate CSV columns: {sorted(set(fields) - set(header))}")

        def rows():
            for line, text in enumerate(source, 2):
                if text.count(",") == len(header) - 1:
                    yield text
                elif legacy and not text.endswith("\n") and not source.read(1):
                    break
                else:
                    raise ValueError(f"Incomplete CSV row {line}")

        return np.loadtxt(rows(), delimiter=",", usecols=[header.index(name) for name in fields],
                          dtype=[(name, dtype) for name, dtype in fields.items()], ndmin=1)


class Recording:
    def __init__(self, directory, *, legacy_side=None, legacy_gravity=None):
        self.directory = Path(directory)
        self.manifest, self.parameters = {}, {}
        self.legacy = legacy_side is not None
        if self.legacy:
            self.path, self.side = self.directory, legacy_side
            self.gravity = np.asarray(legacy_gravity, dtype=float)
            self.fixture, self.split = "legacy", "diagnostic"
        else:
            manifest_file = self.directory / "manifest.json"
            self.manifest = m = json.loads(manifest_file.read_text())
            self.manifest_sha256 = sha256(manifest_file)
            if (m["schema"] != "wheel_leg_collection_v1" or m["project"] != "damping"
                    or m["excitation_revision"] != 10 or m.get("raw_csv") != "raw.csv"
                    or m.get("parameters") != "parameters.yaml"):
                raise ValueError("Expected an RMCS revision 10 collection manifest")
            parameters = self.directory / m["parameters"]
            if sha256(parameters) != m["parameters_sha256"]:
                raise ValueError("RMCS parameter file differs from its checksum")
            self.parameters = yaml.safe_load(parameters.read_text())
            sweep = dict(self.parameters["frequency_sweep"]["ros__parameters"])
            contract = sweep.pop("joint_contract_id")
            payload = dict(self.parameters, frequency_sweep={"ros__parameters": sweep})
            frozen = {"parameters": payload, "source_sha256": m["source_sha256"],
                      "built_library_sha256": m["built_library_sha256"], "rig": m["rig"]}
            fingerprint = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
            if (fingerprint != m["contract_sha256"] or contract != m["contract_id"]
                    or contract != int(fingerprint[:15], 16)):
                raise ValueError("RMCS recording identity does not bind this contract")
            self.side, self.fixture = m["side"], m["fixture"]
            self.split, self.gravity = m["rig"]["split"], np.asarray(m["rig"]["gravity_body_m_s2"])
            if (self.side != sweep["side"] or self.fixture != sweep["joint_fixture"]
                    or self.fixture not in {"horizontal", "vertical"} or self.split not in {"fit", "validation"}
                    or sweep["joint_mode"] != 7 or m["rig"]["fixture_confirmed"] is not True
                    or sweep["joint_damping_fixture_confirmed"] is not True
                    or sweep["joint_damping_validation"] != (self.split == "validation")
                    or sweep["joint_damping_max_speed_band"] != m["rig"]["max_speed_band"]
                    or m["rig"]["max_speed_band"] not in (1, 2, 3)):
                raise ValueError("RMCS fixture, mode or holdout declaration is inconsistent")
            self.path = self.directory / m["raw_csv"]
        if (self.side not in ("left", "right") or self.gravity.shape != (3,)
                or not np.isfinite(self.gravity).all() or np.linalg.norm(self.gravity) > 10):
            raise ValueError("Expected a valid side and a body-frame gravity vector")
        if self.fixture == "vertical" and np.linalg.norm(self.gravity) < 9.6:
            raise ValueError("Vertical fixture requires measured gravity")
        self.raw_sha256 = sha256(self.path)
        self._load()

    @property
    def identity(self):
        return {"raw_sha256": self.raw_sha256, "manifest_sha256": getattr(self, "manifest_sha256", None),
                "contract_id": self.manifest.get("contract_id"), "run_id": self.run}

    def _load(self):
        sweep_int = ("state", "mode", "side", "run_id", "stage", "waveform", "reference_active",
                     "control_steady_ns", "excitation_revision", "validation", "reference_sequence",
                     "contract_id", "fixture", "completed")
        if not self.legacy:
            sweep_int += ("speed_band", "approach_direction", "drives_ready", "motion_guards_enabled")
        fields = {SWEEP + name: "i8" for name in sweep_int}
        sweep_float = ("stage_elapsed_s", "stage_duration_s", self.side + "/beta_estimate")
        if not self.legacy:
            sweep_float += ("theta_reference", "beta_reference")
        fields.update({SWEEP + name: "f8" for name in sweep_float})
        fields["/predefined/update_count"] = "i8"
        axes = [f"{self.side}_{joint}_joint" for joint in ("hip", "knee")]
        for axis in axes:
            fields.update({SWEEP + axis + "/" + name: "f8" for name in
                           ("model_angle", "model_sign", "reference", "reference_velocity", "model_velocity",
                            "probe_torque_model", "load_compensation_model")})
            fields.update({SWEEP + axis + "/" + name: "i8" for name in
                           ("saturated", "diagnostic_flags", "velocity_target_limited")})
            prefix = f"/wheel_leg/{axis}/"
            fields.update({prefix + name: "i8" for name in
                           ("feedback_sequence", "feedback_steady_ns", "tx_sequence", "tx_kind",
                            "tx_queued_steady_ns", "fault_code", "status_code")})
            fields.update({prefix + name: "f8" for name in
                           ("tau_frame_api", "torque", "temperature_rotor", "max_torque")})
        data = read_columns(self.path, fields, legacy=self.legacy)
        s = lambda name: data[SWEEP + name]
        axis_data = lambda name: np.column_stack([data[SWEEP + axis + "/" + name] for axis in axes])
        motor = lambda name: np.column_stack([data[f"/wheel_leg/{axis}/{name}"] for axis in axes])
        control_ns = s("control_steady_ns")
        self.active = (s("state") == 3) & (s("reference_active") == 1)
        selected = np.flatnonzero(self.active)
        run = np.unique(s("run_id")[selected])
        if len(run) != 1 or run[0] < 1:
            raise ValueError("Expected one contiguous started acquisition per CSV")
        if not np.isin(s("excitation_revision")[selected], (7, 8, 9) if self.legacy else (10,)).all():
            raise ValueError("Unsupported excitation revision")
        if not (s("side")[selected] == (self.side == "right")).all() or np.any(np.diff(control_ns) <= 0):
            raise ValueError("Recorded side or control timestamps are inconsistent")
        if not self.legacy:
            if (np.any(np.diff(selected) != 1) or not np.any((s("run_id") == run[0]) & (s("completed") == 1))
                    or np.any(np.diff(data["/predefined/update_count"][selected]) != 1)
                    or np.any(np.diff(control_ns[selected]) > 5_000_000)
                    or np.any(np.diff(s("stage")[selected]) > 1)
                    or np.any(np.diff(s("stage")[selected]) < 0)
                    or np.any(np.diff(s("reference_sequence")[selected]) > 1)
                    or not (s("drives_ready")[selected] == 1).all()
                    or not (s("motion_guards_enabled")[selected] == 1).all()
                    or not (s("contract_id")[selected] == self.manifest["contract_id"]).all()
                    or not (s("mode")[selected] == 7).all()
                    or not (s("fixture")[selected] == (self.fixture == "vertical")).all()
                    or not (s("validation")[selected] == (self.split == "validation")).all()):
                raise ValueError("Incomplete revision 10 run or incorrect contract/split")
        self.t = (control_ns - control_ns[0]) * 1e-9
        self.tick = data["/predefined/update_count"]
        self.run = int(run[0])
        self.stage = s("stage")
        self.elapsed, self.duration, self.beta = s("stage_elapsed_s"), s("stage_duration_s"), s(self.side + "/beta_estimate")
        self.waveform = s("waveform")
        self.band = np.zeros_like(self.stage) if self.legacy else s("speed_band")
        self.direction = np.zeros_like(self.stage) if self.legacy else s("approach_direction")
        if not self.legacy:
            self.theta_ref, self.beta_ref = s("theta_reference"), s("beta_reference")
        self.q, self.v_dm, self.ref, self.ref_v = (axis_data(name) for name in
                                                 ("model_angle", "model_velocity", "reference", "reference_velocity"))
        self.probe, self.load_effort = (axis_data(name) for name in ("probe_torque_model", "load_compensation_model"))
        self.limit = motor("max_torque")
        self.bad = (axis_data("saturated") != 0).any(1) | (axis_data("velocity_target_limited") != 0).any(1)
        self.bad |= (motor("fault_code") != 0).any(1) | (motor("status_code") != 1).any(1)
        self.bad |= ((axis_data("diagnostic_flags") & 32) != 0).any(1)
        self.temperature = motor("temperature_rotor")
        sign = axis_data("model_sign")
        self.sign = sign[selected[0]]
        if not np.isin(self.sign, (-1., 1.)).all() or not (sign[selected] == self.sign).all():
            raise ValueError("Invalid motor to model torque mapping")
        if not self.legacy:
            config = self.parameters["frequency_sweep"]["ros__parameters"]
            side_index = 0 if self.side == "left" else 2
            if not np.array_equal(self.sign, config["model_sign"][side_index:side_index+2]):
                raise ValueError("Recorded torque signs differ from the frozen YAML")
        self.t_fb, self.t_tx, self.tau, self.tau_feedback, self.q_fb, self.v_fb = [], [], [], [], [], []
        self.fb_rows, self.tx_rows = [], []
        for i in range(2):
            fseq, tseq = motor("feedback_sequence")[:, i], motor("tx_sequence")[:, i]
            fns, tns = motor("feedback_steady_ns")[:, i], motor("tx_queued_steady_ns")[:, i]
            ix = new_samples(fseq, fns)
            tx = new_samples(tseq, tns)
            tx = tx[motor("tx_kind")[tx, i] == 1]
            tf, tt = (fns[ix] - control_ns[0]) * 1e-9, (tns[tx] - control_ns[0]) * 1e-9
            if len(tx) < 2 or not np.isfinite(motor("tau_frame_api")[tx, i]).all():
                raise ValueError("Insufficient encoded torque frames")
            self.t_fb.append(tf)
            self.t_tx.append(tt)
            self.fb_rows.append(ix)
            self.tx_rows.append(tx)
            self.q_fb.append(self.q[ix, i])
            self.v_fb.append(self.v_dm[ix, i])
            self.tau.append(motor("tau_frame_api")[tx, i] * self.sign[i])
            self.tau_feedback.append(motor("torque")[ix, i] * self.sign[i])
            if not self.legacy:
                self.bad |= np.r_[False, np.diff(fseq) > 1] | np.r_[False, np.diff(tseq) > 1]
                self.bad |= (fns <= 0) | (control_ns - fns < 0) | (control_ns - fns > 8_000_000)

    def stages(self):
        for number in np.unique(self.stage[self.active]):
            ix = np.flatnonzero(self.active & (self.stage == number))
            if len(ix) < 30 or np.any(np.diff(ix) != 1):
                continue
            start, end = self.t[ix[[0, -1]]]
            tail = self.duration[ix[0]] - self.elapsed[ix[-1]]
            issues = []
            if self.elapsed[ix[0]] > .01 or not 0 <= tail <= .02:
                issues.append("incomplete_stage")
            if np.any(np.diff(self.tick[ix]) != 1) or np.max(np.diff(self.t[ix])) > .005:
                issues.append("control_gap")
            for stamps, maximum, name in ((self.t_fb, .007, "feedback_gap"), (self.t_tx, .007, "tx_gap")):
                if any(np.diff(np.r_[start, t[(t > start) & (t < end)], end]).max() > maximum for t in stamps):
                    issues.append(name)
            if self.bad[ix].any():
                issues.append("saturated_or_faulted")
            if not np.isfinite(np.c_[self.q[ix], self.v_dm[ix], self.ref[ix], self.ref_v[ix], self.probe[ix],
                                     self.limit[ix], self.beta[ix], self.temperature[ix]]).all():
                issues.append("nonfinite_sample")
            elif np.any(np.abs(np.diff(self.q[ix], axis=0)) > .08):
                issues.append("angle_discontinuity")
            if np.ptp(self.temperature[ix], axis=0).max() > 5.:
                issues.append("temperature_drift")
            waveform = int(self.waveform[ix[0]])
            if any(np.ptp(values[ix]) for values in (self.waveform, self.band, self.direction, self.duration)):
                issues.append("stage_metadata_changed")
            variant = None
            if not self.legacy and waveform in MODES:
                variant = self._variant(waveform, ix)
                if variant is None:
                    issues.append("reference_motion_mismatch")
            yield {"id": int(number), "waveform": waveform, "band": int(self.band[ix[0]]),
                   "direction": int(self.direction[ix[0]]), "variant": variant, "issues": issues,
                   "start": start, "end": end,
                   "rotor_temperature_c": np.median(self.temperature[ix], axis=0).tolist()}

    def _variant(self, waveform, ix):
        theta, beta = self.theta_ref[ix], self.beta_ref[ix]
        if not np.isfinite(np.c_[theta, beta]).all():
            return None
        delta_theta, delta_beta = theta[-1] - theta[0], beta[-1] - beta[0]
        expected_direction = self.direction[ix[0]]
        if waveform == 14:
            config = self.parameters["frequency_sweep"]["ros__parameters"]
            lo, hi = config["joint_damping_beta_deg"]
            centers = np.deg2rad([lo, (lo + hi) / 2., hi])
            offsets = np.abs(centers - beta[0])
            if np.min(offsets) < 1e-5 and np.ptp(beta) < 1e-5 and delta_theta * expected_direction > .2:
                return VARIANTS[waveform][int(np.argmin(offsets))]
        elif delta_beta * expected_direction > .15:
            if waveform == 15 and np.ptp(theta) < 1e-5:
                return "fixed_hip"
            if waveform == 16 and abs(delta_theta) > .025:
                return "same_sign" if delta_theta * delta_beta > 0. else "opposite_sign"
        return None

    def measured(self, times):
        return np.column_stack([np.interp(times, t, q) for t, q in zip(self.t_fb, self.q_fb)])

    def encoded_effort(self, times):
        return np.column_stack([u[previous_samples(t, times)] for t, u in zip(self.t_tx, self.tau)])

    def initial_state(self, row):
        values = []
        for axis, (stamps, positions) in enumerate(zip(self.t_fb, self.q_fb)):
            t = self.t[row]
            prior = (stamps <= t) & (stamps >= t - .030) & np.isfinite(positions)
            if prior.sum() >= 4:
                values.append(np.polynomial.polynomial.polyfit(stamps[prior] - t, positions[prior], 1))
            else:
                values.append([self.q[row, axis], self.v_dm[row, axis]])
        q, dq = np.asarray(values).T
        if not np.isfinite(np.r_[q, dq]).all():
            raise ValueError("Replay needs finite initial encoder measurements")
        return q, dq

    def kinematics(self, times, *, window_s=.025):
        """Derivatives from independent encoder positions on a uniform analysis grid."""
        return encoder_kinematics(self.measured(times), times, window_s=window_s)


class Linkage:
    """Differentiable closed-chain coordinates from the authenticated CAD reset table."""

    def __init__(self, asset, table, side):
        if table["model_spec_sha256"] != asset.spec_sha256:
            raise ValueError("Sweep geometry and full-vehicle asset hashes differ")
        self.names = table["joint_names"]
        self.side = 0 if side == "left" else 1
        self.sign = 1 if self.side == 0 else -1
        row = table["sides"][self.side]
        self.columns = row["joint_columns"]
        self.active = [self.names.index(name) for name in row["active_pair"]]
        self.slider = self.names.index(asset.manifest["spring_joint_names"][self.side])
        self.knee = self.names.index("L_joint2" if self.side == 0 else "R_jonit2")
        self.compression_zero = asset.spec["spring_binding"][self.names[self.slider]]["compression_at_q_zero_m"]
        self.knee_zero = asset.spec["passive_knee_zero_inner_rad"][self.names[self.knee]]
        self.nominal = np.array([asset.manifest["nominal_joint_pos"][name] for name in self.names])
        q = np.asarray(table["positions"])
        delta = self.sign * (q[:, self.active[1]] - q[:, self.active[0]])
        if np.any(np.diff(delta) <= 0):
            raise ValueError("CAD relative coordinates must be ordered")
        self.delta_bounds = delta[[0, -1]]
        self.spline = CubicSpline(delta, q, axis=0, extrapolate=False)

    def state(self, q, dq=None, ddq=None):
        delta = self.sign * (q[..., 1] - q[..., 0])
        if np.any(delta < self.delta_bounds[0] - .002) or np.any(delta > self.delta_bounds[1] + .002):
            raise ValueError("Motor position leaves calibrated CAD assembly branch")
        delta = np.clip(delta, *self.delta_bounds)
        positions = np.broadcast_to(self.nominal, (*delta.shape, len(self.names))).copy()
        base = self.spline(delta)
        positions[..., self.columns] = base[..., self.columns]
        positions[..., self.active] = q
        tangent = np.zeros((*delta.shape, len(self.names), 2))
        slope = self.spline(delta, 1)[..., self.columns] * self.sign
        tangent[..., self.columns, 0], tangent[..., self.columns, 1] = -slope, slope
        tangent[..., self.active, :] = np.eye(2)
        if dq is None:
            return positions, tangent
        velocity = np.einsum("...ij,...j->...i", tangent, dq)
        if ddq is None:
            return positions, velocity
        acceleration = np.einsum("...ij,...j->...i", tangent, ddq)
        relative_speed = dq[..., 1] - dq[..., 0]
        curvature = self.spline(delta, 2)
        curvature[..., self.active] = 0
        acceleration[..., self.columns] += curvature[..., self.columns] * relative_speed[..., None] ** 2
        return positions, velocity, acceleration, tangent

    def spring(self, q, dq):
        position, tangent = self.state(q)
        return (self.compression_zero - position[..., self.slider],
                -np.einsum("...i,...i->...", tangent[..., self.slider, :], dq),
                tangent[..., self.slider, :])

    def beta(self, q):
        return self.knee_zero + self.sign * self.state(q)[0][..., self.knee]
