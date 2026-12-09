#!/usr/bin/env python3
"""Replay RMCS angle references on the suspended v2.0.2 vehicle in Isaac Sim."""
from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

import numpy as np

from replay_identification_isaac import point_world
from wheel_leg_sweep_capture import (
    CAPTURES, DT, JOINTS, PD_PERIOD_TICKS, RecoveryFeedforward, controller_audit, limited_command,
    linear_rows, read_capture, sweep_feedforward,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wheeled_tasks.chassis.full_robot_v202 import FullRobotV202, digest


PROFILE_SCHEMA = "v202-vertical-leg-sweep-profile-v1"
PRIOR = ROOT / "contracts/wheelbipe_real2sim_v3p2_20261112.json"
TRACE = ("angle", "velocity", "encoder_angle", "encoder_velocity", "request", "command", "motor_effort")


def baseline_profile():
    prior = json.loads(PRIOR.read_text())
    nominal = list(prior["leg_friction"]["nominal_nm"].values())
    timing = prior["leg_feedback"]["real_parameters"]
    return {
        "armature_kg_m2": [.015795] * 4,
        "static_friction_nm": nominal,
        "dynamic_friction_nm": nominal,
        "viscous_friction_nm_s_per_rad": [0.] * 4,
        "feedback_age_ms": [timing["feedback_age_ms"]["nominal"]] * 4,
        "velocity_filter_ms": [timing["velocity_filter_tau_ms"]["nominal"]] * 4,
        "actuation_delay_ms": [timing["actuation_delay_ms"]["nominal"]] * 4,
        "torque_time_constant_ms": [0.] * 4,
        "spring_force_scale": [1.] * 2,
        "spring_force_offset_n": [0.] * 2,
        "spring_slider_friction_n": [0.] * 2,
        "spring_slider_damping_n_s_per_m": [0.] * 2,
    }


def load_profiles(paths):
    baseline = baseline_profile()
    profiles = {"baseline": baseline}
    for path in paths:
        doc = json.loads(path.read_text())
        if doc["schema"] != PROFILE_SCHEMA or tuple(doc["joint_names"]) != JOINTS:
            raise ValueError(f"Incorrect profile schema or active joint order in {path}")
        for name, overrides in doc["variants"].items():
            if name in profiles or not name.replace("_", "").isalnum():
                raise ValueError(f"Invalid or repeated profile name {name!r}")
            if unknown := overrides.keys() - baseline.keys():
                raise ValueError(f"Unknown model fields in {name}: {sorted(unknown)}")
            profile = baseline | overrides
            for key, values in profile.items():
                values = np.asarray(values, dtype=float)
                signed_offset = key == "spring_force_offset_n"
                if (values.shape != (len(baseline[key]),) or not np.isfinite(values).all()
                        or (not signed_offset and (values < 0).any())
                        or (signed_offset and (np.abs(values) > 200.).any())
                        or (key == "spring_force_scale" and (values == 0).any())
                        or (key.endswith("_ms") and (values > 30).any())):
                    raise ValueError(f"Invalid model values for {name}/{key}")
                profile[key] = values.tolist()
            if (np.asarray(profile["static_friction_nm"]) < profile["dynamic_friction_nm"]).any():
                raise ValueError(f"Static breakaway must be at least running friction in {name}")
            profiles[name] = profile
    return profiles


class StartingGeometry:
    """An interpolated closed mechanism and its velocity tangent, used at reset."""

    def __init__(self, asset):
        lookup = json.loads((ROOT / "model/wheelbipe_port_v202/reset_kinematics.json").read_text())
        if lookup["model_spec_sha256"] != asset.spec_sha256:
            raise ValueError("Starting geometry belongs to a different vehicle")
        self.names = lookup["joint_names"]
        positions = np.asarray(lookup["positions"])
        self.nominal = np.asarray([asset.spec["nominal_joint_pos"][n] for n in self.names])
        self.columns = [np.asarray(side["joint_columns"]) for side in lookup["sides"]]
        self.motors = [[self.names.index(name) for name in JOINTS[side*2:side*2+2]] for side in range(2)]
        self.delta = [(1 - 2 * side) * (positions[:, axes[1]] - positions[:, axes[0]])
                      for side, axes in enumerate(self.motors)]
        self.tables = [positions[:, columns] for columns in self.columns]

    def position(self, q, side):
        delta = (1 - 2 * side) * (q[1] - q[0])
        if not self.delta[side][0] - .003 <= delta <= self.delta[side][-1] + .003:
            raise ValueError(f"Starting motor angles are outside the mechanism branch: {q}")
        pose = self.nominal.copy()
        pose[self.columns[side]] = linear_rows(np.array([delta]), self.delta[side], self.tables[side])[0]
        axes = self.motors[side]
        pose[axes] += q[0] - pose[axes[0]]
        pose[axes] = q
        return pose

    def state(self, q, velocity, side):
        winding = float(2 * np.pi * np.round(q[0] / (2 * np.pi)))
        q = q - winding
        pose = self.position(q, side)
        tangent = (self.position(q + velocity * 1e-4, side)
                   - self.position(q - velocity * 1e-4, side)) / 2e-4
        return pose, tangent, winding


def replay_windows(capture, fit_windows, max_seconds):
    count = len(capture.time)
    if not fit_windows:
        return [("full", slice(0, count if max_seconds is None else min(count, round(max_seconds / DT))))]
    # The small-angle sweep and repeated right-side turn never enter parameter fitting.
    if capture.label in {"right_small", "right_turn_repeat"}:
        return []
    labels = (0, 1, 3, 6, 9, 10) if capture.turn else (.5, 1.5, 2.5, 3.5, 5.5)
    windows = []
    for label in labels:
        group = np.flatnonzero(capture.group == label)
        if len(group) < 3300:
            continue
        start = int(group[0] + min(len(group) // 4, 2000))
        stop = min(int(group[-1]) + 1, start + 3400)
        if stop - start > 2600:
            windows.append((f"window_{label:g}", slice(start, stop)))
    return windows


def gravity_rotation(gravity):
    """A unit wxyz rotation that maps the measured body gravity to world -Z."""
    w = np.sqrt((1. - gravity[2]) / 2.)
    return np.r_[w, np.cross(gravity, [0., 0., -1.]) / (2. * w)]


def profile_rows(cases, key):
    return np.array([profile[key][capture.axes]
                     for _, profile, capture, _, _ in cases])


def force_table(asset):
    import torch
    from wheeled_tasks.chassis.gas_spring_compensation import GasSpringCompensation

    settings = deepcopy(asset.runtime["v5_control"]["gas_spring_compensation"])
    prior = json.loads(PRIOR.read_text())["gas_spring_plant"]
    settings.update(model_file=prior["model_path"], model_sha256=prior["model_sha256"])
    model = GasSpringCompensation(settings, root=ROOT, device="cpu", dtype=torch.float64)
    # Include every knot as well as endpoint samples so only the exponential tail
    # can differ from the original force law, by less than a millinewton.
    samples = np.linspace(float(model.geometry_compression_min), float(model.geometry_compression_max), 8193)
    knots = np.unique(np.r_[samples, model.compression.numpy()])
    force = model._evaluate_force(torch.from_numpy(knots))[0].numpy()
    return knots, force


def delayed_sample(history, delay_ms):
    # Each history sample is 1 ms. Use per-axis fractional ages without
    # quantizing the identified parameters to the physics timestep.
    low_indices = delay_ms.astype(int)
    fraction = delay_ms - low_indices
    stacked = np.stack(history)
    env = np.arange(len(delay_ms))[:, None]
    axes = np.arange(delay_ms.shape[1])[None, :]
    low = stacked[low_indices, env, axes]
    high = stacked[np.minimum(low_indices + 1, len(history) - 1), env, axes]
    return low + fraction * (high - low)


class Bench:
    def __init__(self, asset, cases):
        import torch
        import warp as wp
        import isaaclab.sim as sim
        from isaaclab.actuators import IdealPDActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab_physx.physics import PhysxCfg
        from pxr import Gf, UsdGeom, UsdPhysics

        torch.set_num_threads(2)
        self.torch = torch
        self.sim = sim.SimulationContext(sim.SimulationCfg(
            device="cpu", dt=DT, gravity=(0., 0., -9.81), render_interval=100,
            physics=PhysxCfg(solver_type=1, enable_external_forces_every_iteration=True)))
        for i, (_, _, capture, _, _) in enumerate(cases):
            env = UsdGeom.Xform.Define(self.sim.stage, f"/World/Trials/trial_{i}")
            env.AddTranslateOp().Set(Gf.Vec3d(2.5 * (i % 8), 2.5 * (i // 8), .7))
            w, x, y, z = gravity_rotation(capture.gravity)
            env.AddOrientOp().Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))

        manifest = asset.manifest
        wheel_names = ["L_joint3", "R_joint3"]
        springs = manifest["spring_joint_names"]
        passive = [name for name in manifest["tree_joint_names"]
                   if name not in (*JOINTS, *wheel_names, *springs)]

        def actuator(names, cap, damping=0.):
            return IdealPDActuatorCfg(joint_names_expr=list(names), stiffness=0., damping=damping,
                                      effort_limit=cap, effort_limit_sim=cap, velocity_limit_sim=100.,
                                      armature=0., friction=0., dynamic_friction=0., viscous_friction=0.)

        self.robot = Articulation(ArticulationCfg(
            prim_path="/World/Trials/trial_.*/Robot",
            spawn=sim.UsdFileCfg(usd_path=str(asset.bundle / manifest["usd"]),
                rigid_props=sim.RigidBodyPropertiesCfg(disable_gravity=False),
                articulation_props=sim.ArticulationRootPropertiesCfg(
                    fix_root_link=True, enabled_self_collisions=False,
                    solver_position_iteration_count=64, solver_velocity_iteration_count=16)),
            init_state=ArticulationCfg.InitialStateCfg(
                joint_pos=manifest["nominal_joint_pos"], joint_vel={".*": 0.}),
            actuators={"leg": actuator(JOINTS, 45.), "wheel": actuator(wheel_names, 4.5),
                       "spring": actuator(springs, 1500., .002), "passive": actuator(passive, 1000., .002)}))
        loops = [prim for prim in self.sim.stage.Traverse() if prim.IsA(UsdPhysics.SphericalJoint)]
        if len(loops) != 6 * len(cases) or not all(
                UsdPhysics.Joint(prim).GetExcludeFromArticulationAttr().Get() for prim in loops):
            raise RuntimeError("The USD must have six external linkage constraints per vehicle")
        self.sim.reset()
        if not self.robot.is_fixed_base or set(self.robot.joint_names) != set(manifest["tree_joint_names"]):
            raise RuntimeError("Unexpected wheel-leg articulation topology or root motion")
        order = [int(p.split("/trial_")[1].split("/")[0]) for p in self.robot.root_view.prim_paths]
        if sorted(order) != list(range(len(cases))):
            raise RuntimeError("Incorrect PhysX case order")
        self.cases = [cases[i] for i in order]
        self.env = np.arange(len(cases))[:, None]
        self.side = np.array([c.side for _, _, c, _, _ in self.cases])
        self.gravity = np.stack([c.gravity for _, _, c, _, _ in self.cases])
        self.sign = 1 - 2 * self.side
        self.leg_ids = [self.robot.joint_names.index(n) for n in JOINTS]
        self.ids = np.asarray(self.leg_ids)[self.side[:, None] * 2 + np.arange(2)]
        self.spring_ids = [self.robot.joint_names.index(n) for n in springs]
        self.compression_at_zero = np.array([asset.spec["spring_binding"][n]["compression_at_q_zero_m"]
                                             for n in springs])
        self.root_start = self.robot.data.root_link_pose_w.torch.numpy().copy()
        root = self.root_start.copy()
        root[:, :3] = 0.
        if not np.allclose(point_world(root, self.gravity), [0., 0., -1.], atol=5e-6):
            raise RuntimeError("PhysX fixture does not reproduce the recorded gravity direction")

        start = StartingGeometry(asset)
        names = [start.names.index(n) for n in self.robot.joint_names]
        initial = [start.state(c.q[ix.start], c.velocity[ix.start], c.side)
                   for _, _, c, _, ix in self.cases]
        self.winding = np.array([row[2] for row in initial])[:, None]
        position = np.stack([row[0][names] for row in initial])
        velocity = np.stack([row[1][names] for row in initial])
        self.robot.write_joint_position_to_sim_index(position=self.tensor(position))
        self.robot.write_joint_velocity_to_sim_index(velocity=self.tensor(velocity))
        self.robot.reset()
        self.robot.update(DT)
        initial_native = self.robot.data.joint_pos.torch.numpy()[self.env, self.ids]
        initial_named = np.stack([c.q[ix.start] for _, _, c, _, ix in self.cases]) - self.winding
        turn_offsets = np.round((initial_named - initial_native) / (2 * np.pi))
        self.winding = self.winding + (2 * np.pi) * turn_offsets
        if not np.allclose(initial_native + (2 * np.pi) * turn_offsets, initial_named, atol=1e-5):
            raise RuntimeError("Initial PhysX motor angles differ from the capture")

        def leg_parameter(key):
            # Inactive-leg joints use the same per-motor profile.
            return np.asarray([row[1][key] for row in self.cases], dtype=np.float32)

        armature = leg_parameter("armature_kg_m2")
        static = leg_parameter("static_friction_nm")
        dynamic = leg_parameter("dynamic_friction_nm")
        viscous = leg_parameter("viscous_friction_nm_s_per_rad")
        self.robot.write_joint_armature_to_sim_index(armature=self.tensor(armature), joint_ids=self.leg_ids)
        self.robot.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=self.tensor(static), joint_dynamic_friction_coeff=self.tensor(dynamic),
            joint_viscous_friction_coeff=self.tensor(viscous), joint_ids=self.leg_ids)
        slider_friction = leg_parameter("spring_slider_friction_n")
        slider_damping = leg_parameter("spring_slider_damping_n_s_per_m")
        self.robot.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=self.tensor(slider_friction),
            joint_dynamic_friction_coeff=self.tensor(slider_friction),
            joint_viscous_friction_coeff=self.tensor(slider_damping),
            joint_ids=self.spring_ids)
        armature_readback = wp.to_torch(self.robot.root_view.get_dof_armatures()).numpy()[:, self.leg_ids]
        friction_readback = wp.to_torch(self.robot.root_view.get_dof_friction_properties()).numpy()
        friction_leg = friction_readback[:, self.leg_ids]
        if (not np.allclose(armature_readback, armature, atol=1e-7)
                or not np.allclose(friction_leg, np.stack([static, dynamic, viscous], axis=-1), atol=1e-7)
                or not np.allclose(
                    friction_readback[:, self.spring_ids],
                    np.stack([slider_friction, slider_friction, slider_damping], axis=-1),
                    atol=1e-7)):
            raise RuntimeError("PhysX readback differs from requested physical profile")
        self.readback = {"armature_kg_m2": armature_readback.tolist(),
                         "static_dynamic_viscous_friction": friction_leg.tolist(),
                         "slider_static_dynamic_viscous_friction": friction_readback[:, self.spring_ids].tolist(),
                         "body_gravity_unit": self.gravity.tolist()}
        self.force_knots, self.force_newtons = force_table(asset)
        self.constraints = [
            ([self.robot.body_names.index(row["body0"]), self.robot.body_names.index(row["body1"])],
             np.array([row["local_pos0_m"], row["local_pos1_m"]]))
            for row in asset.spec["constraints"]
        ]

    def tensor(self, value):
        return self.torch.as_tensor(value, device="cpu", dtype=self.torch.float32)

    def linkage_gaps(self):
        pose = self.robot.data.body_link_pose_w.torch.numpy()
        return np.stack([np.linalg.norm(np.diff(point_world(pose[:, ids], local), axis=1)[:, 0], axis=1)
                         for ids, local in self.constraints]).max(axis=0)

    def run(self, recovery):
        length = max(ix.stop - ix.start for _, _, _, _, ix in self.cases)
        count = len(self.cases)
        reference = np.empty((length, count, 2))
        updates = np.empty((length, count), dtype=bool)
        imu_gravity = np.empty((length, count, 3))
        for i, (_, _, capture, _, ix) in enumerate(self.cases):
            ref = capture.reference[ix]
            reference[:len(ref), i] = ref
            reference[len(ref):, i] = ref[-1]
            updates[:len(ref), i] = capture.pd_update[ix]
            updates[len(ref):, i] = np.arange(length - len(ref)) % PD_PERIOD_TICKS == 0
            imu_gravity[:len(ref), i] = capture.gravity_feedback[ix]
            imu_gravity[len(ref):, i] = capture.gravity_feedback[ix.stop - 1]
        active_lengths = np.array([ix.stop - ix.start for _, _, _, _, ix in self.cases])
        kp = np.stack([c.kp for _, _, c, _, _ in self.cases])
        kd = np.stack([c.kd for _, _, c, _, _ in self.cases])
        bounds = np.stack([c.bounds for _, _, c, _, _ in self.cases])
        feedback_age = profile_rows(self.cases, "feedback_age_ms")
        command_delay = profile_rows(self.cases, "actuation_delay_ms")

        def decay(key):
            return np.exp(-1. / np.maximum(profile_rows(self.cases, key), 1e-12))

        velocity_decay, torque_decay = decay("velocity_filter_ms"), decay("torque_time_constant_ms")
        spring_scale = np.stack([row[1]["spring_force_scale"] for row in self.cases])
        spring_offset = np.stack([row[1]["spring_force_offset_n"] for row in self.cases])
        delays = int(np.ceil(max(feedback_age.max(), command_delay.max()))) + 1
        previous_raw_q = self.robot.data.joint_pos.torch.numpy()[self.env, self.ids]
        velocity_filtered = np.stack([c.velocity[ix.start] for _, _, c, _, ix in self.cases])
        last_command = np.stack([c.command[max(0, ix.start - 1)] for _, _, c, _, ix in self.cases])
        request = np.stack([c.request[max(0, ix.start - 1)] for _, _, c, _, ix in self.cases])
        q_history = deque([previous_raw_q + self.winding] * delays, maxlen=delays)
        velocity_history = deque([velocity_filtered] * delays, maxlen=delays)
        motor_history = deque([last_command] * delays, maxlen=delays)
        motor_effort = last_command.copy()

        sweep = [(np.flatnonzero([c.side == side and not c.turn and c.small == small
                                 for _, _, c, _, _ in self.cases]), side, small)
                 for side in range(2) for small in (False, True)]
        turn = [(np.flatnonzero([c.side == side and c.turn for _, _, c, _, _ in self.cases]), side)
                for side in range(2)]
        sweep = [(ix, side, small) for ix, side, small in sweep if len(ix)]
        turn = [(ix, side) for ix, side in turn if len(ix)]
        effort_tensor = self.torch.zeros((count, len(self.robot.joint_names)), dtype=self.torch.float32)
        efforts = effort_tensor.numpy()
        force = np.empty((count, 2), dtype=np.float32)
        trace = np.empty((length, count, 2 * len(TRACE)), dtype=np.float32)
        max_gap = self.linkage_gaps()
        if np.any(max_gap > .00015):
            raise RuntimeError(f"Initial linkage gap exceeds 0.15 mm: {max_gap.max()}")
        started = time.monotonic()
        for step in range(length):
            whole_q = self.robot.data.joint_pos.torch.numpy()
            raw_q = whole_q[self.env, self.ids]
            dq = self.robot.data.joint_vel.torch.numpy()[self.env, self.ids]
            jump = raw_q - previous_raw_q
            self.winding -= (2 * np.pi) * np.round(jump / (2 * np.pi))
            previous_raw_q = raw_q
            q = raw_q + self.winding
            velocity_filtered = velocity_decay * velocity_filtered + (1. - velocity_decay) * dq
            q_history.appendleft(q)
            velocity_history.appendleft(velocity_filtered)
            feedback_q = delayed_sample(q_history, feedback_age)
            feedback_dq = delayed_sample(velocity_history, feedback_age)
            updated = updates[step]
            if updated.any():
                request[updated] = (kp[updated] * (reference[step, updated] - feedback_q[updated])
                                    - kd[updated] * feedback_dq[updated])
                for group, side, small in sweep:
                    ix = group[updated[group]]
                    if len(ix):
                        request[ix] += sweep_feedforward(feedback_q[ix], side, small)
                for group, side in turn:
                    ix = group[updated[group]]
                    if len(ix):
                        spring_ff, support_ff = recovery.calculate(feedback_q[ix], side, imu_gravity[step, ix])
                        request[ix] += spring_ff + support_ff
            last_command = limited_command(request, last_command, feedback_q, self.sign, bounds)
            motor_history.appendleft(last_command)
            delayed = delayed_sample(motor_history, command_delay)
            motor_effort = torque_decay * motor_effort + (1. - torque_decay) * delayed
            compression = self.compression_at_zero - whole_q[:, self.spring_ids]
            force[:] = spring_scale * np.interp(compression, self.force_knots, self.force_newtons) + spring_offset
            efforts[self.env, self.ids] = motor_effort
            efforts[:, self.spring_ids] = force
            self.robot.set_joint_effort_target_index(target=effort_tensor)
            self.robot.write_data_to_sim()
            trace[step] = np.concatenate(
                [q, dq, feedback_q, feedback_dq, request, last_command, motor_effort], axis=1)
            self.sim.step(render=False)
            self.robot.update(DT)
            if step % 100 == 0:
                max_gap = np.maximum(max_gap, np.where(step < active_lengths, self.linkage_gaps(), 0.))
                invalid = np.flatnonzero((~np.isfinite(trace[step])).any(axis=1))
                if len(invalid):
                    i = invalid[0]
                    name, _, capture, window, _ = self.cases[i]
                    raise RuntimeError(
                        f"{name}/{capture.label}/{window} diverged at {step}: "
                        f"q={q[i]}, dq={dq[i]}, ref={reference[step, i]}, "
                        f"effort={motor_effort[i]}, gap={max_gap[i]}")
            if step and step % 20000 == 0:
                print(f"{step}/{length} PhysX steps, {count} vehicles, {time.monotonic()-started:.1f} s", flush=True)
        if not np.isfinite(trace).all():
            raise RuntimeError("Nonfinite native trajectory")
        max_root_delta = np.abs(self.robot.data.root_link_pose_w.torch.numpy() - self.root_start).max()
        if max_root_delta > 1e-6:
            raise RuntimeError(f"Fixture moved by {max_root_delta}")
        return trace, max_gap, float(max_root_delta)


def frequency_rows(capture, indices, simulated):
    if capture.turn:
        return []
    dt = capture.time[indices]
    rows = []
    for frequency in np.unique(capture.group[indices]):
        window = np.flatnonzero(capture.group[indices] == frequency)
        time = dt[window]
        window = window[(time >= time[0] + .45) & (time <= time[-1] - .15)]
        if len(window) < round(1.75 / (frequency * DT)):
            continue
        phase = 2 * np.pi * frequency * dt[window]
        design = np.column_stack((np.ones(len(window)), np.cos(phase), np.sin(phase)))
        signals = np.c_[capture.reference[indices][window], capture.q[indices][window], simulated[window]]
        _, cosine, sine = np.linalg.lstsq(design, signals, rcond=None)[0]
        amplitudes = np.hypot(cosine, sine).reshape(3, 2)
        phases = np.angle(cosine - 1j * sine).reshape(3, 2)
        relative_db = 20. * np.log10(np.maximum(amplitudes, 1e-8) / np.maximum(amplitudes[0], 1e-8))
        relative_phase_deg = np.rad2deg(np.angle(np.exp(1j * (phases - phases[0]))))
        rows.append(dict(frequency_hz=float(frequency), samples=int(len(window)),
            measured_gain_db=relative_db[1].tolist(), simulated_gain_db=relative_db[2].tolist(),
            measured_phase_deg=relative_phase_deg[1].tolist(), simulated_phase_deg=relative_phase_deg[2].tolist(),
            measured_amplitude_deg=np.rad2deg(amplitudes[1]).tolist(),
            simulated_amplitude_deg=np.rad2deg(amplitudes[2]).tolist()))
    return rows


def save_case(output, case, trace, gap):
    variant, _, capture, window, indices = case
    count = indices.stop - indices.start
    trace = trace[:count]
    sampled = {key: trace[:, 2*i:2*i+2] for i, key in enumerate(TRACE)}
    length = len(trace)
    trim = min(400, length // 5)
    error = sampled["encoder_angle"] - capture.q[indices]
    velocity_error = sampled["encoder_velocity"] - capture.velocity[indices]
    request_error = sampled["request"] - capture.request[indices]
    command_error = sampled["command"] - capture.command[indices]
    path = output / variant / f"{capture.label}_{window}.npz"
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, time_s=capture.time[indices], tick=capture.tick[indices],
                        group=capture.group[indices], measured_angle=capture.q[indices],
                        measured_velocity=capture.velocity[indices], measured_command=capture.command[indices],
                        measured_request=capture.request[indices], measured_torque=capture.torque[indices],
                        target=capture.reference[indices], **sampled)
    return dict(variant=variant, capture=capture.label, window=window, flat_trace=str(path.relative_to(output)),
        axis_rmse_deg=np.rad2deg(np.sqrt(np.mean(error[trim:] ** 2, axis=0))).tolist(),
        mean_error_deg=np.rad2deg(np.mean(error[trim:], axis=0)).tolist(),
        velocity_rmse_rad_s=np.sqrt(np.mean(velocity_error[trim:] ** 2, axis=0)).tolist(),
        command_rmse_nm=np.sqrt(np.mean(command_error[trim:] ** 2, axis=0)).tolist(),
        request_rmse_nm=np.sqrt(np.mean(request_error[trim:] ** 2, axis=0)).tolist(),
        peak_joint_speed_rad_s=np.max(np.abs(sampled["velocity"]), axis=0).tolist(),
        max_sampled_linkage_gap_m=float(gap), samples=length, unscored_start_samples=trim,
        frequency_response=frequency_rows(capture, indices, sampled["encoder_angle"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rmcs", type=Path, default=ROOT.parent / "RMCS")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--captures", nargs="+", choices=tuple(CAPTURES), default=list(CAPTURES))
    parser.add_argument("--profile", type=Path, action="append", default=[])
    parser.add_argument("--fit-windows", action="store_true")
    parser.add_argument("--max-seconds", type=float)
    args = parser.parse_args()
    if len(set(args.captures)) != len(args.captures):
        parser.error("Each capture may appear once")
    if args.max_seconds is not None and (args.fit_windows or not .02 <= args.max_seconds):
        parser.error("--max-seconds requires at least .02 seconds and full-window mode")
    args.output = args.output.resolve()
    recovery = RecoveryFeedforward(args.rmcs)
    captures = [read_capture(args.rmcs, label) for label in args.captures]
    profiles = load_profiles(args.profile)
    asset = FullRobotV202()
    windows = [(c, label, ix) for c in captures for label, ix in replay_windows(
        c, args.fit_windows, args.max_seconds)]
    if not windows:
        parser.error("No replay windows selected")
    cases = [(name, profile, c, label, ix) for name, profile in profiles.items() for c, label, ix in windows]
    args.output.mkdir(parents=True, exist_ok=False)
    manifest_path = asset.bundle / "manifest.json"
    summary = dict(status="prepared", engine="Isaac Sim PhysX CPU", physics_dt_s=DT,
        controller_pd_hz=round(1 / (PD_PERIOD_TICKS * DT)), torque_submission_hz=round(1 / DT),
        asset=str(asset.bundle / asset.manifest["usd"]), asset_manifest_sha256=digest(manifest_path),
        recovery_geometry_sha256=digest(recovery.path), profiles=profiles, joint_order=list(JOINTS),
        fit_windows=args.fit_windows, cap_nm=28., slew_limit_nm_per_s=180.,
        captures=[dict(label=c.label, filename=c.path.name, sha256=digest(c.path),
            actual_side=("left", "right")[c.side], samples=len(c.time),
            logged_duration_s=float(c.time[-1]), nominal_duration_s=(len(c.time)-1)*DT,
            malformed_lines=c.malformed_lines, kp=c.kp.tolist(), kd=c.kd.tolist(),
            gravity_body=c.gravity.tolist(), turn=c.turn, **controller_audit(c, recovery))
            for c in captures],
        versions={n: importlib.metadata.version(n) for n in ("isaacsim", "isaaclab", "isaaclab-physx")},
        scores=[])
    summary_path = args.output / "summary.json"

    def save_summary():
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

    started, launcher = time.monotonic(), None
    save_summary()
    try:
        from isaaclab.app import AppLauncher
        launcher = AppLauncher(dict(headless=True, device="cpu", enable_cameras=False))
        bench = Bench(asset, cases)
        summary.update(status="running", native_readback=bench.readback,
            native_case_order=[(name, c.label, window) for name, _, c, window, _ in bench.cases])
        save_summary()
        trace, gap, root_delta = bench.run(recovery)
        for i, case in enumerate(bench.cases):
            result = save_case(args.output, case, trace[:, i], gap[i])
            summary["scores"].append(result)
            print(result["variant"], result["capture"], result["window"],
                  np.round(result["axis_rmse_deg"], 3), flush=True)
        summary.update(status="completed", max_root_pose_change=root_delta, runtime_s=time.monotonic()-started)
    except BaseException as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save_summary()
        if launcher is not None:
            launcher.app.close()


if __name__ == "__main__":
    main()
