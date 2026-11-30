#!/usr/bin/env python3
"""Replay RMCS leg damping sweeps in a fixed-base, contact-free Isaac fixture."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wheeled_tasks.wheelbipe_port.damping_fit import (
    BASELINE, ELASTIC_BASELINE, TABLE, baseline_axis, baseline_plant, gas_damping, motor_loss,
    read_candidate, stage_response,
)
from wheeled_tasks.wheelbipe_port.damping_recording import Linkage, MODES, Recording, previous_samples, sha256
from wheeled_tasks.wheelbipe_port.damping_replay import (
    Cascade, build_replay_config, coverage_gate, resampled_stage, score_stage,
)


class Fixture:
    def __init__(self, asset, gravity, device, dt):
        import torch
        import warp as wp
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import IdealPDActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab_physx.physics import PhysxCfg
        from pxr import UsdPhysics

        self.torch, self.device = torch, device
        self.dt = dt
        sim_utils.create_new_stage()
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            device=device, dt=self.dt, render_interval=100, gravity=tuple(gravity),
            physics=PhysxCfg(solver_type=1, enable_external_forces_every_iteration=True)))
        manifest, spec = asset.manifest, asset.spec
        springs = manifest["spring_joint_names"]
        names = manifest["tree_joint_names"]
        active = manifest["control_joint_names"]
        by_name = {row["name"]: row for row in spec["joints"]}

        def actuator(names, cap, damping):
            return IdealPDActuatorCfg(joint_names_expr=names, stiffness=0., damping=damping,
                effort_limit=cap, effort_limit_sim=cap, armature=0., friction=0., dynamic_friction=0.,
                viscous_friction=0., velocity_limit_sim={n: float(by_name[n]["limit"]["velocity"]) for n in names})

        self.robot = Articulation(ArticulationCfg(prim_path="/World/Robot",
            spawn=sim_utils.UsdFileCfg(usd_path=str(asset.bundle / manifest["usd"]),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=True,
                    enabled_self_collisions=False, solver_position_iteration_count=64,
                    solver_velocity_iteration_count=32)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0., 0., 2.),
                joint_pos=manifest["nominal_joint_pos"], joint_vel={".*": 0.}),
            actuators={"active": actuator(active, 100., 0.), "spring": actuator(springs, 1500., .002),
                       "passive": actuator([n for n in names if n not in active + springs], 100., .002)},
            soft_joint_pos_limit_factor=1.))
        loops = [p for p in self.sim.stage.Traverse() if p.IsA(UsdPhysics.SphericalJoint)]
        if len(loops) != 6 or not all(UsdPhysics.Joint(p).GetExcludeFromArticulationAttr().Get() for p in loops):
            raise RuntimeError("Expected six external spherical closures in the native fixture")
        self.sim.reset()
        self.robot.update(0.)
        if (not self.robot.is_fixed_base or set(self.robot.joint_names) != set(names)
                or set(self.robot.body_names) != set(manifest["rigid_body_names"])):
            raise RuntimeError("Native fixture differs from the sealed asset topology")
        self.names = self.robot.joint_names
        self.spring_ids = [self.names.index(n) for n in springs]
        self.s0 = self.tensor([spec["spring_binding"][n]["compression_at_q_zero_m"] for n in springs])
        self.effort = self.tensor(np.zeros((1, len(names))))
        friction = wp.to_torch(self.robot.root_view.get_dof_friction_properties()).cpu().numpy()
        armature = wp.to_torch(self.robot.root_view.get_dof_armatures()).cpu().numpy()
        if np.any(friction) or np.any(armature):
            raise RuntimeError("Native armature/friction would duplicate the explicit plant")
        constraints = spec["constraints"]
        self.local0 = self.tensor([r["local_pos0_m"] for r in constraints])
        self.local1 = self.tensor([r["local_pos1_m"] for r in constraints])
        self.body0 = [self.robot.body_names.index(r["body0"]) for r in constraints]
        self.body1 = [self.robot.body_names.index(r["body1"]) for r in constraints]
        self.state_writes = 0

    def tensor(self, value):
        return self.torch.as_tensor(value, device=self.device, dtype=self.torch.float32)

    def motion(self):
        return self.robot.data.joint_pos.torch[0], self.robot.data.joint_vel.torch[0]

    def closure_gap(self):
        from isaaclab.utils.math import quat_apply

        positions = self.robot.data.body_pos_w.torch[0]
        quaternions = self.robot.data.body_quat_w.torch[0]
        p0 = positions[self.body0] + quat_apply(quaternions[self.body0], self.local0)
        p1 = positions[self.body1] + quat_apply(quaternions[self.body1], self.local1)
        return float((p0 - p1).norm(dim=-1).max())

    def initialize(self, linkage, q, dq, params, transmission_cfg):
        import warp as wp

        indices = [linkage.names.index(n) for n in self.names]
        position, velocity = linkage.state(q, dq)
        self.robot.reset()
        self.robot.write_joint_position_to_sim_index(position=self.tensor(position[None, indices]))
        self.robot.write_joint_velocity_to_sim_index(velocity=self.tensor(velocity[None, indices]))
        self.robot.update(0.)
        self.state_writes += 1
        self.linkage = linkage
        self.active = [self.names.index(linkage.names[i]) for i in linkage.active]
        self.transmission = None
        armature = self.tensor([params["armature_kg_m2"]])
        if transmission_cfg is not None:
            from wheeled_tasks.wheelbipe_port.leg_transmission import LegTransmission

            self.transmission = LegTransmission(
                armature, self.tensor(transmission_cfg["rotor_fraction"]),
                self.tensor(transmission_cfg["stiffness_nm_rad"]), self.tensor(transmission_cfg["damping_nm_s_rad"]),
                self.dt, backlash_rad=self.tensor(np.deg2rad(transmission_cfg["backlash_total_deg"])))
            armature = self.transmission.native_armature
        self.robot.write_joint_armature_to_sim_index(armature=armature, joint_ids=self.active)
        readback = wp.to_torch(self.robot.root_view.get_dof_armatures())[:, self.active]
        if not self.torch.allclose(readback, armature.to(readback), atol=1e-7, rtol=0.):
            raise RuntimeError("Native armature does not match the replay case")
        self.knee = self.names.index(linkage.names[linkage.knee])

    def step(self, motor, params, gas):
        q, dq = self.motion()
        selected = self.linkage.side
        compression = self.s0 - q[self.spring_ids]
        compression_speed = -dq[self.spring_ids]
        force = gas.physical_force(compression[None])[0]
        speed = float(compression_speed[selected])
        drag = gas_damping(params["gas_viscous_n_s_m"], params["gas_quadratic_n_s2_m2"], np.asarray(speed))
        force[selected] += float(drag)
        link_speed = dq[self.active]
        reaction = self.tensor(motor)
        if self.transmission is not None:
            reaction = self.transmission.step(q[None, self.active], link_speed[None], reaction[None])[0]
        loss = self.tensor(motor_loss(params, link_speed.cpu().numpy()))
        self.effort.zero_()
        self.effort[0, self.active] = reaction - loss
        self.effort[0, self.spring_ids] = force
        if not bool(self.torch.isfinite(self.effort).all()) or bool(
                (self.effort[0, self.active].abs() >= 100.).any() or (force.abs() >= 1500.).any()):
            raise ValueError("Replay exceeded the native actuator headroom")
        self.robot.set_joint_effort_target_index(target=self.effort)
        self.robot.write_data_to_sim()
        self.sim.step(render=False)
        self.robot.update(self.dt)
        return float(compression[selected]), speed, float(force[selected])

    def replay(self, record, start, end, linkage, params, baseline_spec, gas, mode, transmission=None):
        ramp = record.t[(record.t >= start) & (record.t <= end)]
        config = build_replay_config(record)
        i = previous_samples(record.t, start)
        controller = Cascade(config, record.side, record.limit[i])
        if record.legacy:
            controller.integral[:] = record.load_effort[max(0, i-1)]
        initial_q, initial_dq = record.initial_state(i)
        self.initialize(linkage, initial_q, initial_dq, params, transmission)
        if self.closure_gap() > .0002:
            raise ValueError("Measured starting pose does not close in the CAD fixture")
        dt = self.dt
        grid = start + np.arange(int(np.ceil((end - start) / dt)) + 1) * dt
        d = params["actuation_delay_s"]
        tf = record.t_fb
        delayed_commands = record.encoded_effort(grid + dt / 2 - d)
        nominal = baseline_spec["leg_feedback"]["real_parameters"]
        alpha = -np.expm1(-dt / (nominal["velocity_filter_tau_ms"]["nominal"] * .001))
        axis = linkage.side
        quantization = np.asarray(config["dm_mit_position_max"])[[axis, axis+2]] * (2 / 65535.)
        vquant = np.asarray(config["dm_mit_velocity_max"])[[axis, axis+2]] * (2 / 4095.)
        # Preserve the recorded encoder lattice origin in CAD coordinates.
        encoder_origin = record.q[i]

        def quantize_position(position):
            ticks = np.floor((position - encoder_origin) / quantization + .5)
            return encoder_origin + ticks * quantization

        def quantize_speed(speed):
            return (np.floor(speed / vquant) + .5) * vquant

        commands = np.zeros((len(ramp), 2))
        controls = np.searchsorted(record.t, ramp)
        tx_slots = [np.searchsorted(controls, rows) for rows in record.tx_rows]
        fb_stamps = [t[previous_samples(rows, controls)] for t, rows in zip(tf, record.fb_rows)]
        issued_times = np.unique(np.concatenate([t[(t >= start) & (t <= end)] for t in record.t_tx]))
        native_q = np.zeros((len(grid), 2))
        native_dq = np.zeros_like(native_q)
        dm_q, dm_dq = np.zeros_like(native_q), np.zeros_like(native_q)
        filtered_v = record.v_dm[i].copy()
        beta, compression, slider, spring = np.zeros((4, len(grid)))
        gap = 0.
        next_tick = 0
        for j, time in enumerate(grid):
            q, dq = self.motion()
            position, speed = q[None, self.active], dq[None, self.active]
            if self.transmission is not None:
                position, speed = self.transmission.feedback(position, speed)
            native_q[j], native_dq[j] = position[0].cpu().numpy(), speed[0].cpu().numpy()
            filtered_v += alpha * (native_dq[j] - filtered_v)
            dm_q[j], dm_dq[j] = quantize_position(native_q[j]), quantize_speed(filtered_v)
            if not np.isfinite(np.r_[dm_q[j], dm_dq[j]]).all() or np.max(np.abs(native_dq[j])) > 65.:
                raise ValueError("Unstable native leg replay")
            if not j % 20 or j + 1 == len(grid):
                gap = max(gap, self.closure_gap())
                if gap > .002:
                    raise ValueError("Native closure gap exceeded 2 mm")
            beta[j] = linkage.knee_zero + linkage.sign * float(q[self.knee])
            if mode == "closed_loop":
                while next_tick < len(ramp) and ramp[next_tick] <= time:
                    row = controls[next_tick]
                    at = ramp[next_tick]
                    stamps = [t[next_tick] for t in fb_stamps]
                    feedback_q = np.array([np.interp(stamp, grid[:j+1], dm_q[:j+1, k]) for k, stamp in enumerate(stamps)])
                    feedback_v = np.array([np.interp(stamp, grid[:j+1], dm_dq[:j+1, k]) for k, stamp in enumerate(stamps)])
                    interval = at - ramp[next_tick-1] if next_tick else (record.t[row] - record.t[row-1] if row else .001)
                    commands[next_tick] = controller.request(feedback_q, feedback_v, record.ref[row], record.ref_v[row],
                                                              record.probe[row], interval, record.sign)
                    next_tick += 1
                motor = np.zeros(2)
                for k, tx in enumerate(record.t_tx):
                    event = previous_samples(tx, time + dt / 2 - d)
                    if tx[event] >= start and next_tick:
                        motor[k] = commands[min(tx_slots[k][event], next_tick - 1), k]
            else:
                motor = delayed_commands[j]
            compression[j], slider[j], spring[j] = self.step(motor, params, gas)

        trace = {"time_s": grid, "encoder_rad": dm_q, "encoder_speed_rad_s": dm_dq,
                 "native_beta_rad": beta, "native_compression_m": compression,
                 "native_slider_speed_m_s": slider, "native_spring_force_n": spring,
                 "rod_force_source": "native spring force", "closure_gap_m": gap}
        if mode == "closed_loop":
            trace["issued_time_s"] = issued_times
            trace["issued_effort_nm"] = np.column_stack([
                commands[np.minimum(tx_slots[k][previous_samples(tx, issued_times)], next_tick - 1), k]
                for k, tx in enumerate(record.t_tx)])
        return trace


def stage_plot(record, stage, measured, traces, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    start, end = stage["start"], stage["end"]
    fig, axes = plt.subplots(5, 2, figsize=(12, 12), sharex=True, layout="constrained")
    for k, name in enumerate(("hip", "knee")):
        t = record.t_fb[k]
        m = (t >= start) & (t <= end)
        for i, (key, actual, unit) in enumerate((("encoder_rad", record.q_fb[k], "rad"),
                ("encoder_speed_rad_s", record.v_fb[k], "rad/s"))):
            panel = axes[i, k]
            panel.plot(t[m] - start, actual[m], label="Measured")
            for label, sim in traces.items():
                visible = (sim["time_s"] >= start) & (sim["time_s"] <= end)
                panel.plot(sim["time_s"][visible] - start, sim[key][visible, k], label=label)
            panel.set_ylabel(f"{name} ({unit})")
        panel = axes[2, k]
        t = record.t_tx[k]
        m = (t >= start) & (t <= end)
        panel.step(t[m] - start, record.tau[k][m], where="post", label="Measured command")
        for label, sim in traces.items():
            if "issued_time_s" not in sim:
                continue
            t = sim["issued_time_s"]
            m = (t >= start) & (t <= end)
            panel.step(t[m] - start, sim["issued_effort_nm"][m, k], where="post", label=label)
        panel.set_ylabel(f"{name} command (Nm)")
    for panel, key, ylabel in zip((axes[3, 0], axes[3, 1], axes[4, 0]),
            ("beta_fk_rad", "compression_fk_m", "slider_speed_fk_m_s"),
            ("Encoder FK beta (rad)", "Encoder FK compression (m)", "Encoder FK rod speed (m/s)")):
        panel.plot(measured["time_s"] - start, measured[key], label="Measured encoder FK")
        for label, sim in traces.items():
            panel.plot(sim["fk_time_s"] - start, sim[key], label=label)
        panel.set_ylabel(ylabel)
    panel = axes[4, 1]
    for label, sim in traces.items():
        visible = (sim["time_s"] >= start) & (sim["time_s"] <= end)
        panel.plot(sim["time_s"][visible] - start, sim["native_spring_force_n"][visible], label=label)
    panel.set_ylabel("Native spring force (N)")
    axes[0, 0].legend()
    for panel in axes.flat:
        panel.grid(alpha=.25)
        panel.set_xlim(0., end - start)
    for panel in axes[-1]:
        panel.set_xlabel("Stage time (s)")
    fig.suptitle(f"{record.side} | {record.fixture} | stage {stage['id']} | {MODES.get(stage['waveform'], 'legacy')}")
    fig.savefig(output, dpi=125)
    plt.close(fig)


def save_stage_arrays(path, record, stage, measured, traces):
    result = {"real_" + key: value for key, value in measured.items()}
    start, end = stage["start"], stage["end"]
    for i, name in enumerate(("hip", "knee")):
        t = record.t_fb[i]
        m = (t >= start) & (t <= end)
        for key, value in (("time_s", t), ("angle_rad", record.q_fb[i]), ("speed_rad_s", record.v_fb[i])):
            result[f"real_{name}_{key}"] = value[m]
        t = record.t_tx[i]
        m = (t >= start) & (t <= end)
        result[f"real_{name}_tx_time_s"], result[f"real_{name}_encoded_command_nm"] = t[m], record.tau[i][m]
        t = record.t_fb[i]
        m = (t >= start) & (t <= end)
        result[f"real_{name}_reported_effort_nm"] = record.tau_feedback[i][m]
    for label, sim in traces.items():
        for key, data in sim.items():
            if not isinstance(data, np.ndarray):
                continue
            if key.startswith("issued_"):
                t = sim["issued_time_s"]
            elif key == "fk_time_s" or key in measured and key != "time_s":
                t = sim["fk_time_s"]
            else:
                t = sim["time_s"]
            result[f"{label}_{key}"] = data[(t >= start) & (t <= end)]
    np.savez_compressed(path, **result)


def evaluate(args, recordings):
    from isaaclab.app import AppLauncher
    from wheeled_tasks.chassis.full_robot_v202 import FullRobotV202
    from wheeled_tasks.wheelbipe_port.real2sim import load

    asset = FullRobotV202()
    spec, _ = baseline_plant(asset)
    transmission = load(ELASTIC_BASELINE)["leg_transmission"] if args.elastic_baseline else None
    candidate = read_candidate(args.candidate, asset, spec) if args.candidate else None
    if len({r.raw_sha256 for r in recordings}) != len(recordings):
        raise ValueError("Replay acquisitions must have distinct raw hashes")
    if candidate and any(r.raw_sha256 in candidate["fit_raw_sha256"] or
                         r.manifest.get("contract_id") in candidate["fit_contract_ids"] for r in recordings):
        raise ValueError("Replay requires independent acquisitions outside this fit")
    table = json.loads(TABLE.read_text())
    report = {"asset_spec_sha256": asset.spec_sha256, "baseline_sha256": sha256(BASELINE),
        "elastic_baseline_sha256": sha256(ELASTIC_BASELINE) if transmission else None,
        "candidate_sha256": sha256(args.candidate) if args.candidate else None,
        "mode": args.mode, "physics_dt_s": args.physics_dt, "rows": [], "acquisitions": [],
        "runtime_admissible": False}
    args.output.mkdir(parents=True, exist_ok=False)
    out = args.output / "result.json"
    launcher = AppLauncher(dict(headless=True, device=args.device, enable_cameras=False))
    try:
        _, gas = baseline_plant(asset, device=args.device)
        for number, recording in enumerate(recordings):
            linkage = Linkage(asset, table, recording.side)
            stage_list = [s for s in recording.stages() if s["waveform"] in MODES or recording.legacy]
            if args.stage:
                stage_list = [s for s in stage_list if s["id"] in args.stage]
                if {s["id"] for s in stage_list} != set(args.stage):
                    raise ValueError("Some requested stages are missing or too short")
            if not stage_list:
                raise ValueError("No selected recordings contain this stage")
            active = recording.t[recording.active]
            start, end = active[[0, -1]] if not args.stage else (stage_list[0]["start"], stage_list[-1]["end"])
            fixture = Fixture(asset, recording.gravity, args.device, args.physics_dt)
            receipt = {"index": number, "side": recording.side, "fixture": recording.fixture,
                       "source": str(recording.path.resolve()), **recording.identity,
                       "split": recording.split, "gravity_body_m_s2": recording.gravity.tolist(), "errors": {}}
            report["acquisitions"].append(receipt)
            baseline = baseline_axis(spec, recording.side)
            cases = {"rigid baseline": (baseline, None)}
            if transmission:
                cases["V11 elastic baseline"] = (baseline, transmission)
            if candidate and recording.side in candidate["sides"]:
                cases["damping candidate"] = (candidate["sides"][recording.side], None)
            traces = {}
            for name, (params, coupling) in cases.items():
                try:
                    traces[name] = fixture.replay(recording, start, end, linkage, params, spec, gas, args.mode, coupling)
                except (ValueError, FloatingPointError) as error:
                    receipt["errors"][name] = str(error)
            receipt["state_initializations"] = fixture.state_writes
            receipt["max_native_closure_gap_m"] = {n: t["closure_gap_m"] for n, t in traces.items()}
            for stage in stage_list:
                row = {key: stage[key] for key in ("id", "waveform", "band", "direction", "variant", "issues",
                                                   "rotor_temperature_c")}
                row.update(side=recording.side, fixture=recording.fixture, acquisition=number,
                           passed=False, scores={}, replay_errors={})
                report["rows"].append(row)
                try:
                    row["actual_speed"] = stage_response(recording, stage, linkage)
                except ValueError as error:
                    row["issues"].append(str(error))
                try:
                    measured = resampled_stage(recording, stage, linkage)
                except ValueError as error:
                    row["issues"].append(str(error))
                    continue
                stage_traces = {}
                for name, run_trace in traces.items():
                    try:
                        sim_fk = resampled_stage(recording, stage, linkage, run_trace)
                        fk_time = sim_fk.pop("time_s")
                        trace = {**run_trace, **sim_fk, "fk_time_s": fk_time}
                        row["scores"][name] = score_stage(recording, stage, measured, trace,
                                                           closed_loop=args.mode == "closed_loop")
                        stage_traces[name] = trace
                    except ValueError as error:
                        row["replay_errors"][name] = str(error)
                scores = row["scores"].get("damping candidate", {})
                row["passed"] = bool(not row["issues"] and scores and all(v["passed"] for v in scores.values()))
                if stage_traces:
                    prefix = args.output / f"acq-{number:02d}-stage-{stage['id']:03d}"
                    stage_plot(recording, stage, measured, stage_traces, prefix.with_suffix(".png"))
                    save_stage_arrays(prefix.with_suffix(".npz"), recording, stage, measured, stage_traces)
            fixture.sim.stop()
            fixture.sim.clear_instance()
            del fixture
            out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        report["fixed_base_gate"] = coverage_gate(report["rows"])
        if args.mode != "closed_loop" or args.stage or any(r.split != "validation" for r in recordings):
            report["fixed_base_gate"].update(passed=False, diagnostic_only=True)
        report["vehicle_acceptance"] = "pending matched on-ground recordings"
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        has_scores = any(row["scores"] for row in report["rows"])
        accepted = report["fixed_base_gate"]["passed"]
        return 2 if not has_scores or (args.require_pass and not accepted) else 0
    except Exception as error:
        report["error"] = str(error)
        traceback.print_exc()
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return 2
    finally:
        launcher.app.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="*", type=Path)
    parser.add_argument("--legacy-csv", type=Path)
    parser.add_argument("--side", choices=("left", "right"))
    parser.add_argument("--gravity-body", type=float, nargs=3, default=(0., 0., 0.))
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--stage", type=int, nargs="+")
    parser.add_argument("--mode", choices=("closed_loop", "torque_input"), default="closed_loop")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--physics-dt", choices=(.001, .0005), type=float, default=.001)
    parser.add_argument("--require-pass", action="store_true")
    parser.add_argument("--elastic-baseline", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.legacy_csv is not None:
        if args.recordings or args.side is None or not args.stage:
            parser.error("Legacy diagnostics require --side and --stage")
        recordings = [Recording(args.legacy_csv, legacy_side=args.side, legacy_gravity=args.gravity_body)]
    else:
        if not args.recordings or args.side or args.stage is not None and len(args.recordings) != 1:
            parser.error("Pass RMCS acquisition directories, or use --legacy-csv")
        recordings = [Recording(path) for path in args.recordings]
        if any(r.split != "validation" for r in recordings):
            parser.error("Pass independent revision 10 validation acquisitions")
    return evaluate(args, recordings)


if __name__ == "__main__":
    raise SystemExit(main())
