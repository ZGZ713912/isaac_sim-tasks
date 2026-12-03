#!/usr/bin/env python3
"""Record fixed-actor, zero-PPO Wheelbipe drivetrain comparisons at 200 Hz."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
LEG_SLOTS = (0, 1, 3, 4)
WHEEL_SLOTS = (2, 5)
CHANNELS = (
    "age_s", "enabled", "vx_cmd_m_s", "vx_actual_m_s", "pitch_rad_s", "projected_gravity_z",
    "left_wheel_force_n", "right_wheel_force_n",
    "left_hip_encoder_rad_s", "left_knee_encoder_rad_s", "right_hip_encoder_rad_s", "right_knee_encoder_rad_s",
    "left_hip_link_rad_s", "left_knee_link_rad_s", "right_hip_link_rad_s", "right_knee_link_rad_s",
    "left_wheel_request_nm", "right_wheel_request_nm",
    "left_previous_wheel_motor_nm", "right_previous_wheel_motor_nm",
    "left_wheel_target_rad_s", "right_wheel_target_rad_s",
    "left_wheel_rad_s", "right_wheel_rad_s",
    "left_hip_twist_rad", "left_knee_twist_rad", "right_hip_twist_rad", "right_knee_twist_rad",
    "left_hip_previous_native_request_nm", "left_knee_previous_native_request_nm",
    "right_hip_previous_native_request_nm", "right_knee_previous_native_request_nm",
)
CASE_KEYS = {"name", "rotor_fraction", "stiffness_nm_rad", "damping_nm_s_rad"}
BACKLASH_KEY = "backlash_total_deg"


def load_cases(path):
    cases = json.loads(path.read_text())
    names = set()
    if not isinstance(cases, list) or not cases:
        raise ValueError("Supply a nonempty matrix of transmission cases")
    for case in cases:
        if (not isinstance(case, dict) or not CASE_KEYS <= case.keys() <= CASE_KEYS | {BACKLASH_KEY}
                or not isinstance(case["name"], str) or not case["name"] or case["name"] in names):
            raise ValueError("Each case needs a unique name, rotor fraction, stiffness and damping, with optional backlash")
        for key in (CASE_KEYS | {BACKLASH_KEY})-{"name"}:
            value = case.get(key, 0.)
            axes = value if isinstance(value, list) else [value]*4
            if len(axes) != 4 or not all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0. for x in axes):
                raise ValueError("Each transmission parameter must have one or four nonnegative finite values")
            case[key] = axes
        if any(gap > 0. and rotor <= 0. for gap, rotor in zip(case[BACKLASH_KEY], case["rotor_fraction"])):
            raise ValueError("Backlash requires a nonzero rotor fraction")
        names.add(case["name"])
    return cases


def make_recording_env():
    import torch
    from wheeled_tasks.wheelbipe_port.leg_transmission import LegTransmission
    from wheeled_tasks.wheelbipe_port.mixed_environment import WheelbipeMixedEnv

    class RecordingEnv(WheelbipeMixedEnv):
        def configure_probe(self, task, cases, repeats, steps, *, override_transmission):
            self.probe_lanes = self.task_schedule.mask(task).nonzero().flatten()
            if len(self.probe_lanes) != len(cases)*repeats:
                raise ValueError("Probe lane allocation differs from the case matrix")
            self.probe_trace = torch.empty((steps*(self.cfg.decimation//self.feedback_substeps), len(self.probe_lanes),
                                            len(CHANNELS)), device=self.device)
            self.probe_tick = 0
            if self.leg_timing is None or self.leg_armature is None:
                raise ValueError("Transmission comparison requires the identified leg plant")
            if not override_transmission:
                if self.leg_transmission is None:
                    raise ValueError("The V11 training plant did not load its series-elastic transmission")
                return
            values = []
            for key in ("rotor_fraction", "stiffness_nm_rad", "damping_nm_s_rad", BACKLASH_KEY):
                field = torch.zeros_like(self.leg_armature)
                field[self.probe_lanes] = field.new_tensor([row[key] for row in cases]).repeat_interleave(repeats, 0)
                values.append(field)
            if values[0].any():
                rotor_fraction, stiffness, damping, gap = values
                self.leg_transmission = drive = LegTransmission(self.leg_armature, rotor_fraction, stiffness, damping,
                    self.physics_dt, backlash_rad=gap.deg2rad())
                joint_ids = [self.motor_ids[i] for i in LEG_SLOTS]
                self.robot.write_joint_armature_to_sim(drive.native_armature, joint_ids=joint_ids)
                native = self.robot.root_physx_view.get_dof_armatures()[:, joint_ids]
                if not torch.allclose(native, drive.native_armature.to(native), atol=1.e-7, rtol=0.):
                    raise ValueError("Native armature did not transfer to the virtual rotor")

        def _observe_motor_request(self, velocity, wheel_target, enabled):
            super()._observe_motor_request(velocity, wheel_target, enabled)
            if not hasattr(self, "probe_trace"):
                return
            lanes = self.probe_lanes
            data = self.robot.data
            q_link = data.joint_pos[lanes][:, [self.motor_ids[i] for i in LEG_SLOTS]]
            dq_link = velocity[lanes][:, LEG_SLOTS]
            twist = torch.zeros_like(q_link)
            if self.leg_transmission is not None:
                drive = self.leg_transmission
                twist = torch.where(drive.enabled[lanes] & ~drive.pending[lanes],
                                    drive.position[lanes]-q_link, 0.)
            columns = (
                (self.episode_length_buf[lanes]*self.step_dt)[:, None],
                enabled[lanes, None], self.command[lanes, :1], data.root_lin_vel_b[lanes, :1],
                data.root_ang_vel_b[lanes, 1:2], data.projected_gravity_b[lanes, 2:3],
                self.contact_sensor.data.net_forces_w[lanes][:, self._mixed_sensor_wheel_ids, 2],
                self.leg_timing.quantize(self.leg_timing.filtered[lanes]), dq_link,
                self.control.requested_motor_effort[lanes][:, WHEEL_SLOTS],
                self.motor_effort[lanes][:, WHEEL_SLOTS], wheel_target[lanes],
                velocity[lanes][:, WHEEL_SLOTS], twist,
                self.applied_physical_effort[lanes][:, LEG_SLOTS],
            )
            self.probe_trace[self.probe_tick].copy_(torch.cat(columns, dim=-1))
            self.probe_tick += 1

    return RecordingEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cases", type=Path, help="Override the V11 training plant with a comparison matrix")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--command", type=float, nargs=3, default=(0., 0., 0.), metavar=("VX", "VY", "YAW_RATE"))
    parser.add_argument("--height", type=float, default=.305)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--seed", type=int, default=214)
    parser.add_argument("--physics-substeps", choices=(1, 2, 4), type=int,
                        help="Native substeps per 5 ms feedback tick, for explicit comparison matrices")
    args = parser.parse_args()
    if args.steps < 300 or args.repeats < 1 or not all(math.isfinite(v) for v in (*args.command, args.height)):
        parser.error("Use at least six simulated seconds and a finite working point")
    cases = load_cases(args.cases) if args.cases is not None else None
    if cases is None and args.physics_substeps is not None:
        parser.error("Specify --cases to override the V11 training plant's integration rate")
    pinned = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    args.output.mkdir(parents=True)
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.path.insert(0, str(ROOT/"src"))
    from wheeled_tasks.wheelbipe_port.model import expose_source
    expose_source()
    from isaaclab.app import AppLauncher
    app = AppLauncher(dict(headless=True, device="cuda:0", enable_cameras=False)).app
    env = None
    try:
        import numpy as np
        import torch
        from wheeled_tasks.wheelbipe_port.config import WheelbipePortFlatCfg
        from wheeled_tasks.wheelbipe_port.motion import actor_from_state_dict, observation_contract
        from wheeled_tasks.wheelbipe_port.scenario_evaluation import scenario_override
        from wheeled_tasks.wheelbipe_port.training_profile import (
            apply_phase, apply_simulation_clock, configure_profile, physics_frequency, solver_settings,
        )

        torch.set_num_threads(4)
        cfg = WheelbipePortFlatCfg()
        cfg.seed = args.seed
        cfg.use_leg_random_start = False
        cfg.port_randomization_profile, cfg.port_randomization_strength = "nominal", 0.
        cfg.robot_cfg.actuators["legs_act"].armature = .015795
        configure_profile(cfg, "foundation-jump-v11")
        override_transmission = cases is not None
        if override_transmission:
            # The matrix owns composition for this read-only comparison.
            cfg.port_real2sim.pop("leg_transmission")
            native_hz = 200*(args.physics_substeps or 1)
        else:
            native_hz = physics_frequency(cfg.port_mixed_spec)
            training_plant = cfg.port_real2sim["leg_transmission"]
            case = {key: [training_plant[key]]*4 for key in (
                "rotor_fraction", "stiffness_nm_rad", "damping_nm_s_rad", BACKLASH_KEY)}
            cases = [dict(case, name="training_real2sim")]
        apply_simulation_clock(cfg, native_hz)
        solver = solver_settings(cfg.port_mixed_spec, solver_type=None, position_iterations=None,
                                 velocity_iterations=None, default_position_iterations=64,
                                 default_velocity_iterations=0)
        cfg.sim.physx.solver_type = {"pgs": 0, "tgs": 1}[solver["type"]]
        articulation = cfg.robot_cfg.spawn.articulation_props
        articulation.solver_position_iteration_count = solver["position_iterations"]
        articulation.solver_velocity_iteration_count = solver["velocity_iterations"]
        limit = cfg.port_real2sim["leg_friction"]["native_effort_limit_nm"]
        vx = args.command[0]
        task = "forward" if vx > 0. else "reverse" if vx < 0. else "stand"
        cell = dict(kind=task, task=task, name=task, cell_index=0, motion_probe=True,
                    command=list(args.command), height=args.height)
        patch, cfg.scene.num_envs = scenario_override(cfg.port_mixed_spec, cell, len(cases)*args.repeats)
        patch["evaluation"]["duration_s"] = args.steps*.02+2.
        cfg.port_mixed_spec.update(patch)
        cfg.port_start_completed_updates = 20000
        apply_phase(cfg, 20000)
        env = make_recording_env()(cfg)
        env.configure_probe(task, cases, args.repeats, args.steps, override_transmission=override_transmission)
        state = torch.load(args.checkpoint, map_location=env.device, weights_only=False)["model_state_dict"]
        actor_dim = observation_contract(cfg.port_mixed_spec)["actor_dim"]
        actor = actor_from_state_dict(state, actor_dim, env.device)
        with torch.inference_mode():
            obs, _ = env.reset()
            for step in range(args.steps):
                obs, _, _, _, _ = env.step(actor(obs["policy"]))
                if (step+1) % 100 == 0:
                    print(f"Policy step {step+1}/{args.steps}", flush=True)
            if env.probe_tick != len(env.probe_trace):
                raise ValueError("Recorder did not sample each feedback tick")
            trace = env.probe_trace.cpu().numpy()
        if pinned != hashlib.sha256(args.checkpoint.read_bytes()).hexdigest():
            raise ValueError("The actor checkpoint changed during the probe")
        np.savez_compressed(args.output/"trace.npz", signals=trace)
        receipt = dict(status="complete", checkpoint_sha256=pinned, ppo_updates=0, optimizer_created=False,
                       physics_dt_s=env.physics_dt, feedback_dt_s=env.feedback_dt, policy_dt_s=env.step_dt,
                       seed=args.seed, command=list(args.command), height_m=args.height, training_plant=not override_transmission,
                       physics_solver=solver, native_leg_effort_limit_nm=limit, cases=cases, repeats=args.repeats,
                       channels=CHANNELS, trace_shape=list(trace.shape),
                       finite_trace=bool(np.isfinite(trace).all()), domain=env.domain_receipt,
                       source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                                      for name in ("scripts/evaluate_wheelbipe_oscillation.py",
                                                   "src/wheeled_tasks/wheelbipe_port/leg_transmission.py",
                                                   "src/wheeled_tasks/wheelbipe_port/environment.py")})
        (args.output/"receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")
    except Exception as error:
        (args.output/"receipt.json").write_text(json.dumps(
            dict(status="failed", ppo_updates=0, checkpoint_sha256=pinned, error=repr(error),
                 traceback=traceback.format_exc()), indent=2)+"\n")
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close(skip_cleanup=True)


if __name__ == "__main__":
    main()
