#!/usr/bin/env python3
"""Train the original Wheelbipe V14.2 PPO with the v2.0.2 vehicle adapter."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA","YES")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")


def save(path,value):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    from wheeled_tasks.wheelbipe_port.training_profile import (
        FLAT_MOTION_PROFILES, FULL_CURRICULUM_PROFILE, PHYSICS_CHOICES, POLICY_HZ, PROFILE_PATHS,
        RIGID_PROFILES, STEP_UP_PROFILE, REAL2SIM_V34_PROFILE, REAL2SIM_V35_PROFILE, REAL2SIM_V36_PROFILE, REAL2SIM_V37_PROFILE,
        apply_simulation_clock, physics_frequency, solver_settings, specification,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("preflight","train","evaluate","benchmark"),default="train")
    parser.add_argument("--benchmark-course-update",type=int,default=20000,
        help="Fresh diagnostic PPO benchmark only: fixed course clock, never used by a managed experiment")
    parser.add_argument("--preflight-course-update", type=int,
        help="Select a fixed curriculum phase for a zero-PPO native preflight")
    parser.add_argument("--iteration-time-limit-s", type=float,
        help="Save and stop managed training at the first completed update at or above this PPO seconds limit")
    parser.add_argument("--benchmark-without-balls",action="store_true",
        help="Diagnostic benchmark only: omit ball rigid bodies, retaining the same task quotas")
    parser.add_argument("--task",choices=("flat","rough"),default="flat")
    parser.add_argument("--num-envs",type=int,default=4096)
    parser.add_argument("--iterations",type=int,default=20000)
    parser.add_argument("--course-updates",type=int,default=None,
        help="Scale the curriculum milestones of a supported profile; training iterations must match")
    parser.add_argument("--step-up-fraction",type=float,
        help="V15-only lane fraction for complete ascent episodes and their locked-height flat practice")
    parser.add_argument("--step-up-noise-std",type=float,
        help="V15-only initial PPO action exploration standard deviation")
    parser.add_argument("--save-interval",type=int,default=500)
    parser.add_argument("--seed",type=int,default=107)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--sampling-backend", choices=("eager", "cuda-graph", "gpu-compiled"),
        help="GPU sampling execution backend; gpu-compiled is the default for CUDA V34 training and probes")
    parser.add_argument("--headless",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=500)
    parser.add_argument("--profile-sampling", action="store_true",
        help="Preflight only: record four steady policy steps after four warmup steps")
    parser.add_argument("--randomization-profile",default="requested")
    parser.add_argument("--randomization-strength",type=float,default=1.)
    parser.add_argument("--wheel-power-stress", action="store_true",
        help="Zero-PPO preflight only: alternate high wheel demands to exercise the shared limiter")
    parser.add_argument("--wheel-referee-w", type=float, nargs=2, metavar=("MIN", "MAX"),
        help="V37 referee power range in W before buffer and boost. Use equal values for a fixed base.")
    parser.add_argument("--wheel-boost-probability", type=float, help="V37 per-episode Shift probability")
    parser.add_argument("--wheel-hard-ramp", type=float, nargs=2, metavar=("START", "END"),
        help="V37 course fractions for the transition from penalty only to strict shared power")
    parser.add_argument("--training-profile",choices=("legacy", *PROFILE_PATHS),default="legacy")
    parser.add_argument("--caps-spatial-weight", type=float,
        help="V13 spatial action smoothness weight; 0 disables this loss term")
    parser.add_argument("--caps-temporal-weight", type=float,
        help="V13 temporal action smoothness weight; 0 disables this loss term")
    parser.add_argument("--oscillation-study", choices=("caps", "caps-and-ringing"),
        help="Compare command-conditioned CAPS with and without the V14 chassis ringing costs")
    parser.add_argument("--gas-feedforward",action=argparse.BooleanOptionalAction,default=None,
        help="Explicitly override cancellation of the physical spring torque; the spring itself is retained")
    parser.add_argument("--solver-type",choices=("tgs","pgs"),default=None,
        help="Explicit PhysX solver; otherwise use the frozen profile default")
    parser.add_argument("--solver-position-iterations",type=int,default=None)
    parser.add_argument("--solver-velocity-iterations",type=int,default=None)
    parser.add_argument("--external-forces-every-iteration",action=argparse.BooleanOptionalAction,default=False)
    parser.add_argument("--physics-hz",type=int,choices=PHYSICS_CHOICES,default=None,
        help="Native integration frequency, using the selected profile's rate by default")
    parser.add_argument("--policy-hz",type=int,choices=(POLICY_HZ,),default=POLICY_HZ,
        help="The Wheelbipe policy and history clock")
    parser.add_argument("--leg-armature",type=float,default=.015795,
        help="Additional inertia on each of the four driven leg axes, kg*m^2")
    parser.add_argument("--leg-kp",type=float,default=None,help="Override profile Kp with one value for all leg axes")
    parser.add_argument("--leg-kd",type=float,default=None,help="Override profile Kd with one value for all leg axes")
    parser.add_argument("--leg-target-overtravel-rad",type=float,default=None,
        help="Virtual pair-target extension per boundary; actual mechanical protection is unchanged")
    parser.add_argument("--leg-target-overtravel-scope",choices=("all","jump-request"),default=None)
    parser.add_argument("--tuck-spring-compensation",choices=("off","model"),default=None)
    parser.add_argument("--tuck-spring-gain",type=float,default=None)
    parser.add_argument("--tuck-spring-cap-nm",type=float,default=None)
    parser.add_argument("--leg-target-projection-penalty",type=float,default=None,
        help="Cost weight for unreachable leg targets in rad^2; profile default (v5=4, others=1); 0 reproduces the historical objective")
    parser.add_argument("--max-constraint-gap-mm",type=float,default=None,
        help="Optional historical policy-sampled gap limit; omitted means diagnostics only")
    parser.add_argument("--checkpoint",type=Path,help="Read-only evaluation only; never initializes training")
    parser.add_argument("--managed-control-dir",type=Path,
        help="Internal binding created by trainctl wheelbipe init/start")
    parser.add_argument("--resume",type=Path,
        help="Full learning state from a cleanly stopped managed attempt; requires --managed-control-dir")
    parser.add_argument("--continue-from",type=Path,
        help="Explicit cross-course continuation from the completed foundation-v2 full checkpoint")
    parser.add_argument("--init-actor-from", type=Path,
        help="Initialize only the V15 mean actor from an explicit V12 actor-only tensor export")
    parser.add_argument("--motion-update-offset",type=int,default=0,
        help="Retain the old motion course while the new jump course starts at update zero")
    args = parser.parse_args()
    rigid_course = args.training_profile in RIGID_PROFILES
    step_up_course = args.training_profile in (STEP_UP_PROFILE, FULL_CURRICULUM_PROFILE)
    from wheeled_tasks.wheelbipe_port.training_contract import (
        DEFAULT_LEG_ARMATURE_KG_M2, constraint_limit_m, check_constraint_gap, leg_armature_kg_m2,
        CONSTRAINT_DIAGNOSTIC_SCOPE, projection_penalty, resolve_leg_pd_gains, target_overtravel_rad,
    )
    try:
        step_up = dict(step_up_fraction=args.step_up_fraction, step_up_noise_std=args.step_up_noise_std)
        profile = {}
        if args.training_profile != "legacy":
            profile = specification(args.training_profile,args.course_updates,**step_up)
        elif args.course_updates is not None:
            raise ValueError("Legacy training does not support course scaling")
        elif any(value is not None for value in step_up.values()):
            raise ValueError("Step-up sampling overrides require the V15 profile")
        power_options = {key: value for key, value in {
            "referee_w": args.wheel_referee_w, "boost_probability": args.wheel_boost_probability,
            "hard_ramp_fraction": args.wheel_hard_ramp}.items() if value is not None}
        if power_options:
            if "wheel_power" not in profile:
                raise ValueError("Wheel power options require a profile with wheel_power")
            from wheeled_tasks.wheelbipe_port.wheel_power import validate_power
            validate_power(profile["wheel_power"] | power_options)
        caps = profile.get("caps")
        study = None
        body_ringing = None
        if args.oscillation_study is not None:
            study_path = ROOT/"contracts/wheelbipe_oscillation_recovery_v1.json"
            study = json.loads(study_path.read_text())
            if (study["schema"] != "wheelbipe-oscillation-recovery-v1"
                    or args.training_profile != study["base_profile"] or args.mode not in ("train", "preflight")):
                raise ValueError("The oscillation study requires the V13 mixed profile in train or preflight mode")
            caps = {**caps, **study["caps"]}
            study_pin = dict(variant=args.oscillation_study, schema=study["schema"], sha256=sha(study_path))
            if args.oscillation_study == "caps-and-ringing":
                body_ringing = study["body_ringing"]
        for key, value in (("spatial_weight", args.caps_spatial_weight),
                           ("temporal_weight", args.caps_temporal_weight)):
            if value is not None:
                if caps is None or args.mode not in ("train", "benchmark"):
                    raise ValueError("CAPS weight overrides require the V13 learner")
                if not math.isfinite(value) or value < 0.:
                    raise ValueError("CAPS weights must be finite and nonnegative")
                caps[key] = value
        args.physics_hz = physics_frequency(profile, args.physics_hz)
        control_defaults = profile.get("control", {})
        if args.mode == "train" and args.course_updates is not None and args.iterations != args.course_updates:
            raise ValueError("--iterations must match the explicit --course-updates budget")
        args.leg_kp = control_defaults.get("leg_kp_nm_per_rad",160.) if args.leg_kp is None else args.leg_kp
        args.leg_kd = control_defaults.get("leg_kd_nm_s_per_rad",2.5) if args.leg_kd is None else args.leg_kd
        if args.leg_target_projection_penalty is None:
            args.leg_target_projection_penalty = profile.get("leg_target_projection_penalty",1.)
        if args.leg_target_overtravel_rad is not None:
            args.leg_target_overtravel_rad = target_overtravel_rad(args.leg_target_overtravel_rad)
        gap_limit = constraint_limit_m(args.max_constraint_gap_mm)
        args.leg_armature = leg_armature_kg_m2(args.leg_armature)
        if "real2sim" in profile:
            from wheeled_tasks.wheelbipe_port.real2sim import COUPLED_SCHEMAS, load as load_real2sim
            contract = load_real2sim(profile["real2sim"])
            if (contract.get("schema") in COUPLED_SCHEMAS
                    and "nominal_kg_m2" in contract.get("leg_armature", {})
                    and args.leg_armature != DEFAULT_LEG_ARMATURE_KG_M2):
                raise ValueError("Per-axis leg armature is pinned by the coupled real2sim contract; omit --leg-armature")
        args.leg_target_projection_penalty = projection_penalty(args.leg_target_projection_penalty)
        args.leg_kp,args.leg_kd = resolve_leg_pd_gains(args.leg_kp,args.leg_kd)
        solver = solver_settings(profile,solver_type=args.solver_type,position_iterations=args.solver_position_iterations,
            velocity_iterations=args.solver_velocity_iterations)
        args.solver_type = solver["type"]
        args.solver_position_iterations = solver["position_iterations"]
        args.solver_velocity_iterations = solver["velocity_iterations"]
    except ValueError as error:
        parser.error(str(error))
    if args.num_envs<1 or args.iterations<1 or args.steps<1 or not 0.<=args.randomization_strength<=1.:
        parser.error("Invalid positive budget or randomization strength")
    if rigid_course and args.mode == "train" and args.iterations != profile["total_updates"]:
        parser.error(f"{args.training_profile} requires its configured {profile['total_updates']}-update budget")
    if args.training_profile in FLAT_MOTION_PROFILES and args.task != "flat":
        parser.error("The flat motion and jump courses require --task flat")
    if not 1<=args.solver_position_iterations<=255 or not 0<=args.solver_velocity_iterations<=255:
        parser.error("PhysX solver iterations must be within 1..255 positions / 0..255 velocities")
    if (args.mode=="evaluate") != (args.checkpoint is not None):
        parser.error("--checkpoint is required only for read-only evaluate mode")
    if args.resume is not None and args.managed_control_dir is None:
        parser.error("--resume requires a pinned managed session; legacy model-only checkpoints cannot cold-resume")
    if args.managed_control_dir is not None and args.mode!="train":
        parser.error("Only PPO training can use a managed control binding")
    if args.wheel_power_stress and (args.mode != "preflight" or "wheel_power" not in profile):
        parser.error("--wheel-power-stress requires a wheel power preflight")
    if args.profile_sampling and (args.mode != "preflight" or args.steps < 8):
        parser.error("--profile-sampling requires a preflight with at least eight steps")
    if args.preflight_course_update is not None and (args.mode != "preflight"
            or not 0 <= args.preflight_course_update <= profile.get("total_updates", -1)):
        parser.error("--preflight-course-update requires a mixed preflight and valid completed-update count")
    if args.iteration_time_limit_s is not None and (args.managed_control_dir is None
            or not math.isfinite(args.iteration_time_limit_s) or args.iteration_time_limit_s <= 0.):
        parser.error("--iteration-time-limit-s requires a finite positive limit and managed training")
    if args.benchmark_without_balls and args.mode != "benchmark":
        parser.error("Omitting balls is allowed only in a diagnostic benchmark")
    if args.continue_from is not None and (args.managed_control_dir is None
            or args.training_profile!="foundation-jump-v1" or args.motion_update_offset!=20000):
        parser.error("--continue-from requires managed foundation-jump-v1 and --motion-update-offset 20000")
    if args.motion_update_offset and args.continue_from is None:
        parser.error("A nonzero motion offset requires explicit cross-course continuation")
    if args.init_actor_from is not None and (args.training_profile != "foundation-jump-v15"
            or args.mode != "train" or args.managed_control_dir is None or args.continue_from is not None):
        parser.error("--init-actor-from requires a managed V15 training session")
    args.sampling_backend = args.sampling_backend or (
        "gpu-compiled" if (args.training_profile in (REAL2SIM_V34_PROFILE, REAL2SIM_V35_PROFILE, REAL2SIM_V36_PROFILE, REAL2SIM_V37_PROFILE)
            and args.device.startswith("cuda") and args.mode != "evaluate") else "eager")
    if args.sampling_backend == "gpu-compiled":
        # Bound cold-compile workers on shared training hosts; explicit user setting wins.
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    args.output = args.output.resolve()
    managed = None
    endpoint_phase = None
    if args.managed_control_dir is not None:
        from wheelleg.trainctl.managed_training import ManagedWorker, ManagedStop
        managed = ManagedWorker(args.managed_control_dir,args.output,args.resume)
    args.output.mkdir(parents=True,exist_ok=False)
    receipt = dict(status="preparing",started_at=datetime.now(timezone.utc).isoformat(),
        arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        hardware_io=False,behavior_qualified=False,completed_updates=0,constraint_gap_limit_m=gap_limit,
        automatic_behavior_stop_enabled=False,behavior_review_exit_updates=[],
        constraint_gap_hard_limit_enabled=gap_limit is not None,
        diagnostic_sampling_scope=CONSTRAINT_DIAGNOSTIC_SCOPE)
    receipt["physics_solver"] = solver
    path = args.output/"receipt.json"
    save(path,receipt)
    app = None
    wrapped = None
    runner = None
    started = time.monotonic()
    try:
        from wheeled_tasks.wheelbipe_port.model import expose_source, BUNDLE, TABLE, ACTIVE, BODY_ALIASES, JOINT_ALIASES
        expose_source()
        versions = {n:importlib.metadata.version(n) for n in ("isaacsim","isaaclab","torch","rsl-rl-lib")}
        rsl_version = "2.3.3" if rigid_course else "3.0.1"
        if versions["rsl-rl-lib"] != rsl_version or not versions["isaacsim"].startswith("5.1."):
            raise ValueError(f"This experiment requires Isaac Sim 5.1 and RSL-RL {rsl_version}: {versions}")
        if rigid_course and versions["torch"] != "2.7.0+cu128":
            raise ValueError(f"{args.training_profile} requires Torch 2.7.0+cu128: {versions}")
        receipt.update(versions=versions,source_snapshot_sha256=sha(ROOT/"third_party/wheelbipe/provenance.json"),
            asset_manifest_sha256=sha(BUNDLE/"manifest.json"),reset_lookup_sha256=sha(TABLE),
            collision_support_sha256=sha(TABLE.parent/"collision_support.json"))
        receipt["ground_plane_sha256"] = sha(TABLE.parent/"ground_plane.usda")
        implementation = [*sorted((ROOT/"src").rglob("*.py")),
            ROOT/"scripts/train_wheelbipe_port.py",ROOT/"scripts/export_wheelbipe_port_onnx.py"]
        receipt["implementation_files_sha256"] = {str(p.relative_to(ROOT)):sha(p) for p in implementation}
        deployment = ROOT/"deployment.json"
        if deployment.is_file():
            receipt["deployment"] = json.loads(deployment.read_text())
        from isaaclab.app import AppLauncher
        launcher = AppLauncher(dict(headless=args.headless,device=args.device,enable_cameras=False))
        app = launcher.app
        import torch
        torch.set_num_threads(4)
        from isaaclab.utils.io import dump_yaml
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from agent_tasks.direct.wheelbipe.agents.rsl_rl_ppo_cfg import (
            WheelbipeV14FlatPPORunnerCfg,WheelbipeV14RoughPPORunnerCfg,
        )
        from wheeled_tasks.wheelbipe_port.config import WheelbipePortFlatCfg,WheelbipePortRoughCfg
        from wheeled_tasks.wheelbipe_port.environment import WheelbipePortEnv
        cfg = (WheelbipePortFlatCfg if args.task=="flat" else WheelbipePortRoughCfg)()
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = args.device
        apply_simulation_clock(cfg, args.physics_hz)
        cfg.sim.physx.solver_type = {"pgs":0,"tgs":1}[args.solver_type]
        cfg.robot_cfg.spawn.articulation_props.solver_position_iteration_count = args.solver_position_iterations
        cfg.robot_cfg.spawn.articulation_props.solver_velocity_iteration_count = args.solver_velocity_iterations
        cfg.robot_cfg.actuators["legs_act"].armature = args.leg_armature
        cfg.port_leg_kp,cfg.port_leg_kd = args.leg_kp,args.leg_kd
        cfg.sim.physx.enable_external_forces_every_iteration = args.external_forces_every_iteration
        cfg.seed = args.seed
        cfg.port_randomization_profile = args.randomization_profile
        cfg.port_randomization_strength = args.randomization_strength
        cfg.port_record_peaks = (args.mode in ("preflight","train")
                                 or (args.mode == "benchmark" and (step_up_course or rigid_course)))
        cfg.port_leg_target_projection_penalty = args.leg_target_projection_penalty
        cfg.rewards["port_leg_target_projection"] = -args.leg_target_projection_penalty
        from wheeled_tasks.wheelbipe_port.training_profile import configure_profile,apply_phase
        configure_profile(cfg,args.training_profile,course_updates=args.course_updates,**step_up)
        cfg.port_power_curriculum = args.mode in ("train", "preflight", "benchmark")
        if power_options:
            cfg.port_mixed_spec["wheel_power"].update(power_options)
            effective = json.dumps(cfg.port_mixed_spec, sort_keys=True, separators=(",", ":")).encode()
            cfg.port_profile_sha256 = hashlib.sha256(effective).hexdigest()
        if caps is not None:
            from wheeled_tasks.wheelbipe_port.action_smoothness import validate_settings
            validate_settings(caps, args.policy_hz)
            cfg.port_mixed_spec["caps"] = caps
        if study is not None:
            cfg.port_mixed_spec["oscillation_study"] = study_pin
            if body_ringing is not None:
                cfg.port_mixed_spec["body_ringing"] = body_ringing
                cfg.rewards.update(body_ringing["reward_weights"])
            effective = json.dumps(cfg.port_mixed_spec, sort_keys=True, separators=(",", ":")).encode()
            cfg.port_profile_sha256 = hashlib.sha256(effective).hexdigest()
        from wheeled_tasks.wheelbipe_port.training_profile import apply_control_overrides
        apply_control_overrides(cfg,kp=args.leg_kp,kd=args.leg_kd,
            overtravel=args.leg_target_overtravel_rad,
            overtravel_scope=args.leg_target_overtravel_scope,tuck_mode=args.tuck_spring_compensation,
            tuck_gain=args.tuck_spring_gain,tuck_cap_nm=args.tuck_spring_cap_nm)
        cfg.port_motion_update_offset = args.motion_update_offset
        cfg.port_start_completed_updates = managed.completed if managed is not None else 0
        if args.preflight_course_update is not None:
            cfg.port_start_completed_updates = args.preflight_course_update
        if args.mode == "benchmark":
            short_benchmark = (step_up_course or rigid_course) and args.iterations <= 50
            if ((args.iterations != 50 and not short_benchmark)
                    or args.resume is not None or args.managed_control_dir is not None):
                raise ValueError("Diagnostic benchmarks require 50 fresh updates (up to 50 with step-up or rigid profiles)")
            cfg.port_start_completed_updates = args.benchmark_course_update
            cfg.port_skip_balls_diagnostic = args.benchmark_without_balls
            cfg.port_benchmark_full_ball_coverage = True
        if args.training_profile in ("foundation-v1","foundation-v2","foundation-jump-v1",
                                     "foundation-jump-v2","foundation-jump-v4","foundation-jump-v5","foundation-jump-v6","foundation-jump-v7","foundation-jump-v8","foundation-jump-v9","foundation-jump-v10","foundation-jump-v11","foundation-jump-v12","foundation-jump-v13",STEP_UP_PROFILE,*RIGID_PROFILES):
            apply_phase(cfg,cfg.port_start_completed_updates+args.motion_update_offset)
        if args.gas_feedforward is not None:
            cfg.port_gas_feedforward = args.gas_feedforward
        if args.mode=="evaluate":
            cfg.use_leg_random_start = False
            cfg.events.reset_base.params["pose_range"] = {}
            cfg.events.reset_base.params["velocity_range"] = {}
            cfg.commands.special_modes = {}
        if args.training_profile.startswith("foundation-jump-"):
            from wheeled_tasks.wheelbipe_port.mixed_environment import WheelbipeMixedEnv
            env = WheelbipeMixedEnv(cfg)
        else:
            env = WheelbipePortEnv(cfg)
        if rigid_course and (env.leg_transmission is not None or env.ball_field is not None or caps is not None):
            raise ValueError("The rigid profiles require native legs, a ball-free scene and native PPO")
        from wheeled_tasks.wheelbipe_port.gpu_pipeline import install as install_gpu_pipeline
        receipt["sampling_pipeline"] = install_gpu_pipeline(env, args.sampling_backend)
        wrapped = RslRlVecEnvWrapper(env)
        observations = wrapped.get_observations()
        dimensions = {name:list(value.shape) for name,value in observations.items()}
        from wheeled_tasks.wheelbipe_port.motion import observation_contract
        observation_abi = observation_contract(getattr(cfg,"port_mixed_spec",None))
        if dimensions["policy"][-1]!=observation_abi["actor_dim"] or dimensions["critic"][-1]!=observation_abi["critic_dim"]:
            raise ValueError(f"Reference observation dimensions differ: {dimensions}")
        leg_ids = [env.motor_ids[i] for i in (0,1,3,4)]
        leg_armatures = torch.as_tensor(env.robot.root_physx_view.get_dof_armatures())[:,leg_ids]
        expected_armature = (torch.full_like(leg_armatures,args.leg_armature) if env.leg_armature is None
                             else env.leg_armature.detach().cpu().to(leg_armatures.dtype))
        if env.leg_transmission is not None:
            rotor = env.leg_transmission.rotor_inertia.to(leg_armatures)
            if not torch.allclose(leg_armatures+rotor,expected_armature,atol=1.e-7,rtol=0.):
                raise ValueError("V11 leg armature transfer changed the total modeled inertia")
            expected_armature = env.leg_transmission.native_armature.to(leg_armatures)
        if not torch.allclose(leg_armatures,expected_armature,atol=1.e-7,rtol=0.):
            raise ValueError("Native leg armature differs from the requested per-axis inertia")
        native = dict(actor_dim=observation_abi["actor_dim"],critic_dim=78,action_dim=6,observation_shapes=dimensions,
            observation_contract=observation_abi,
            cad_joint_names=env.robot.cad_joint_names,policy_joint_names=env.robot.joint_names,
            cad_body_names=env.robot.cad_body_names,policy_body_names=env.robot.body_names,
            active_joint_order=[env.robot.cad_joint_names[i] for i in env._actuate_idx],
            policy_action_order=[env.robot.cad_joint_names[i] for i in env._actuate_idx],
            default_joint_pos=env.robot.data.default_joint_pos[0].cpu().tolist(),
            leg_action_scale=env.leg_action_scale,wheel_action_scale=env.wheel_action_scale,
            policy_dt_s=env.step_dt,physics_dt_s=env.physics_dt,feedback_dt_s=env.feedback_dt,domain=env.domain_receipt,
            leg_armature_kg_m2=(cfg.port_real2sim["leg_armature"]["nominal_kg_m2"]
                if cfg.port_real2sim and "nominal_kg_m2" in cfg.port_real2sim.get("leg_armature", {})
                else args.leg_armature),
            leg_armature_joint_names=[ACTIVE[i] for i in (0,1,3,4)],
            leg_kp_Nm_per_rad=env.control.settings["leg_kp"],
            leg_kd_Nm_per_rad_s=env.control.settings["leg_kd"],
            jump_pd_schedule=(env.jump_pd_scheduler.summary()
                if getattr(env, "jump_pd_scheduler", None) is not None else None),
            leg_armature_native_readback_kg_m2=leg_armatures[0].cpu().tolist(),
            leg_armature_readback_verified_envs=args.num_envs,
            leg_armature_randomized=env.leg_armature is not None,
            real2sim=env.domain_receipt.get("real2sim"),
            plant_spring_model_sha256=env.plant_gas.cfg["model_sha256"],
            ppo_overrides=dict(cfg.port_ppo_overrides),
            diagnostic_sampling_scope=CONSTRAINT_DIAGNOSTIC_SCOPE,
            paired_target_signed_delta_bounds_rad=env.paired_targets.bounds.cpu().tolist(),
            actual_mechanical_signed_delta_bounds_rad=env.paired_targets.mechanical_bounds.cpu().tolist(),
            virtual_pair_target_overtravel_rad=cfg.port_leg_target_overtravel_rad,
            virtual_pair_target_overtravel_scope=cfg.port_leg_target_overtravel_scope,
            tuck_spring_compensation=dict(cfg.port_tuck_spring_compensation),
            tuck_spring_eligibility="request flight clock AND encoder/PD inward intent; no contact or observer state",
            leg_target_projection_penalty=args.leg_target_projection_penalty,
            leg_target_projection_cost="sum of squared discarded pair targets, rad^2; shared winding unpenalized",
            joint_velocity_guard_scope="asset solver guard; not an identified motor-speed limit",
            spring_model_sha256=env.control.gas_compensation.cfg["model_sha256"],
            wheel_model_sha256=env.wheel_response.cfg["model_sha256"],
            friction_model_sha256=(env.leg_friction.cfg["model_sha256"] if env.leg_friction.enabled
                else cfg.port_real2sim["coupled_leg_plant"]["model_sha256"]),
            gimbal=(
                f"{cfg.port_mixed_spec['gimbal_scan'].get('mode', 'chassis_sine')} "
                f"({cfg.port_mixed_spec['gimbal_scan'].get('motor_model', 'robot_gimbal_free.usda')})"
                if (getattr(cfg, "port_mixed_spec", None) or {}).get("gimbal_scan")
                else "CAD mass retained; both joints fixed at zero"
            ),
            training_profile=args.training_profile,
            training_profile_sha256=getattr(cfg,"port_profile_sha256",None),
            gas_cancellation_feedforward=cfg.port_gas_feedforward,
            physical_measured_gas_spring=True,
            reward_effort_source="electrical motor" if cfg.port_reward_motor_only else "native physical effort including passive residual friction",
            body_masses_kg=env.robot.root_physx_view.get_masses().cpu().tolist())
        from pxr import UsdPhysics
        loops = [p for p in env.sim.stage.Traverse() if p.IsA(UsdPhysics.SphericalJoint)]
        native["external_loop_count"] = len(loops)
        if len(loops)!=6*args.num_envs:
            raise ValueError(f"Expected six external loop joints per environment; got {len(loops)}")
        native["loop_excluded_from_articulation"] = all(UsdPhysics.Joint(p).GetExcludeFromArticulationAttr().Get() for p in loops)
        if not native["loop_excluded_from_articulation"]:
            raise ValueError("A loop was inserted into the reduced-coordinate tree")
        expected_joints = set(JOINT_ALIASES)
        if (getattr(cfg, "port_mixed_spec", None) or {}).get("gimbal_scan"):
            expected_joints.update(("M_joint1", "M_joint2"))
            native["gimbal_asset_sha256"] = sha(BUNDLE/"robot_gimbal_free.usda")
        if (env.robot.num_joints != len(expected_joints) or env.robot.num_bodies != len(BODY_ALIASES)
                or set(env.robot.cad_joint_names) != expected_joints
                or set(env.robot.cad_body_names) != set(BODY_ALIASES)):
            raise ValueError("Full v2.0.2 topology differs")
        if rigid_course:
            from wheeled_tasks.wheelbipe_port.mixed_curriculum import quota_counts
            native["allocated_envs"] = {name: int(env.task_schedule.mask(name).sum())
                                        for name in env.task_schedule.tasks}
            if native["allocated_envs"] != quota_counts(args.num_envs, profile):
                raise ValueError("Native task allocation differs from its curriculum")
            native["leg_drive"] = "rigid_1to1"
            native["ppo"] = f"RSL-RL {rsl_version} OnPolicyRunner"
        if caps is not None:
            native["caps"] = caps
        if study is not None:
            native["oscillation_study"] = study_pin
        receipt.update(status="native_started",native=native)
        save(path,receipt)
        agent = (WheelbipeV14FlatPPORunnerCfg if args.task=="flat" else WheelbipeV14RoughPPORunnerCfg)()
        agent.seed,agent.device = args.seed,args.device
        agent.save_interval,agent.max_iterations = args.save_interval,args.iterations
        for key,value in cfg.port_ppo_overrides.items():
            setattr(agent.policy,key,value)
        agent_cfg = agent.to_dict()
        runner_env = wrapped
        if rigid_course:
            from wheeled_tasks.wheelbipe_port.rsl_compat import WheelbipeRsl233Env
            policy, algorithm = agent_cfg["policy"], agent_cfg["algorithm"]
            workload = dict(num_steps_per_env=agent_cfg["num_steps_per_env"],
                num_learning_epochs=algorithm["num_learning_epochs"], num_mini_batches=algorithm["num_mini_batches"],
                actor_hidden_dims=policy["actor_hidden_dims"], critic_hidden_dims=policy["critic_hidden_dims"])
            if workload != profile["ppo_workload"] or agent_cfg["empirical_normalization"]:
                raise ValueError("The rigid profiles require the frozen PPO workload and unnormalized observations")
            for key in ("actor_obs_normalization", "critic_obs_normalization", "state_dependent_std"):
                if policy.pop(key, None) is True:
                    raise ValueError(f"The rigid profiles do not use {key}")
            agent_cfg.pop("obs_groups", None)
            runner_env = WheelbipeRsl233Env(wrapped)
        dump_yaml(str(args.output/"params/env.yaml"),cfg)
        dump_yaml(str(args.output/"params/agent.yaml"),agent_cfg if rigid_course else agent)
        if args.training_profile.startswith("foundation-jump-"):
            save(args.output/"params/course.json",cfg.port_mixed_spec)
            receipt["effective_course_sha256"] = cfg.port_profile_sha256
        if args.mode=="preflight":
            peak_gap = 0.
            peak_power_excess = peak_controllable = peak_penalty = 0.
            minimum_spring = float("inf")
            maximum_spring = 0.
            terminated = 0
            plant_calls_before = env.port_physics_calls
            control_calls_before = env.port_control_calls
            transmission = env.leg_transmission
            ascent = getattr(env, "step_up_observer", None)
            passive_frames = released = supported_releases = 0
            passive_effort_peak = 0.
            # Report synchronized native sampling wall time separately from setup.
            if str(env.device).startswith("cuda"):
                torch.cuda.synchronize(env.device)
            sample_started = time.perf_counter()
            from contextlib import nullcontext
            if args.profile_sampling:
                from wheeled_tasks.wheelbipe_port.gpu_pipeline import sampling_profiler
                profiler = sampling_profiler(env, args.output)
            else:
                profiler = nullcontext()
            with profiler:
                for step in range(args.steps):
                    actions = torch.empty(args.num_envs,6,device=env.device).uniform_(-.2,.2)
                    if args.wheel_power_stress:
                        actions[:, 4:] = 2. if step % 10 < 5 else -2.
                        actions[::2, 5].neg_()
                    ascent_lanes = ascent.lanes() if ascent is not None else None
                    observations,reward,done,extras = wrapped.step(actions)
                    parts = (env.robot.data.joint_pos,env.robot.data.joint_vel,env.robot.data.root_state_w,
                             env.motor_effort,env.spring_force,env.applied_physical_effort)
                    if transmission is not None:
                        parts += (transmission.position, transmission.velocity)
                    state = torch.cat(parts, -1)
                    if not torch.isfinite(state).all() or not torch.isfinite(reward).all():
                        raise ValueError(f"Nonfinite native state/reward at policy step {step}")
                    if not all(torch.isfinite(v).all() for v in observations.values()):
                        raise ValueError("Nonfinite source observations")
                    if env._obs_raw_policy_has_nonfinite.any() or env._obs_raw_critic_has_nonfinite.any():
                        raise ValueError("Source observation sanitization hid a nonfinite raw input")
                    if env.wheel_power is not None:
                        power = env.wheel_power
                        if power.samples != cfg.decimation // env.feedback_substeps:
                            raise ValueError("Missed wheel power control tick")
                        penalty = env._last_reward_terms["wheel_power_excess"]
                        peak_penalty = max(peak_penalty, float(-penalty.amin()))
                        peak_power_excess = max(peak_power_excess, float(power.peak_excess))
                        peak_controllable = max(peak_controllable, float(power.peak_controllable))
                        if power.strength == 1. and peak_controllable > 1.e-3:
                            raise ValueError("Exceeded shared wheel power budget")
                    peak_gap = max(peak_gap,float(env.port_constraint_gap_peak))
                    minimum_spring = min(minimum_spring,float(env.spring_force.min()))
                    maximum_spring = max(maximum_spring,float(env.spring_force.max()))
                    terminated += int(done.sum())
                    if ascent is not None:
                        passive = ~extras["policy_learning_mask"]
                        passive_frames += int(passive.sum())
                        passive_effort_peak = max(passive_effort_peak, float(
                            env.motor_effort.masked_fill(~passive[:, None], 0.).abs().amax()))
                        released += int(ascent.events["practice_handoff"].sum())
                        supported_releases += int(ascent.events["practice_supported_handoff"].sum())
                        if (env.reset_terminated & ascent_lanes).any():
                            raise ValueError("Step-up preflight had an immediate numerical reset")
                    if env.motor_effort[:,(0,1,3,4)].abs().max()>40.00001 or env.motor_effort[:,(2,5)].abs().max()>4.50001:
                        raise ValueError("Electrical torque exceeded its delivered cap")
                    if args.profile_sampling:
                        profiler.step()
            if str(env.device).startswith("cuda"):
                torch.cuda.synchronize(env.device)
            sample_elapsed = time.perf_counter()-sample_started
            if args.wheel_power_stress and not peak_penalty > 0.:
                raise ValueError("Wheel power stress did not exercise the excess penalty")
            if env.wheel_power is not None:
                receipt["wheel_power"] = dict(hard_fraction=env.wheel_power.strength,
                    peak_excess_w=peak_power_excess, peak_controllable_excess_w=peak_controllable,
                    peak_paid_penalty_per_step=peak_penalty,
                    last_interval={k: float(v) for k, v in env.wheel_power.logs().items()})
            receipt.update(status="preflight_complete",native_steps=args.steps,
                preflight_sample_wall_s=sample_elapsed,
                preflight_policy_steps_per_s=args.steps*args.num_envs/sample_elapsed,
                physical_steps=args.steps*cfg.decimation,max_constraint_gap_m=peak_gap,
                spring_force_range_N=[minimum_spring,maximum_spring],resets=terminated,
                all_state_reward_observation_finite=True)
            if ascent is not None:
                if ascent.ground_sequence is not None:
                    receipt["step_up_ground_wheel_friction"] = env.verify_ground_recovery_friction()
                receipt["step_up_passive_prelude"] = dict(policy_frames=passive_frames,
                    passive_motor_effort_peak_nm=passive_effort_peak, handoff_count=released,
                    supported_handoffs=supported_releases,
                    exercises={name: int((env.task_schedule.step_up_practice == kind).sum())
                               for kind, name in enumerate(("full_or_nonplatform", "deck_knee", "deck_hip", "floor"))})
                if passive_effort_peak != 0.:
                    raise ValueError("Step-up passive prelude delivered active motor effort")
            receipt["peak_diagnostic"] = env.port_peak_diagnostic
            plant_calls = env.port_physics_calls-plant_calls_before
            control_calls = env.port_control_calls-control_calls_before
            receipt.update(measured_plant_calls=plant_calls, measured_controller_calls=control_calls)
            if env.feedback_substeps == 1:
                receipt["measured_controller_and_spring_calls"] = plant_calls
            if plant_calls != args.steps*cfg.decimation or control_calls*env.feedback_substeps != plant_calls:
                raise ValueError("Native plant or feedback controller missed its scheduled sample")
            check_constraint_gap(peak_gap,gap_limit,"Preflight")
            if getattr(env, "oscillation", None) is not None:
                receipt["oscillation_metrics"] = {tag:float(value)
                    for tag,value in env.oscillation.take_metrics().items()}
            if getattr(env, "body_ringing", None) is not None:
                receipt["body_ringing_metrics"] = {tag:float(value)
                    for tag,value in env.body_ringing.take_metrics().items()}
            if getattr(env, "roll_damping", None) is not None:
                receipt["roll_damping_metrics"] = {tag:float(value)
                    for tag,value in env.roll_damping.take_metrics().items()}
            if getattr(env, "wheel_stillness", None) is not None:
                receipt["wheel_stillness_metrics"] = {tag:float(value)
                    for tag,value in env.wheel_stillness.take_metrics().items()}
            if getattr(env, "cornering", None) is not None:
                receipt["cornering_metrics"] = {tag:float(value)
                    for tag,value in env.cornering.take_metrics().items()}
            if getattr(env, "terrain_objectives", None) is not None:
                receipt["ball_field"] = (env.ball_field.diagnostics(env.terrain.env_origins)
                    if env.ball_field is not None else dict(count=0, simulated_bodies=0))
        elif args.mode in ("train","benchmark"):
            env.port_sequence_metrics_in_runner = True
            if caps is not None and (caps["spatial_weight"] or caps["temporal_weight"]):
                from wheeled_tasks.wheelbipe_port.smoothness_ppo import ActionSmoothnessRunner
                runner = ActionSmoothnessRunner(runner_env, agent_cfg, plant=env, settings=caps,
                    log_dir=str(args.output), device=args.device)
            else:
                runner = OnPolicyRunner(runner_env,agent_cfg,log_dir=str(args.output),device=args.device)
            recovery_mask = None
            if getattr(env, "step_up_observer", None) is not None:
                from wheelleg.rl.recovery_rollout import attach_recovery_rollout_mask
                recovery_mask = attach_recovery_rollout_mask(runner.alg, num_envs=env.num_envs, wheelbipe=True)
            task_advantage_metrics = {}
            if "advantage_normalization" in profile:
                from wheeled_tasks.wheelbipe_port.advantage import attach_task_advantage_normalization
                task_advantage_metrics = attach_task_advantage_normalization(
                    runner.alg, env.task_schedule.role, env.task_schedule.tasks, profile["advantage_normalization"])
            roll_gain_metrics = {}
            if "roll_gain_regularization" in profile or "pitch_wheel_gain_regularization" in profile:
                from wheeled_tasks.wheelbipe_port.roll_gain_regularization import attach_roll_gain_regularization
                roll_gain_metrics = attach_roll_gain_regularization(
                    runner.alg, env.task_schedule.role, env.task_schedule.tasks,
                    profile.get("roll_gain_regularization"),
                    pitch_wheel_settings=profile.get("pitch_wheel_gain_regularization"),
                )
            jump_exploration_metrics = {}
            if "jump_exploration" in profile:
                from wheeled_tasks.wheelbipe_port.jump_exploration import attach_jump_exploration
                jump_exploration_metrics = attach_jump_exploration(
                    runner.alg, env, profile["jump_exploration"]
                )
            if runner.alg.optimizer.state and args.resume is None:
                raise ValueError("A fresh experiment must start with empty Adam")
            if rigid_course:
                # 2.3.3 creates the writer in learn(); the initial save needs the logger identity first.
                runner.logger_type = agent_cfg.get("logger", "tensorboard").lower()
                # Frozen runs already have a deployment manifest. A venv can live in a different checkout.
                runner.git_status_repos = [str(ROOT)] if (ROOT/".git").exists() else []
            else:
                runner._prepare_logging_writer()
            advantage_streak = {task:0 for task in getattr(getattr(env,"task_schedule",None),"tasks",())}
            if managed is not None:
                managed.attach(runner,env,args.resume,args.continue_from,args.init_actor_from)
            start_completed = managed.completed if managed is not None else 0
            receipt["started_from_completed_updates"] = start_completed
            receipt["cold_resume"] = args.resume is not None
            receipt["cross_course_continuation"] = args.continue_from is not None
            receipt["actor_initialization"] = (managed.session.spec.get("actor_initialization")
                                               if managed is not None else None)
            receipt["source_completed_updates"] = 20000 if args.continue_from else 0
            receipt["motion_update_offset"] = args.motion_update_offset
            receipt["initial_optimizer_state_count"] = len(runner.alg.optimizer.state)
            receipt["initial_learning_rate"] = runner.alg.learning_rate
            receipt["physical_episode_restored"] = False
            initial = {k:v.detach().cpu().clone() for k,v in runner.alg.policy.state_dict().items()}
            runner.save(str(args.output/"model_initial.pt"))
            receipt["initial_checkpoint_sha256"] = sha(args.output/"model_initial.pt")
            original_log = runner.log
            max_iteration_time = 0.
            def log_progress(values,*log_args,**log_kwargs):
                nonlocal max_iteration_time
                original_log(values,*log_args,**log_kwargs)
                for tag, value in getattr(runner.alg, "smoothness_metrics", {}).items():
                    runner.writer.add_scalar(tag, value, values["it"])
                for tag, value in task_advantage_metrics.items():
                    runner.writer.add_scalar(tag, value, values["it"])
                for tag, value in roll_gain_metrics.items():
                    runner.writer.add_scalar(tag, value, values["it"])
                for tag, value in jump_exploration_metrics.items():
                    runner.writer.add_scalar(tag, value, values["it"])
                if getattr(getattr(env, "task_schedule", None), "mastery", None) is not None:
                    for tag, value in env.task_schedule.mastery.metrics().items():
                        runner.writer.add_scalar(tag, value, values["it"])
                if args.training_profile.startswith("foundation-jump-"):
                    from wheeled_tasks.wheelbipe_port.mixed_curriculum import rollout_metrics
                    storage = runner.alg.storage
                    rollout = rollout_metrics(env.task_schedule.role, storage.advantages,
                            storage.rewards, storage.returns, env.task_schedule.tasks,
                            learning=recovery_mask.learning if recovery_mask is not None else None)
                    for tag, value in rollout.items():
                        runner.writer.add_scalar(tag, value, values["it"])
                    if env.terrain_objectives is not None:
                        rms = torch.stack([rollout["MixedRollout/"+task+"/advantage_rms"] for task in env.task_schedule.tasks])
                        median = rms.median().clamp_min(1e-8)
                        for task,value in zip(env.task_schedule.tasks,rms):
                            ratio = float(value/median)
                            advantage_streak[task] = advantage_streak[task]+1 if ratio > 3. else 0
                            runner.writer.add_scalar("Retention/"+task+"/advantage_ratio_to_median",ratio,values["it"])
                            runner.writer.add_scalar("Retention/"+task+"/advantage_warning",int(advantage_streak[task] >= 500),values["it"])
                            if advantage_streak[task] == 500:
                                print("RETENTION WARNING "+json.dumps(dict(task=task,advantage_ratio=ratio,consecutive_updates=500)),flush=True)
                    if env.jump_observer.sequence is not None:
                        for tag, value in env.jump_observer.sequence.metrics().items():
                            runner.writer.add_scalar(tag, value, values["it"])
                    if env.oscillation is not None:
                        for tag, value in env.oscillation.take_metrics().items():
                            runner.writer.add_scalar(tag, value, values["it"])
                    if env.body_ringing is not None:
                        for tag, value in env.body_ringing.take_metrics().items():
                            runner.writer.add_scalar(tag, value, values["it"])
                    if env.roll_damping is not None:
                        for tag, value in env.roll_damping.take_metrics().items():
                            runner.writer.add_scalar(tag, value, values["it"])
                    if env.wheel_stillness is not None:
                        for tag, value in env.wheel_stillness.take_metrics().items():
                            runner.writer.add_scalar(tag, value, values["it"])
                    if env.cornering is not None:
                        for tag, value in env.cornering.take_metrics().items():
                            runner.writer.add_scalar(tag, value, values["it"])
                    if env.terrain_objectives is not None:
                        for tag,value in env.terrain_objectives.metrics().items():
                            runner.writer.add_scalar(tag,value,values["it"])
                    if env.terrain_objectives is not None and "balls" in cfg.port_mixed_spec:
                        field = (env.ball_field.diagnostics(env.terrain.env_origins)
                            if env.ball_field is not None else dict(count=0, simulated_bodies=0))
                        receipt["ball_field_update_sample"] = field
                        runner.writer.add_scalar("BallField/simulated_bodies",field["simulated_bodies"],values["it"])
                        if field["simulated_bodies"]:
                            receipt["ball_speed_update_sample_peak_m_s"] = max(
                                receipt.get("ball_speed_update_sample_peak_m_s",0.),field["maximum_speed_m_s"])
                            for key in ("maximum_speed_m_s","minimum_z_m","finite_native_states"):
                                runner.writer.add_scalar("BallField/update_sample/"+key,field[key],values["it"])
                # Keep timing in the same event stream as the original RSL
                # collection/learning metrics; setup/checkpoint IO is separate.
                iteration_time = values["collection_time"]+values["learn_time"]
                max_iteration_time = max(max_iteration_time, iteration_time)
                runner.writer.add_scalar("Perf/iteration_time_s",iteration_time,values["it"])
                if recovery_mask is not None:
                    runner.writer.add_scalar("StepUp/passive_excluded_rollout_samples",
                        recovery_mask.metrics["script_or_blend_transitions"], values["it"])
                runner.writer.add_scalar("Perf/physics_steps_per_update",24*cfg.decimation,values["it"])
                runner.writer.add_scalar("Perf/feedback_steps_per_update",24*cfg.decimation//env.feedback_substeps,values["it"])
                runner.writer.add_scalar("Port/constraint_gap_hard_limit_enabled",int(gap_limit is not None),values["it"])
                if gap_limit is not None:
                    runner.writer.add_scalar("Port/constraint_gap_limit_m",gap_limit,values["it"])
                completed = int(values["it"])+1
                peak = float(env.port_constraint_gap_peak)
                receipt.update(status="training",completed_updates=completed,
                    elapsed_s=time.monotonic()-started,max_constraint_gap_m=peak,
                    physical_steps=env.port_physics_calls,
                    joint_speed_running_peak_mixed_units=float(env.port_joint_speed_peak),
                    rotary_joint_speed_running_peak_rad_s=float(env.port_rotary_speed_peak),
                    spring_slider_speed_running_peak_m_s=float(env.port_slider_speed_peak),
                    body_angular_speed_running_peak_rad_s=float(env.port_body_angular_speed_peak),
                    peak_diagnostic=getattr(env,"port_peak_diagnostic",None),
                    last_collection_time_s=values["collection_time"],last_learning_time_s=values["learn_time"],
                    last_iteration_time_s=iteration_time,max_iteration_time_s=max_iteration_time)
                if completed==start_completed+1:
                    updated = runner.alg.policy.state_dict()
                    receipt["first_update_changed_policy_tensors"] = [k for k,v in initial.items()
                        if not torch.equal(v,updated[k].detach().cpu())]
                    receipt["first_update_optimizer_state_count"] = len(runner.alg.optimizer.state)
                if completed==1 or completed%10==0:
                    save(path,receipt)
                if not all(torch.isfinite(torch.as_tensor(v)).all() for v in values["loss_dict"].values()):
                    raise ValueError("Nonfinite PPO losses")
                check_constraint_gap(peak,gap_limit,"PPO")
                if managed is not None:
                    if args.iteration_time_limit_s is not None and iteration_time >= args.iteration_time_limit_s:
                        receipt["iteration_time_limit_violation"] = dict(update=completed, seconds=iteration_time,
                            limit_s=args.iteration_time_limit_s)
                        managed.stop.reason = "ppo_iteration_time_limit"
                    managed.after_update(completed)
                    retention_interval = getattr(cfg,"port_mixed_spec",{}).get("retention",{}).get("every_updates",0)
                    retention_due = retention_interval and completed % retention_interval == 0
                    if (completed % args.save_interval == 0 or retention_due) and completed < args.iterations:
                        receipt["latest_review_checkpoint"] = str(managed.review_checkpoint())
                        save(path,receipt)
                    active,paused = managed.control.elapsed()
                    runner.writer.add_scalar("TrainControl/pause_count",managed.control.state["pause_count"],completed)
                    runner.writer.add_scalar("TrainControl/active_seconds",active,completed)
                    runner.writer.add_scalar("TrainControl/paused_seconds",paused,completed)
            runner.log = log_progress
            original_save = runner.save
            def save_progress(filename,infos=None):
                original_save(filename,infos)
                receipt.update(status="training",completed_updates=runner.current_learning_iteration+1,
                    latest_checkpoint=str(filename),elapsed_s=time.monotonic()-started)
                save(path,receipt)
            runner.save = save_progress
            if managed is None:
                env.set_training_progress(iteration=0)
            fresh = args.resume is None and args.continue_from is None
            # The timed high-stance and forward inputs must start at episode zero.
            random_episode_age = fresh and getattr(env, "step_up_observer", None) is None
            receipt["initial_episode_age_randomized"] = random_episode_age
            runner.learn(num_learning_iterations=args.iterations-start_completed,
                init_at_random_ep_len=random_episode_age)
            final = runner.alg.policy.state_dict()
            changed = [k for k,v in initial.items() if not torch.equal(v,final[k].detach().cpu())]
            finite = all(torch.isfinite(v).all() for v in final.values())
            if not finite or not any(k.startswith("actor.") for k in changed) or not any(k.startswith("critic.") for k in changed):
                raise ValueError("Fresh PPO did not produce finite actor and critic updates")
            last = args.output/f"model_{runner.current_learning_iteration}.pt"
            receipt.update(status="training_complete",completed_updates=args.iterations,
                latest_checkpoint=str(last),checkpoint_sha256=sha(last),
                fresh_initial_optimizer_state_count=0 if args.resume is None and args.continue_from is None else None,
                final_optimizer_state_count=len(runner.alg.optimizer.state),
                changed_policy_tensors=changed,policy_tensors_finite=bool(finite),
                max_constraint_gap_m=float(env.port_constraint_gap_peak),
                physical_steps=env.port_physics_calls)
            if managed is not None:
                endpoint_phase = "completed"
        else:
            runner = OnPolicyRunner(runner_env,agent_cfg,log_dir=None,device=args.device)
            runner.load(str(args.checkpoint),load_optimizer=False)
            actor = runner.get_inference_policy(device=args.device)
            # Cold command cases use the same source observation/reward path.
            cases = [("stand_low",0.,0.,.23),("stand_mid",0.,0.,.305),("stand_high",0.,0.,.42),
                     ("forward",.5,0.,.305),("reverse",-.5,0.,.305),
                     ("spin_positive",0.,100.*2.*torch.pi/60.,.305),
                     ("spin_negative",0.,-100.*2.*torch.pi/60.,.305)]
            rows = []
            for name,vx,wz,height in cases:
                env.eval_command = (vx,wz,height)
                with torch.inference_mode():
                    wrapped.reset()
                    observations = wrapped.get_observations()
                velocities,angular,heights,gaps = [],[],[],[]
                reset_count = 0
                for step in range(args.steps):
                    with torch.inference_mode():
                        actor_input = observations["policy"] if rigid_course else observations
                        observations,reward,done,extras = wrapped.step(actor(actor_input))
                    reset_count += int(done.sum())
                    velocities.append(env.robot.data.root_lin_vel_b[:,0].clone())
                    angular.append(env.robot.data.root_ang_vel_b[:,2].clone())
                    heights.append(env.robot.data.root_pos_w[:,2].clone())
                    gaps.append(env.constraint_gaps().max())
                rows.append(dict(case=name,command=[vx,wz,height],duration_s=args.steps*env.step_dt,
                    envs=args.num_envs,resets=reset_count,actual_vx_mean_m_s=float(torch.stack(velocities).mean()),
                    actual_yaw_mean_rad_s=float(torch.stack(angular).mean()),
                    actual_height_mean_m=float(torch.stack(heights).mean()),max_gap_m=float(torch.stack(gaps).max())))
            receipt.update(status="evaluation_complete",checkpoint_sha256=sha(args.checkpoint),cases=rows,
                acceptance="diagnostic cold command cases; complete acceptance suite remains separate")
        receipt["elapsed_s"] = time.monotonic()-started
        receipt["max_constraint_gap_m"] = float(env.port_constraint_gap_peak)
        check_constraint_gap(receipt["max_constraint_gap_m"],gap_limit,args.mode)
        receipt["reset_initial_penetration_peak_m"] = float(env.reset_penetration_peak)
        receipt["peak_diagnostic"] = getattr(env,"port_peak_diagnostic",None)
        receipt["joint_speed_running_peak_mixed_units"] = float(env.port_joint_speed_peak)
        receipt["rotary_joint_speed_running_peak_rad_s"] = float(env.port_rotary_speed_peak)
        receipt["spring_slider_speed_running_peak_m_s"] = float(env.port_slider_speed_peak)
        receipt["body_angular_speed_running_peak_rad_s"] = float(env.port_body_angular_speed_peak)
        save(path,receipt)
        print(json.dumps({k:v for k,v in receipt.items() if k not in ("native","arguments")},indent=2))
    except BaseException as exc:
        if managed is not None and isinstance(exc,ManagedStop):
            endpoint_phase = "stopped"
            receipt.update(status="training_stopped",completed_updates=managed.completed,
                elapsed_s=time.monotonic()-started,cold_resume_available_after_parent_exit=True,
                physical_episode_restored=False)
            save(path,receipt)
        else:
            if managed is not None:
                managed.control.fail(exc)
            receipt.update(status="failed",error=repr(exc),traceback=traceback.format_exc(),elapsed_s=time.monotonic()-started)
            if wrapped is not None:
                receipt["peak_diagnostic"] = getattr(env,"port_peak_diagnostic",None)
                receipt["reset_initial_penetration_peak_m"] = float(env.reset_penetration_peak)
                receipt["joint_speed_running_peak_mixed_units"] = float(env.port_joint_speed_peak)
                receipt["body_angular_speed_running_peak_rad_s"] = float(env.port_body_angular_speed_peak)
            save(path,receipt)
            raise
    finally:
        if runner is not None and runner.writer is not None:
            runner.writer.flush()
            runner.writer.close()
        if managed is not None:
            if endpoint_phase is not None:
                checkpoint = managed.commit_endpoint(endpoint_phase)
                receipt["durable_checkpoint"] = str(checkpoint)
                save(path,receipt)
            managed.close()
        if wrapped is not None:
            wrapped.close()
        if app is not None:
            # The documented immediate headless shutdown avoids importing the
            # graphics-only Replicator path on WSL after all checkpoints,
            # receipts and event writers have already been flushed.
            app.close(skip_cleanup=args.headless)


if __name__=="__main__":
    main()
