"""Construct the direct task and verify PhysX readback after AppLauncher starts."""

from wheelleg.config import CONSTRAINT_DIAGNOSTIC_SCOPE, apply_simulation_clock
from wheelleg.paths import BUNDLE

from .receipts import sha


def environment_config(args, profile, completed):
    from wheelleg.tasks.direct.locomotion.cfg import WheelbipePortFlatCfg, WheelbipePortRoughCfg

    cfg = (WheelbipePortFlatCfg if args.task == "flat" else WheelbipePortRoughCfg)()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    apply_simulation_clock(cfg, args.physics_hz)
    cfg.sim.physx.solver_type = {"pgs": 0, "tgs": 1}[args.solver_type]
    cfg.robot_cfg.spawn.articulation_props.solver_position_iteration_count = args.solver_position_iterations
    cfg.robot_cfg.spawn.articulation_props.solver_velocity_iteration_count = args.solver_velocity_iterations
    cfg.robot_cfg.actuators["legs_act"].armature = args.leg_armature
    cfg.port_leg_kp, cfg.port_leg_kd = args.leg_kp, args.leg_kd
    cfg.sim.physx.enable_external_forces_every_iteration = args.external_forces_every_iteration
    cfg.seed = args.seed
    cfg.port_randomization_profile = args.randomization_profile
    cfg.port_randomization_strength = args.randomization_strength
    cfg.port_record_peaks = args.mode != "evaluate"
    cfg.port_leg_target_projection_penalty = args.leg_target_projection_penalty
    cfg.rewards["port_leg_target_projection"] = -args.leg_target_projection_penalty
    from wheelleg.config import apply_phase, configure_profile

    configure_profile(cfg, args.training_profile, course_updates=args.course_updates, resolved=profile)
    cfg.port_power_curriculum = args.mode in ("train", "preflight", "benchmark")
    from wheelleg.config import apply_control_overrides

    apply_control_overrides(
        cfg,
        kp=args.leg_kp,
        kd=args.leg_kd,
        overtravel=args.leg_target_overtravel_rad,
        overtravel_scope=args.leg_target_overtravel_scope,
        tuck_mode=args.tuck_spring_compensation,
        tuck_gain=args.tuck_spring_gain,
        tuck_cap_nm=args.tuck_spring_cap_nm,
    )
    cfg.port_start_completed_updates = completed
    if args.preflight_course_update is not None:
        cfg.port_start_completed_updates = args.preflight_course_update
    if args.mode == "benchmark":
        cfg.port_start_completed_updates = args.benchmark_course_update
    apply_phase(cfg, cfg.port_start_completed_updates, cfg.port_mixed_spec)
    if args.gas_feedforward is not None:
        cfg.port_gas_feedforward = args.gas_feedforward
    if args.mode == "evaluate":
        cfg.use_leg_random_start = False
        cfg.events.reset_base.params["pose_range"] = {}
        cfg.events.reset_base.params["velocity_range"] = {}
        cfg.commands.special_modes = {}
    return cfg


def inspect_environment(args, cfg, env, wrapped):
    import torch

    from wheelleg.curriculum.mixed import quota_counts
    from wheelleg.hardware.model import ACTIVE, BODY_ALIASES, JOINT_ALIASES

    profile = cfg.port_mixed_spec
    if env.leg_transmission is not None or env.ball_field is not None:
        raise ValueError("The rigid profiles require native legs and a ball-free scene")
    observations = wrapped.get_observations()
    dimensions = {name: list(value.shape) for name, value in observations.items()}
    from wheelleg.rewards.motion import observation_contract

    observation_abi = observation_contract(getattr(cfg, "port_mixed_spec", None))
    if (
        dimensions["policy"][-1] != observation_abi["actor_dim"]
        or dimensions["critic"][-1] != observation_abi["critic_dim"]
    ):
        raise ValueError(f"Reference observation dimensions differ: {dimensions}")
    leg_ids = [env.motor_ids[i] for i in (0, 1, 3, 4)]
    leg_armatures = torch.as_tensor(env.robot.root_physx_view.get_dof_armatures())[:, leg_ids]
    expected_armature = (
        torch.full_like(leg_armatures, args.leg_armature)
        if env.leg_armature is None
        else env.leg_armature.detach().cpu().to(leg_armatures.dtype)
    )
    if not torch.allclose(leg_armatures, expected_armature, atol=1.0e-7, rtol=0.0):
        raise ValueError("Native leg armature differs from the requested per-axis inertia")
    native = dict(
        actor_dim=observation_abi["actor_dim"],
        critic_dim=observation_abi["critic_dim"],
        action_dim=6,
        observation_shapes=dimensions,
        observation_contract=observation_abi,
        cad_joint_names=env.robot.cad_joint_names,
        policy_joint_names=env.robot.joint_names,
        cad_body_names=env.robot.cad_body_names,
        policy_body_names=env.robot.body_names,
        active_joint_order=[env.robot.cad_joint_names[i] for i in env._actuate_idx],
        policy_action_order=[env.robot.cad_joint_names[i] for i in env._actuate_idx],
        default_joint_pos=env.robot.data.default_joint_pos[0].cpu().tolist(),
        leg_action_scale=env.leg_action_scale,
        wheel_action_scale=env.wheel_action_scale,
        policy_dt_s=env.step_dt,
        physics_dt_s=env.physics_dt,
        feedback_dt_s=env.feedback_dt,
        domain=env.domain_receipt,
        leg_armature_kg_m2=(
            cfg.port_real2sim["leg_armature"]["nominal_kg_m2"]
            if cfg.port_real2sim and "nominal_kg_m2" in cfg.port_real2sim.get("leg_armature", {})
            else args.leg_armature
        ),
        leg_armature_joint_names=[ACTIVE[i] for i in (0, 1, 3, 4)],
        leg_kp_Nm_per_rad=env.control.settings["leg_kp"],
        leg_kd_Nm_per_rad_s=env.control.settings["leg_kd"],
        jump_pd_schedule=(
            env.jump_pd_scheduler.summary() if getattr(env, "jump_pd_scheduler", None) is not None else None
        ),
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
        friction_model_sha256=(
            env.leg_friction.cfg["model_sha256"]
            if env.leg_friction.enabled
            else cfg.port_real2sim["coupled_leg_plant"]["model_sha256"]
        ),
        gimbal=(
            f"{cfg.port_mixed_spec['gimbal_scan'].get('mode', 'chassis_sine')} "
            f"({cfg.port_mixed_spec['gimbal_scan'].get('motor_model', 'robot_gimbal_free.usda')})"
            if (getattr(cfg, "port_mixed_spec", None) or {}).get("gimbal_scan")
            else "CAD mass retained; both joints fixed at zero"
        ),
        training_profile=args.training_profile,
        training_profile_sha256=getattr(cfg, "port_profile_sha256", None),
        gas_cancellation_feedforward=cfg.port_gas_feedforward,
        physical_measured_gas_spring=True,
        reward_effort_source="electrical motor"
        if cfg.port_reward_motor_only
        else "native physical effort including passive residual friction",
        body_masses_kg=env.robot.root_physx_view.get_masses().cpu().tolist(),
    )
    from pxr import UsdPhysics

    loops = [p for p in env.sim.stage.Traverse() if p.IsA(UsdPhysics.SphericalJoint)]
    native["external_loop_count"] = len(loops)
    if len(loops) != 6 * args.num_envs:
        raise ValueError(f"Expected six external loop joints per environment; got {len(loops)}")
    native["loop_excluded_from_articulation"] = all(
        UsdPhysics.Joint(p).GetExcludeFromArticulationAttr().Get() for p in loops
    )
    if not native["loop_excluded_from_articulation"]:
        raise ValueError("A loop was inserted into the reduced-coordinate tree")
    expected_joints = set(JOINT_ALIASES)
    if (getattr(cfg, "port_mixed_spec", None) or {}).get("gimbal_scan"):
        expected_joints.update(("M_joint1", "M_joint2"))
        native["gimbal_asset_sha256"] = sha(BUNDLE / "robot_gimbal_free.usda")
    if (
        env.robot.num_joints != len(expected_joints)
        or env.robot.num_bodies != len(BODY_ALIASES)
        or set(env.robot.cad_joint_names) != expected_joints
        or set(env.robot.cad_body_names) != set(BODY_ALIASES)
    ):
        raise ValueError("Full v2.0.2 topology differs")
    native["allocated_envs"] = {
        name: int(env.task_schedule.mask(name).sum()) for name in env.task_schedule.tasks
    }
    if native["allocated_envs"] != quota_counts(args.num_envs, profile):
        raise ValueError("Native task allocation differs from its curriculum")
    native["leg_drive"] = "rigid_1to1"
    native["ppo"] = "RSL-RL 2.3.3 OnPolicyRunner"
    return native
