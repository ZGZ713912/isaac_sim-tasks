"""Unmodified Wheelbipe V14 task with v2.0.2 physical-model overrides."""
from __future__ import annotations

import json
import re
import torch

import isaaclab.sim as sim
from isaaclab.assets import Articulation
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.terrains import TerrainImporter
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz
from agent_tasks.direct.wheelbipe.wheelbipe_V14.env import WheelbipeV14Env

from wheelleg.hardware.model import ACTIVE, BODY_ALIASES, BUNDLE, JOINT_ALIASES, ROOT, CollisionSupport, PairedTargets, ResetLookup, digest
from wheelleg.sim.real2sim import control_substeps, quantize_uniform


class OfflineTerrainImporter(TerrainImporter):
    """Same static PhysX plane/material, with no network grid-decoration asset."""
    def import_ground_plane(self,name,size=(2.e6,2.e6)):
        path = self.cfg.prim_path+"/"+name
        if path in self.terrain_prim_paths:
            raise ValueError("Ground plane already exists: "+path)
        self.terrain_prim_paths.append(path)
        cfg = sim.GroundPlaneCfg(usd_path=str(ROOT/"model/wheelbipe_port_v202/ground_plane.usda"),
            physics_material=self.cfg.physics_material,size=size,color=None)
        cfg.func(path,cfg)


class MappedArticulation(Articulation):
    """Expose semantic names without changing a CAD frame, axis, or USD joint."""
    @property
    def joint_names(self):
        aliases = JOINT_ALIASES | {"M_joint1": "gimbal_yaw_joint", "M_joint2": "gimbal_pitch_joint"}
        return [aliases[n] for n in super().joint_names]

    @property
    def body_names(self):
        return [BODY_ALIASES[n] for n in super().body_names]

    @property
    def cad_joint_names(self):
        return super().joint_names

    @property
    def cad_body_names(self):
        return super().body_names


class WheelbipePortEnv(WheelbipeV14Env):
    @property
    def feedback_dt(self):
        return self.physics_dt*self.feedback_substeps

    def __init__(self, cfg, *args, **kwargs):
        from wheelleg.hardware.wheel_response import IdentifiedWheelResponse

        if (getattr(cfg, "port_mixed_spec", None) or {}).get("gimbal_scan"):
            from isaaclab.actuators import IdealPDActuatorCfg
            cfg.robot_cfg.spawn.usd_path = str(BUNDLE/"robot_gimbal_free.usda")
            cfg.robot_cfg.actuators["scan"] = IdealPDActuatorCfg(
                joint_names_expr=["gimbal_.*_joint"], stiffness=0., damping=0.,
                effort_limit=10., effort_limit_sim=10., velocity_limit_sim=100.)
        self.wheel_power = None
        self._port_ready = False
        self._port_reset_q = None
        self.leg_transmission = None
        calibration = getattr(cfg, "port_real2sim", None) or {}
        self.feedback_substeps = control_substeps(calibration, cfg.sim.dt, cfg.decimation)
        if calibration:
            # The software motor cap is applied before the native plant effort.
            legs = cfg.robot_cfg.actuators["legs_act"]
            legs.effort_limit = legs.effort_limit_sim = calibration["leg_friction"]["native_effort_limit_nm"]
        wheel_settings = calibration.get("wheel_response")
        self.wheel_speed_quantum = calibration.get("wheel_speed_quantum_rad_s")
        response_class = IdentifiedWheelResponse
        if wheel_settings is not None:
            from wheelleg.hardware.wheel_response_v210 import IdentifiedWheelResponseV210
            from wheelleg.env.cfg import wheel_actuator_properties

            response_class = IdentifiedWheelResponseV210
            response = response_class(1, "cpu", cfg.sim.dt*self.feedback_substeps, wheel_settings, root=ROOT)
            wheel = cfg.robot_cfg.actuators["wheel"]
            for name, value in wheel_actuator_properties(response).items():
                setattr(wheel, name, value)
            wheel.effort_limit = wheel.effort_limit_sim = response.native_effort_limit
        super().__init__(cfg, *args, **kwargs)
        from wheelleg.hardware.full_robot_v202 import FullRobotV202
        self.asset = FullRobotV202()
        self.reset_lookup = ResetLookup(self.robot.cad_joint_names,self.device)
        self.collision_support = CollisionSupport(self.robot.cad_joint_names,self.device)
        self.reset_penetration_peak = torch.zeros((),device=self.device)
        self.control, self.wheel_response = self.asset.components(self.num_envs,self.device)
        self.control.set_leg_pd_gains(self.cfg.port_leg_kp, self.cfg.port_leg_kd)
        self.jump_pd_scheduler = None
        if getattr(self.cfg, "port_jump_pd_schedule", None) is not None:
            from wheelleg.hardware.control import JumpPdScheduler
            self.jump_pd_scheduler = JumpPdScheduler(
                self.cfg.port_leg_kp, self.cfg.port_leg_kd, self.cfg.port_jump_pd_schedule,
                self.num_envs, self.device, self.feedback_dt)
        self.paired_targets = PairedTargets(self.control.gas_compensation.model,self.device,
            getattr(self.cfg,"port_leg_target_overtravel_rad",0.))
        if self.cfg.port_leg_target_overtravel_scope not in ("all","jump-request"):
            raise ValueError("Unknown virtual target overtravel scope")
        from wheelleg.hardware.control import validate_tuck_compensation
        self.tuck_compensation = validate_tuck_compensation(self.cfg.port_tuck_spring_compensation)
        if self.tuck_compensation["mode"] != "off" and getattr(self.cfg,"port_gas_feedforward",True):
            raise ValueError("Selective tuck and full spring cancellation cannot be combined")
        # Interpret each selected aggregate delay on the actual physics clock.
        self.wheel_response = response_class(self.num_envs, self.device, self.feedback_dt,
            wheel_settings or self.wheel_response.cfg, root=ROOT)
        wheel_delay = self.wheel_response.cfg["apply_aggregate_delay"]
        self.wheel_delay_ms = [1.e3*row["aggregate_delay_s"] if wheel_delay else 0.
                              for row in self.wheel_response.rows]
        self.leg_friction = self.asset.leg_friction(self.num_envs,self.device)
        self.motor_ids = [self.robot.cad_joint_names.index(n) for n in ACTIVE]
        self.spring_ids = [self.robot.cad_joint_names.index(n) for n in self.asset.manifest["spring_joint_names"]]
        self.leg_target_order = [self._legs_act_idx.index(self.motor_ids[i]) for i in (0,1,3,4)]
        self.wheel_target_order = [self._wheel_idx.index(self.motor_ids[i]) for i in (2,5)]
        device_index = lambda ids: torch.tensor(ids, device=self.device, dtype=torch.long)
        self._motor_index = device_index(self.motor_ids)
        self._spring_index = device_index(self.spring_ids)
        self._leg_output_index = device_index([0, 1, 3, 4])
        self._native_leg_index = device_index([self.motor_ids[i] for i in (0, 1, 3, 4)])
        self._native_wheel_index = device_index([self.motor_ids[i] for i in (2, 5)])
        self._leg_target_index = device_index(self.leg_target_order)
        self._wheel_target_index = device_index(self.wheel_target_order)
        self._leg_pos_obs_index = device_index([6+i for i in self.leg_target_order])
        self._leg_vel_obs_index = device_index([12+i for i in self.leg_target_order])
        self._wheel_vel_obs_index = device_index([12+len(self.leg_target_order)+i for i in self.wheel_target_order])
        self.motor_effort = torch.zeros(self.num_envs,6,device=self.device)
        self.spring_damping_torque = torch.zeros(self.num_envs,4,device=self.device)
        self.control.gas_compensation_effort = torch.zeros(self.num_envs,4,device=self.device)
        self.tuck_compensation_effort = torch.zeros(self.num_envs,4,device=self.device)
        self.tuck_compensation_gate = torch.zeros(self.num_envs,2,device=self.device)
        self.applied_physical_effort = self.motor_effort.clone()
        self._reward_previous_electrical = self.motor_effort.clone()
        self._reward_before_previous_electrical = self.motor_effort.clone()
        self.port_training_phase = None
        self._initialize_domains()
        spec = getattr(cfg, "port_mixed_spec", None) or {}
        if "wheel_power" in spec:
            from wheelleg.sim.wheel_power import WheelPower
            self.wheel_power = WheelPower(spec, self.num_envs, self.device, self.feedback_dt)
        self._port_ready = True
        self.port_physics_calls = 0
        self.port_control_calls = 0
        self._imu_synced_physics_call = -1
        self._imu_needs_seed = True
        self.static_priv_obs = self._get_static_priv_obs()
        self._last_policy_tick = None
        self._policy_previous = None
        self._constraint_points0 = torch.tensor([c["local_pos0_m"] for c in self.asset.spec["constraints"]],device=self.device)
        self._constraint_points1 = torch.tensor([c["local_pos1_m"] for c in self.asset.spec["constraints"]],device=self.device)
        self._constraint_body0 = [self.robot.cad_body_names.index(c["body0"]) for c in self.asset.spec["constraints"]]
        self._constraint_body1 = [self.robot.cad_body_names.index(c["body1"]) for c in self.asset.spec["constraints"]]
        self._constraint_index0 = device_index(self._constraint_body0)
        self._constraint_index1 = device_index(self._constraint_body1)
        self.port_constraint_gap_peak = torch.zeros((),device=self.device)
        self.port_joint_speed_peak = torch.zeros((),device=self.device)
        self.port_rotary_speed_peak = torch.zeros((),device=self.device)
        self.port_slider_speed_peak = torch.zeros((),device=self.device)
        self._port_rotary_ids = [i for i in range(self.robot.num_joints) if i not in self.spring_ids]
        self._port_rotary_index = device_index(self._port_rotary_ids)
        self.port_body_angular_speed_peak = torch.zeros((),device=self.device)
        knee_names = ("L_joint2","R_jonit2")
        self._port_knee_ids = [self.robot.cad_joint_names.index(n) for n in knee_names]
        self._port_knee_signs = self.motor_effort.new_tensor([1.,-1.])
        self._relative_torque_coefficients = self.motor_effort.new_tensor([[-1., 1.], [1., -1.]])
        endpoints = self.reset_lookup.rows[[0,-1]][:,[self.reset_lookup.names.index(n) for n in knee_names]]*self._port_knee_signs
        self._port_knee_limits = (endpoints.min(0).values,endpoints.max(0).values)
        self._update_training_profile()

    def _setup_scene(self):
        # Same scene construction as Wheelbipe25V3Env._setup_scene; use a real
        # Articulation subclass so EventManager's type/scene checks remain valid.
        self.robot = MappedArticulation(self.cfg.robot_cfg)
        self.scene.articulations["robot"] = self.robot
        self.contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self.contact_sensor
        self.height_scanner = RayCaster(self.cfg.height_scanner) if self._use_raycast_height() else None
        if self.height_scanner is not None:
            self.scene.sensors["height_scanner"] = self.height_scanner
        for name in ("left_wheel_height_scanner","right_wheel_height_scanner","dot_scanner"):
            cfg = getattr(self.cfg,name,None)
            enabled = cfg is not None and (name!="dot_scanner" or bool(getattr(self.cfg,"enable_scan_dot",False)))
            sensor = RayCaster(cfg) if enabled else None
            setattr(self,name,sensor)
            if sensor is not None:
                self.scene.sensors[name] = sensor
        self._set_play_height_scanner_debug_vis()
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = OfflineTerrainImporter(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=True)
        # Per-environment static geometry must exist before collision groups
        # are built, so each lane's robot touches only its own obstacle.
        self._spawn_task_terrain()
        self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        light = sim.DomeLightCfg(intensity=2000.,color=(.75,.75,.75))
        light.func("/World/Light",light)

    def _spawn_task_terrain(self):
        """Flat foundation tasks add no geometry."""

    def _find_contact_sensor_indices(self, expressions):
        if isinstance(expressions,str):
            expressions = [expressions]
        names = [BODY_ALIASES.get(n,n) for n in self.contact_sensor.body_names]
        return sorted({i for expression in expressions for i,n in enumerate(names) if re.match(expression,n)})

    def _inverse_kinematics(self, length, angle, links_length=None, alpha_offset=None):
        if not hasattr(self,"reset_lookup"):
            self.reset_lookup = ResetLookup(self.robot.cad_joint_names,self.device)
        self._port_reset_q = self.reset_lookup.sample(length,angle)
        ids = [self.robot.joint_names.index(n) for n in self.cfg.ordered_leg_joint_names]
        return self._port_reset_q[:,ids].reshape(len(length),6,2).transpose(-2,-1)

    def _custom_reset_random(self, env_ids):
        self._port_reset_q = None
        super()._custom_reset_random(env_ids)
        # The old reset only writes twelve bar joints. Complete the two spring
        # pivots and two sliders from the same v2.0.2 closed-chain solution.
        if self._port_reset_q is not None:
            extras = [self.robot.cad_joint_names.index(n) for n in
                ("LLL_joint2","RRR_joint2","L_spring_slide","R_spring_slide")]
            value = self._port_reset_q[:,extras]
            self.robot.write_joint_state_to_sim(value,torch.zeros_like(value),extras,env_ids)
        if self._port_ready:
            # The source's fixed reset height assumed its shorter, differently
            # located collision geometry. Raise only penetrating reset states;
            # preserve orientations, velocities, leg poses and positive drops.
            root = self.robot.data.root_state_w[env_ids].clone()
            relative = self.collision_support.minimum_z(self.robot.data.joint_pos[env_ids],root[:,3:7])
            floor = self.terrain.env_origins[env_ids,2]
            penetration = floor-(root[:,2]+relative)
            self.reset_penetration_peak = torch.maximum(self.reset_penetration_peak,penetration.max())
            root[:,2] += (penetration+.002).clamp_min(0.)
            self.robot.write_root_state_to_sim(root,env_ids)
            self.wheel_response.reset(env_ids)
            if self.wheel_power is not None:
                self.wheel_power.reset(env_ids)
            if self.leg_timing is not None:
                self.leg_timing.reset(env_ids)
            if getattr(self, "policy_action_delay", None) is not None:
                self.policy_action_delay.reset(env_ids)
            if getattr(self, "wheel_ground_dynamics", None) is not None:
                self.wheel_ground_dynamics.reset(env_ids)
            if getattr(self, "ekf_imu", None) is not None:
                self.ekf_imu.reset(env_ids)
                self._imu_needs_seed = True
            if getattr(self, "jump_pd_scheduler", None) is not None:
                self.jump_pd_scheduler.reset(env_ids)
            if self.leg_transmission is not None:
                self.leg_transmission.reset(env_ids)
            self.motor_effort[env_ids] = 0.
            self.spring_damping_torque[env_ids] = 0.
            self._reward_previous_electrical[env_ids] = 0.
            self._reward_before_previous_electrical[env_ids] = 0.
            if self._policy_previous is not None:
                self._policy_previous[env_ids] = 0.
            self._last_policy_tick = None

    def _initialize_domains(self):
        cfg = self.cfg.port_randomization_contract
        profile = cfg["profiles"][self.cfg.port_randomization_profile]
        strength = float(self.cfg.port_randomization_strength)
        ref = cfg["reference"]
        lane = (torch.rand(self.num_envs,1,device=self.device)>=cfg["nominal_fraction"]).float()
        def amplitude(group):
            return lane*strength*profile[group]
        def uniform(shape,bound,group):
            return torch.empty(shape,device=self.device).uniform_(-1.,1.)*bound*amplitude(group)
        self.motor_strength = 1.+uniform((self.num_envs,6),ref["motor_strength_fraction"],"motor_strength")
        self.encoder_bias = uniform((self.num_envs,6),ref["encoder_bias_rad"],"encoder_bias")
        calibration = getattr(self.cfg, "port_real2sim", None) or {}
        if "dm_feedback" in calibration:
            self.pd_encoder_bias = self.encoder_bias[:, self.leg_target_order]
        else:
            self.pd_encoder_bias = uniform((self.num_envs,4),ref["encoder_bias_rad"],"encoder_bias")
        self.gyro_bias = uniform((self.num_envs,3),ref["gyro_bias_rad_s"],"observation_noise")
        imu_override = (getattr(self.cfg, "port_mixed_spec", None) or {}).get("imu_alignment_overrides")
        imu_fixed_deg = list(imu_override["fixed_degrees"]) if imu_override else list(ref["imu_fixed_degrees"])
        angles = uniform((self.num_envs,3),torch.tensor(imu_fixed_deg,device=self.device)*torch.pi/180.,"imu_alignment")
        self.imu_mount_quat = quat_from_euler_xyz(*angles.unbind(-1))
        self.sensor_amplitude = amplitude("observation_noise")
        timing_enabled = lane*int(bool(profile["timing"]) and strength>0.)
        self.policy_age = (torch.randint(0,2,(self.num_envs,1),device=self.device)*timing_enabled).long()
        view = self.robot.root_physx_view
        env_ids = torch.arange(self.num_envs,dtype=torch.long)
        body_count = self.robot.num_bodies
        mass_scale = 1.+uniform((self.num_envs,body_count),ref["mass_fraction"],"mass_com")
        inertia_scale = 1.+uniform((self.num_envs,body_count),ref["independent_inertia_fraction"],"independent_inertia")
        masses, inertias, coms = view.get_masses().clone(),view.get_inertias().clone(),view.get_coms().clone()
        from wheelleg.sim import real2sim as _real2sim
        self._chassis_calibration_receipt = _real2sim.apply_chassis_calibration(
            calibration or None, masses, inertias, coms, list(self.robot.body_names))
        view.set_masses(masses*mass_scale.cpu(),env_ids)
        view.set_inertias(inertias*(mass_scale*inertia_scale).cpu().unsqueeze(-1),env_ids)
        base = self.robot.body_names.index("base_link")
        bound = torch.tensor(list(ref["base_com_offset_m"].values()),device=self.device)
        coms[:,base,:3] += uniform((self.num_envs,3),bound,"mass_com").cpu()
        view.set_coms(coms,env_ids)
        wheel_bodies = [self.robot.cad_body_names.index(n) for n in ("L_link3","R_link3")]
        scale = (mass_scale*inertia_scale)[:,wheel_bodies]
        added = torch.tensor([r["additional_armature_kg_m2"] for r in self.wheel_response.rows],device=self.device)*scale
        wheel_ids = [self.motor_ids[i] for i in (2,5)]
        self.robot.write_joint_armature_to_sim(added,joint_ids=wheel_ids)
        self.wheel_response.inertia = self.wheel_response.inertia*scale
        materials = view.get_material_properties().clone()
        wheel_shapes = self._get_material_indices([".*_wheel_link"])
        low,high = calibration.get("ground_friction_range") or ref["ground_friction_range"]
        if profile["ground_friction"] and strength>0.:
            midpoint = .5*(low+high)
            coefficient = midpoint+torch.empty(self.num_envs,1).uniform_(low-midpoint,high-midpoint)*strength
        else:
            coefficient = torch.full((self.num_envs,1),.5*(low+high))
        materials[:,wheel_shapes,0] = coefficient
        materials[:,wheel_shapes,1] = coefficient
        materials[:,wheel_shapes,2] = 0.
        view.set_material_properties(materials,env_ids)
        self.domain_receipt = dict(profile=self.cfg.port_randomization_profile,strength=strength,
            contract_sha256=digest(ROOT/"contracts/wheel_leg_randomization_study_v2.json"),
            groups=profile,nominal_fraction=cfg["nominal_fraction"],leg_pd_scale=1.,spring_scale=1.,
            independent_inertia_fraction=ref["independent_inertia_fraction"],imu_wobble=False,
            imu_fixed_degrees=imu_fixed_deg,
            policy_age_unit="one 20ms policy frame",wheel_aggregate_delay_ms=self.wheel_delay_ms)
        if "wheel_response" in calibration:
            self.domain_receipt["wheel_response"] = self._wheel_response_readback(wheel_ids, added)
        self._initialize_real2sim(lane*strength,profile)
        self._pitch_transfer = (getattr(self.cfg, "port_mixed_spec", None) or {}).get("jump_pitch_transfer")
        if self._pitch_transfer is not None:
            from wheelleg.rewards.pitch_transfer import sample_transfer
            self._pitch_bound = ref["motor_strength_fraction"] * strength * profile["motor_strength"]
            self._pitch_fraction = sample_transfer(
                self._pitch_transfer, amplitude("motor_strength"), self.cfg.seed)

    def _wheel_response_readback(self, wheel_ids, added_armature):
        from wheelleg.hardware.wheel_response import WHEEL_NAMES

        view = self.robot.root_physx_view
        armature = torch.as_tensor(view.get_dof_armatures())[:, wheel_ids]
        if not torch.allclose(armature, added_armature.to(armature), atol=1.e-7, rtol=0.):
            raise ValueError("Native wheel armature differs from the measured wheel fit")
        native_friction = torch.as_tensor(view.get_dof_friction_properties())
        friction = native_friction[:, wheel_ids]
        native = self.wheel_response.native_parameters()
        expected = friction.new_tensor([[native[field][name] for field in
            ("frictionloss", "dynamic_friction", "damping")] for name in WHEEL_NAMES])
        if not torch.allclose(friction, expected.expand_as(friction), atol=1.e-7, rtol=0.):
            raise ValueError("Native wheel friction differs from the measured wheel fit")
        limit = torch.as_tensor(view.get_dof_max_forces())[:, wheel_ids]
        if not torch.allclose(limit, torch.full_like(limit, self.wheel_response.native_effort_limit),
                              atol=1.e-6, rtol=0.):
            raise ValueError("Native wheel effort limit would clip the identified plant")
        leg_ids = [self.motor_ids[i] for i in (0,1,3,4)]
        if torch.count_nonzero(native_friction[:, leg_ids]):
            raise ValueError("Native leg friction overlaps the v3.2 moving-friction model")
        return dict(
            model_path=self.wheel_response.cfg["model_path"], model_sha256=self.wheel_response.cfg["model_sha256"],
            joint_names=list(WHEEL_NAMES), aggregate_delay_ms=self.wheel_delay_ms,
            velocity_quantum_rad_s=self.wheel_speed_quantum,
            nominal_total_inertia_kg_m2=[row["effective_total_inertia_kg_m2"] for row in self.wheel_response.rows],
            native_armature_kg_m2_min_mean_max=torch.stack((armature.amin(0), armature.mean(0), armature.amax(0))).T.tolist(),
            native_friction_static_dynamic_viscous=friction[0].tolist(),
            native_effort_limit_nm=limit[0].tolist(), native_leg_friction_zero=True,
            native_properties_verified_envs=self.num_envs)

    def _initialize_real2sim(self, amplitude, profile):
        """Measured leg plant (contract-pinned); absent means the historical plant."""
        self.leg_timing = None
        self.leg_high_speed_envelope = None
        self.policy_action_delay = None
        self.wheel_ground_dynamics = None
        self.ekf_imu = None
        self.joint_fit_force = None
        self.leg_armature = None
        self.plant_gas = self.control.gas_compensation
        self.plant_spring_force_scale = torch.ones(1, 2, device=self.device)
        self.plant_spring_force_offset = torch.zeros(1, 2, device=self.device)
        self.plant_spring_slider_friction = None
        self.plant_spring_slider_damping = None
        self.native_leg_friction = None
        spec = getattr(self.cfg,"port_real2sim",None)
        if spec is None:
            self.domain_receipt["real2sim"] = None
            return
        from copy import deepcopy
        from wheelleg.hardware.gas_spring import GasSpringCompensation
        from wheelleg.hardware.leg_friction import LegMotorFriction
        from wheelleg.sim import real2sim
        stats = lambda x: [float(x.min()),float(x.mean()),float(x.max())]
        settings = deepcopy(self.asset.runtime["v5_control"]["gas_spring_compensation"])
        settings["model_file"] = str(ROOT/spec["gas_spring_plant"]["model_path"])
        settings["model_sha256"] = spec["gas_spring_plant"]["model_sha256"]
        self.plant_gas = GasSpringCompensation(settings,root=ROOT,device=self.device)
        if self.control.gas_compensation.cfg["model_sha256"] != spec["gas_spring_plant"]["controller_model_sha256"]:
            raise ValueError("Controller gas table differs from the deployed RMCS table")
        timing = amplitude*float(bool(profile["timing"]))
        self.leg_timing = real2sim.LegFeedbackTiming(spec,self.num_envs,self.device,self.feedback_dt,timing)
        if (env_cfg := spec.get("leg_high_speed_envelope")) is not None and env_cfg.get("enabled", True):
            self.leg_high_speed_envelope = real2sim.LegHighSpeedEnvelope(
                spec, self.num_envs, self.device, amplitude)
        if spec["leg_feedback"]["real_parameters"].get("policy_action_delay_ms") is not None:
            self.policy_action_delay = real2sim.PolicyActionDelay(
                spec, self.num_envs, self.device, self.feedback_dt, timing)
            if self.policy_action_delay.replaces_policy_frame_age:
                self.policy_age.zero_()
        if spec.get("wheel_ground_dynamics") is not None:
            self.wheel_ground_dynamics = real2sim.WheelGroundDynamics(
                spec, self.num_envs, self.device, self.feedback_dt, timing)
        if (ekf_cfg := spec.get("imu_ekf")) is not None and ekf_cfg.get("enabled", True):
            from wheelleg.sim.ekf_observation import EkfImuObservation
            self.ekf_imu = EkfImuObservation({"imu_ekf": ekf_cfg}, self.num_envs, self.device, self.feedback_dt, timing)
        if spec.get("loaded_torque_efficiency") is not None:
            self.motor_strength = self.motor_strength * real2sim.loaded_torque_efficiency_nominal(spec, self.device)
        base = float(self.cfg.robot_cfg.actuators["legs_act"].armature)
        leg_ids = [self.motor_ids[i] for i in (0,1,3,4)]
        if spec.get("schema") in real2sim.COUPLED_SCHEMAS:
            self.leg_friction = LegMotorFriction(self.num_envs,self.device,{"enabled": False},root=ROOT)
            if spec["schema"] in real2sim.JOINT_FIT_SCHEMAS:
                self.joint_fit_force = real2sim.JointFitSpringForce(spec["coupled_leg_model"], self.device)
            gas_cfg = spec["gas_spring_plant"]
            self.plant_spring_force_scale, self.plant_spring_force_offset = real2sim.sample_spring_force_params(
                spec, self.num_envs, amplitude, self.device)
            self.leg_armature = real2sim.sample_armature(spec,self.num_envs,amplitude,self.device,default_base=base)
            self.robot.write_joint_armature_to_sim(self.leg_armature,joint_ids=leg_ids)
            stat, dyn, visc = real2sim.sample_native_leg_friction(spec,self.num_envs,amplitude,self.device)
            self.native_leg_friction = (stat, dyn, visc)
            self.robot.write_joint_friction_coefficient_to_sim(stat, dyn, visc, joint_ids=leg_ids)
            sl_fric, sl_damp = real2sim.sample_spring_dissipation(spec,self.num_envs,amplitude,self.device)
            self.plant_spring_slider_friction = sl_fric
            self.plant_spring_slider_damping = sl_damp
            sl_visc = torch.zeros_like(sl_fric)
            self.robot.write_joint_friction_coefficient_to_sim(sl_fric, sl_fric, sl_visc, joint_ids=self.spring_ids)
            view = self.robot.root_physx_view
            armature_rb = torch.as_tensor(view.get_dof_armatures())[:, leg_ids]
            friction_rb = torch.as_tensor(view.get_dof_friction_properties())
            expected_leg_fric = torch.stack((stat, dyn, visc), -1).to(friction_rb)
            expected_spr_fric = torch.stack((sl_fric, sl_fric, sl_visc), -1).to(friction_rb)
            if (not torch.allclose(armature_rb, self.leg_armature.to(armature_rb), atol=1.e-7, rtol=0.)
                    or not torch.allclose(friction_rb[:, leg_ids], expected_leg_fric, atol=1.e-7, rtol=0.)
                    or not torch.allclose(friction_rb[:, self.spring_ids], expected_spr_fric, atol=1.e-7, rtol=0.)):
                raise ValueError("Native V25 leg armature or friction properties differ from contract settings")
            if "wheel_response" in self.domain_receipt:
                self.domain_receipt["wheel_response"]["native_leg_friction_zero"] = False
            self.domain_receipt["real2sim"] = dict(
                contract=spec["contract_path"],
                contract_sha256=spec["contract_file_sha256"],
                coupled_leg_plant=spec["coupled_leg_plant"],
                timing=self.leg_timing.summary(),
                leg_high_speed_envelope=(self.leg_high_speed_envelope.summary() if self.leg_high_speed_envelope is not None else None),
                policy_action_delay=(self.policy_action_delay.summary() if self.policy_action_delay is not None else None),
                wheel_ground_dynamics=(self.wheel_ground_dynamics.summary() if self.wheel_ground_dynamics is not None else None),
                imu_ekf_randomization=(self.ekf_imu.summary() if self.ekf_imu is not None else None),
                joint_fit_spring_correction=(self.joint_fit_force is not None),
                policy_age_replaced_by_subframe_delay=bool(self.policy_action_delay is not None and self.policy_action_delay.replaces_policy_frame_age),
                loaded_torque_efficiency=spec.get("loaded_torque_efficiency"),
                chassis_calibration=getattr(self, "_chassis_calibration_receipt", None),
                ground_friction_range=spec.get("ground_friction_range"),
                ground_calibration=spec.get("ground_calibration"),
                leg_static_friction_nm={name:stats(stat[:,i]) for i,name in enumerate(("left_hip","left_knee","right_hip","right_knee"))},
                leg_dynamic_friction_nm={name:stats(dyn[:,i]) for i,name in enumerate(("left_hip","left_knee","right_hip","right_knee"))},
                leg_viscous_friction_nm_s_per_rad=list(spec["coupled_leg_model"]["viscous_friction_nm_s_per_rad"]),
                leg_armature_kg_m2={name:stats(self.leg_armature[:,i]) for i,name in enumerate(("left_hip","left_knee","right_hip","right_knee"))},
                spring_force_scale=list(gas_cfg["force_scale"]),
                spring_force_offset_n=list(gas_cfg["force_offset_n"]),
                spring_force_scale_sampled={name:stats(self.plant_spring_force_scale[:,i]) for i,name in enumerate(("left","right"))},
                spring_force_offset_sampled_n={name:stats(self.plant_spring_force_offset[:,i]) for i,name in enumerate(("left","right"))},
                spring_slider_friction_n={name:stats(sl_fric[:,i]) for i,name in enumerate(("left","right"))},
                spring_slider_damping_n_s_per_m={name:stats(sl_damp[:,i]) for i,name in enumerate(("left","right"))},
                spring_slider_damping_implementation=gas_cfg["damping_implementation"],
                native_properties_verified_envs=self.num_envs,
                plant_gas_model_sha256=spec["gas_spring_plant"]["model_sha256"],
                controller_gas_model_sha256=self.control.gas_compensation.cfg["model_sha256"],
                pd_and_policy_share_leg_encoder_bias=True,
            )
            return
        self.leg_friction = LegMotorFriction(self.num_envs,self.device,real2sim.friction_settings(spec),root=ROOT)
        self.leg_friction.coulomb = real2sim.sample_friction(spec,self.num_envs,amplitude,self.device)
        self.leg_armature = base*real2sim.sample_armature_scale(spec,self.num_envs,amplitude,self.device)
        native_armature = self.leg_armature
        if (settings := spec.get("leg_transmission")) is not None:
            from wheelleg.hardware.leg_transmission import LegTransmission
            parameter = self.leg_armature.new_tensor
            self.leg_transmission = LegTransmission(self.leg_armature, parameter(settings["rotor_fraction"]),
                parameter(settings["stiffness_nm_rad"]), parameter(settings["damping_nm_s_rad"]),
                self.physics_dt, backlash_rad=parameter(settings["backlash_total_deg"]).deg2rad())
            native_armature = self.leg_transmission.native_armature
        self.robot.write_joint_armature_to_sim(native_armature,joint_ids=leg_ids)
        self.domain_receipt["real2sim"] = dict(contract=spec["contract_path"],
            contract_sha256=spec["contract_file_sha256"],timing=self.leg_timing.summary(),
            leg_coulomb_nm={name:stats(self.leg_friction.coulomb[:,i]) for i,name in enumerate(("left_hip","left_knee","right_hip","right_knee"))},
            leg_armature_kg_m2=dict(hip=stats(self.leg_armature[:,(0,2)]),knee=stats(self.leg_armature[:,(1,3)])),
            plant_gas_model_sha256=spec["gas_spring_plant"]["model_sha256"],
            controller_gas_model_sha256=self.control.gas_compensation.cfg["model_sha256"])
        if "leg_plant" in spec:
            self.domain_receipt["real2sim"].update(leg_plant=spec["leg_plant"],
                                                  pd_and_policy_share_leg_encoder_bias=True)
        if self.leg_transmission is not None:
            self.domain_receipt["real2sim"]["leg_transmission"] = dict(settings, motor_side_encoder=True,
                native_armature_kg_m2=stats(native_armature),
                rotor_inertia_kg_m2={kind:stats(self.leg_transmission.rotor_inertia[:, axes])
                                    for kind, axes in (("hip", (0,2)), ("knee", (1,3)))},
                feedback_substeps=self.feedback_substeps)

    def _step_imu_ekf(self):
        if getattr(self, "ekf_imu", None) is None or not self._port_ready:
            return
        data = self.robot.data
        if self._imu_synced_physics_call == self.port_physics_calls:
            if self._imu_needs_seed:
                self.ekf_imu.seed_pending(
                    data.root_quat_w, data.root_lin_vel_w, data.root_ang_vel_b,
                    data.projected_gravity_b, self.imu_mount_quat, self.gyro_bias)
                self._imu_needs_seed = False
            return
        self._imu_synced_physics_call = self.port_physics_calls
        self.ekf_imu.update(
            data.root_quat_w, data.root_lin_vel_w, data.root_ang_vel_b,
            data.projected_gravity_b, self.imu_mount_quat, self.gyro_bias)
        self._imu_needs_seed = False

    def _update_obs(self, is_obs=False):
        super()._update_obs(is_obs)
        if not self._port_ready or not is_obs or self._last_policy_tick==self.common_step_counter:
            return
        self._last_policy_tick = self.common_step_counter
        current = torch.cat((self.obs_root_ang_vel_b,self.obs_projected_gravity_b,
                             self.obs_joint_pos,self.obs_joint_vel),-1)
        if getattr(self, "ekf_imu", None) is not None:
            self._step_imu_ekf()
            ekf_gyro, ekf_gravity = self.ekf_imu.observe()
            current[:, :3] = ekf_gyro
            current[:, 3:6] = ekf_gravity
        if self.leg_timing is not None:
            # Same DM-filtered, quantized stream as the PD with age-only delay,
            # placed before the 0/1 policy-frame age selection.
            legs = self._native_leg_index
            q, dq = self.robot.data.joint_pos[:,legs], self.robot.data.joint_vel[:,legs]
            if self.leg_transmission is not None:
                q, dq = self.leg_transmission.feedback(q, dq)
            current[:, self._leg_vel_obs_index] = self.leg_timing.observe(
                dq)
            if self.leg_timing.position_quantum is not None:
                absolute_q = self.leg_timing.observe_position(q)
                current[:, self._leg_pos_obs_index] = absolute_q-self.default_joint_pos[:, legs]
        if self.wheel_speed_quantum is not None:
            speed = self.robot.data.joint_vel[:, self._native_wheel_index]
            if self.wheel_ground_dynamics is not None:
                speed = self.wheel_ground_dynamics.feedback(speed, commit=False)
            current[:, self._wheel_vel_obs_index] = quantize_uniform(speed, self.wheel_speed_quantum)
        if self._policy_previous is None:
            self._policy_previous = current.clone()
        observed = torch.where(self.policy_age.bool(),self._policy_previous,current)
        self._policy_previous = current.clone()
        ref = self.cfg.port_randomization_contract["reference"]
        noise = lambda value,bound:value+torch.empty_like(value).uniform_(-bound,bound)*self.sensor_amplitude
        if getattr(self, "ekf_imu", None) is not None:
            imu_gyro, imu_gravity = observed[:, :3], observed[:, 3:6]
        else:
            imu_gyro = quat_apply_inverse(self.imu_mount_quat,observed[:,:3])+self.gyro_bias
            imu_gravity = quat_apply_inverse(self.imu_mount_quat,observed[:,3:6])
        self.obs_root_ang_vel_b = noise(imu_gyro,ref["gyro_noise_rad_s"])
        self.obs_projected_gravity_b = noise(imu_gravity,ref["gravity_noise"])
        self.obs_joint_pos = noise(observed[:,6:12]+self.encoder_bias,ref["encoder_noise_rad"])
        self.obs_joint_vel = observed[:,12:].clone()
        self.obs_joint_vel[:,:4] = noise(self.obs_joint_vel[:,:4],ref["leg_velocity_noise_rad_s"])
        self.obs_joint_vel[:,4:] = noise(self.obs_joint_vel[:,4:],ref["wheel_velocity_noise_rad_s"])

    def _tuck_compensation_eligible(self):
        # Ordinary tasks have no externally requested jump flight interval.
        return torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)

    def _jump_pd_active(self):
        return torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)

    def _leg_target_overtravel_mask(self, *, physics=False):
        if self.cfg.port_leg_target_overtravel_scope == "all":
            return None
        return torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        if self.wheel_power is not None:
            update = max(getattr(self.cfg, "port_start_completed_updates", 0), self._get_training_iteration())
            self.wheel_power.begin_interval(update, training=getattr(self.cfg, "port_power_curriculum", False))

    def _apply_action(self):
        control_tick = self.port_physics_calls % self.feedback_substeps == 0
        if control_tick:
            self._step_imu_ekf()
        self.port_physics_calls += 1
        q = self.robot.data.joint_pos[:, self._motor_index]
        dq = self.robot.data.joint_vel[:, self._motor_index]
        if control_tick:
            self.port_control_calls += 1
            self._apply_motor_control(q, dq)
            if self.wheel_power is not None:
                self.motor_effort[:, 2::3] = self.wheel_power.delivered(
                    self.motor_effort[:, 2::3], dq[:, 2::3])
        # At intermediate native ticks the measured motor effort remains held.
        self._apply_plant_efforts(q, dq)
        self._update_obs()

    def _apply_motor_control(self, q, dq):
        feedback = q.clone()
        pd_velocity = dq.clone() if self.leg_timing is not None or self.wheel_speed_quantum is not None else dq
        if self.leg_timing is not None:
            q_encoder, dq_encoder = q[:, self._leg_output_index], dq[:, self._leg_output_index]
            if self.leg_transmission is not None:
                q_encoder, dq_encoder = self.leg_transmission.feedback(q_encoder, dq_encoder)
            measured_q, measured_dq = self.leg_timing.update(q_encoder, dq_encoder)
            feedback[:, self._leg_output_index] = measured_q
            pd_velocity[:, self._leg_output_index] = measured_dq
        if self.wheel_speed_quantum is not None:
            speed = dq[:, 2::3]
            if self.wheel_ground_dynamics is not None:
                speed = self.wheel_ground_dynamics.feedback(speed, commit=True)
            pd_velocity[:, 2::3] = quantize_uniform(speed, self.wheel_speed_quantum)
        feedback[:, self._leg_output_index] += self.pd_encoder_bias
        leg_actions = self.leg_actions
        wheel_actions = self.wheel_actions
        if getattr(self, "policy_action_delay", None) is not None:
            leg_actions, wheel_actions = self.policy_action_delay.apply(leg_actions, wheel_actions)
        legs = self.paired_targets(leg_actions[:, self._leg_target_index],feedback[:, self._leg_output_index],
            extended_mask=self._leg_target_overtravel_mask(physics=True))
        wheels = wheel_actions[:, self._wheel_target_index].clamp(-90.,90.)
        leg_kp = leg_kd = None
        if getattr(self, "jump_pd_scheduler", None) is not None:
            leg_kp, leg_kd = self.jump_pd_scheduler.step(self._jump_pd_active())
        motor = self.control.motor_efforts(feedback,pd_velocity,legs,wheels,
            apply_gas_compensation=getattr(self.cfg,"port_gas_feedforward",True),
            leg_kp=leg_kp, leg_kd=leg_kd)
        self.tuck_compensation_effort.zero_()
        self.tuck_compensation_gate.zero_()
        if self.tuck_compensation["mode"] != "off":
            from wheelleg.hardware.control import tuck_spring_effort
            holding, _ = self.control.gas_compensation.evaluate(feedback[:, self._leg_output_index])
            extra, gate = tuck_spring_effort(feedback[:, self._leg_output_index],legs,
                self.control.requested_motor_effort[:, self._leg_output_index],
                self._tuck_compensation_eligible(),holding,self.tuck_compensation)
            self.tuck_compensation_effort.copy_(extra)
            self.tuck_compensation_gate.copy_(gate)
            self.control.gas_compensation_effort.copy_(extra)
            requested = self.control.requested_motor_effort[:, self._leg_output_index]+extra
            self.control.requested_motor_effort[:, self._leg_output_index] = requested
            # Add to the uncapped request; clipping a capped PD request first
            # would change cancellation when the two terms oppose each other.
            motor[:, self._leg_output_index] = requested.clamp(-40.,40.)
        motor = motor*self.motor_strength
        motor[:,:2].clamp_(-40.,40.)
        motor[:,3:5].clamp_(-40.,40.)
        motor[:, 2::3] = motor[:, 2::3].clamp(-4.5,4.5)
        limits = self.control.gas_compensation.cfg["relative_soft_limits"]
        coefficients = self._relative_torque_coefficients
        relative = (q[:, self._leg_output_index].reshape(-1,2,2)*coefficients).sum(-1)
        effort = motor[:, self._leg_output_index].reshape(-1,2,2)
        outward = (effort*coefficients).sum(-1)
        blocked = ((relative>=limits["maximum"]-limits["margin"])&(outward>0.))|((relative<=limits["minimum"]+limits["margin"])&(outward<0.))
        motor[:, self._leg_output_index] = (effort-coefficients*torch.where(blocked,outward/2.,0.).unsqueeze(-1)).flatten(-2)
        enabled = self.finish_init & (self.episode_length_buf*self.step_dt >= self.predefined_reset_ground_zero_torque_until_time)
        self._observe_motor_request(dq, wheels, enabled)
        motor.masked_fill_(~enabled[:, None], 0.)
        if self.wheel_power is not None:
            motor[:, 2::3] = self.wheel_power.command(motor[:, 2::3], pd_velocity[:, 2::3])
        if getattr(self, "wheel_ground_dynamics", None) is not None:
            motor[:, 2::3] = self.wheel_ground_dynamics.apply(motor[:, 2::3])
            motor.masked_fill_(~enabled[:, None], 0.)
        motor = self.wheel_response.apply_torque(motor,dq)
        motor.masked_fill_(~enabled[:, None], 0.)
        if self.leg_timing is not None:
            motor[:, self._leg_output_index] = self.leg_timing.actuate(motor[:, self._leg_output_index])
            motor.masked_fill_(~enabled[:, None], 0.)
        if getattr(self, "leg_high_speed_envelope", None) is not None:
            motor[:, self._leg_output_index] = self.leg_high_speed_envelope.apply(motor[:, self._leg_output_index], dq[:, self._leg_output_index])
            motor.masked_fill_(~enabled[:, None], 0.)
        self.motor_effort.copy_(motor)

    def _apply_plant_efforts(self, q, dq):
        physical = self.motor_effort.clone()
        if self.leg_transmission is not None:
            physical[:, self._leg_output_index] = self.leg_transmission.step(
                q[:, self._leg_output_index], dq[:, self._leg_output_index], self.motor_effort[:, self._leg_output_index])
        if self.leg_friction.enabled:
            physical[:, self._leg_output_index] += self.leg_friction.effort(dq[:, self._leg_output_index])
        if self.plant_spring_slider_damping is not None:
            jacobian = self.plant_gas.slider_jacobian(q[:, self._leg_output_index])
            slider_vel = (jacobian * dq[:, self._leg_output_index].unflatten(-1, (2, 2))).sum(-1, keepdim=True)
            damping_torque = (-self.plant_spring_slider_damping.unsqueeze(-1) * jacobian * slider_vel).flatten(-2)
            self.spring_damping_torque.copy_(damping_torque)
            physical[:, self._leg_output_index] += damping_torque
        physical[:, 2::3] += self.wheel_response.passive_effort
        self.applied_physical_effort.copy_(physical)
        self.robot.set_joint_effort_target(physical,joint_ids=self._motor_index)
        self._apply_spring()

    def _observe_motor_request(self, velocity, wheel_target, enabled):
        """Optional training measurement at the feedback controller boundary."""

    def _on_command_updated(self):
        self._update_training_profile()
        super()._on_command_updated()
        if hasattr(self,"eval_command"):
            vx,wz,height = self.eval_command
            self.command[:,0],self.command[:,1],self.command[:,2] = vx,0.,wz
            self.height_cmd.fill_(height)

    def _update_training_profile(self):
        profile = getattr(self.cfg, "port_training_profile", None)
        if not getattr(self, "_port_ready", False) or hasattr(self, "eval_command") or not profile:
            return
        from wheelleg.config.loader import phase_for_update,apply_phase,specification
        update = max(getattr(self.cfg,"port_start_completed_updates",0),self._get_training_iteration())
        phase = phase_for_update(update,specification(profile,getattr(self.cfg,"port_course_updates",None)))
        if phase["start_update"]==self.port_training_phase:
            return
        apply_phase(self.cfg,update)
        # Isaac's command object currently retains this same config instance;
        # update the actual runtime object explicitly rather than assuming it.
        self.command_generator.cfg.ranges.lin_vel_x = self.cfg.commands.ranges.lin_vel_x
        self.command_generator.cfg.ranges.ang_vel_z = self.cfg.commands.ranges.ang_vel_z
        self.command_generator.cfg.rel_standing_envs = self.cfg.commands.rel_standing_envs
        self.port_training_phase = phase["start_update"]

    def _apply_spring(self):
        compression = self.control.s0-self.robot.data.joint_pos[:, self._spring_index]
        if getattr(self, "joint_fit_force", None) is None:
            self.spring_force = self.plant_gas.physical_force(compression) * self.plant_spring_force_scale + self.plant_spring_force_offset
        else:
            self.spring_force = self.joint_fit_force(
                self.plant_gas, compression, self.plant_spring_force_scale, self.plant_spring_force_offset)
        self.robot.set_joint_effort_target(self.spring_force,joint_ids=self._spring_index)

    def _leg_target_projection_cost(self):
        if not self._port_ready or self.leg_actions is None:
            return torch.zeros(self.num_envs,device=self.device)
        return self.paired_targets.projection_cost(self.leg_actions[:, self._leg_target_index],
            extended_mask=self._leg_target_overtravel_mask())

    def _postprocess_reward_terms(self,reward_terms):
        reward_terms = super()._postprocess_reward_terms(reward_terms)
        # The inherited logger applies cfg.rewards and policy_dt exactly once.
        reward_terms["port_leg_target_projection"] = self._leg_target_projection_cost()
        if self._port_ready and getattr(self.cfg,"port_reward_motor_only",False):
            # The explicit native target also contains dissipative model forces.
            # Reward electrical effort, as the source native PD actuator does.
            from wheelleg.config.loader import electrical_reward_terms
            reward_terms.update(electrical_reward_terms(self.motor_effort,
                self.robot.data.joint_vel[:, self._motor_index],
                self._reward_previous_electrical,self._reward_before_previous_electrical))
            self._reward_before_previous_electrical.copy_(self._reward_previous_electrical)
            self._reward_previous_electrical.copy_(self.motor_effort)
        if self.wheel_power is not None:
            reward_terms["wheel_power_excess"] = self.wheel_power.cost / max(1, self.wheel_power.samples)
        return reward_terms

    def constraint_gaps(self):
        p,q = self.robot.data.body_pos_w,self.robot.data.body_quat_w
        a = p[:, self._constraint_index0]+quat_apply(q[:, self._constraint_index0],self._constraint_points0[None].expand(self.num_envs,-1,-1))
        b = p[:, self._constraint_index1]+quat_apply(q[:, self._constraint_index1],self._constraint_points1[None].expand(self.num_envs,-1,-1))
        return (a-b).norm(dim=-1)

    def _measure_constraint_peak(self):
        gaps = self.constraint_gaps()
        peak = gaps.max()
        self.port_joint_speed_peak = torch.maximum(self.port_joint_speed_peak,
            self.robot.data.joint_vel.abs().max())
        self.port_rotary_speed_peak = torch.maximum(self.port_rotary_speed_peak,
            self.robot.data.joint_vel[:, self._port_rotary_index].abs().max())
        self.port_slider_speed_peak = torch.maximum(self.port_slider_speed_peak,
            self.robot.data.joint_vel[:, self._spring_index].abs().max())
        self.port_body_angular_speed_peak = torch.maximum(self.port_body_angular_speed_peak,
            self.robot.data.root_ang_vel_w.norm(dim=-1).max())
        if getattr(self.cfg, "port_record_peaks", False):
            index = gaps.argmax().reshape(1)
            lane = index.div(gaps.shape[1], rounding_mode="floor")
            pin = index.remainder(gaps.shape[1])
            select = lambda value: value.index_select(0, lane).squeeze(0)
            snapshot = {
                "lane": lane.squeeze(0), "pin": pin.squeeze(0),
                "physical_call": lane.new_full((), self.port_physics_calls),
                "episode_time_s": select(self.episode_length_buf)*self.step_dt,
                "initialized": select(self.finish_init), "gaps_m": select(gaps),
                "root_state": select(self.robot.data.root_state_w),
                "joint_pos": select(self.robot.data.joint_pos),
                "joint_vel": select(self.robot.data.joint_vel),
                "previous_motor_effort_Nm": select(self.motor_effort),
            }
            from wheelleg.eval.diagnostics import update_peak_snapshot
            self._constraint_peak_snapshot = update_peak_snapshot(
                getattr(self, "_constraint_peak_snapshot", None), snapshot,
                peak > self.port_constraint_gap_peak)
        self.port_constraint_gap_peak = torch.maximum(self.port_constraint_gap_peak,peak)
        return peak

    @property
    def port_peak_diagnostic(self):
        # Receipt/collector boundary only: no per-policy-step host read.
        if not hasattr(self, "_constraint_peak_snapshot") or not bool(self.port_constraint_gap_peak > 0.):
            return None
        return dict(sample_scope="policy_observation_boundary", **{
            key: value.detach().cpu().tolist() for key, value in self._constraint_peak_snapshot.items()})

    def _get_observations(self):
        observations = super()._get_observations()
        if self._port_ready:
            constraint_peak = self._measure_constraint_peak()
            logs = self.extras.setdefault("log",{})
            if self.wheel_power is not None:
                logs.update(self.wheel_power.logs())
            if self.leg_transmission is not None:
                leg_ids = self._native_leg_index
                q, dq = self.robot.data.joint_pos[:, leg_ids], self.robot.data.joint_vel[:, leg_ids]
                rotor_q, rotor_dq = self.leg_transmission.feedback(q, dq)
                limit = self.cfg.port_real2sim["leg_friction"]["native_effort_limit_nm"]
                logs.update({
                    "Port/leg_transmission/twist_abs_mean_rad": (rotor_q-q).abs().mean(),
                    "Port/leg_transmission/rotor_speed_abs_max_rad_s": rotor_dq.abs().max(),
                    "Port/leg_transmission/native_effort_request_over_limit_fraction":
                        (self.applied_physical_effort[:, self._leg_output_index].abs() > limit).float().mean(),
                })
            projection = self._leg_target_projection_cost()
            observed_height = self._get_observed_height()
            relative_height = (observed_height if self._use_absolute_height() or self._use_leg_length_height()
                               else observed_height-self.ground_z_est)
            height_reference = self._get_height_reward_reference_height(relative_height,
                self.robot.data.body_pos_w[:,self._wheel_link_idx,2])
            height_target = self._get_height_reward_target_height()
            logs.update({
                "Port/leg_target_projection_cost_mean_rad2":projection.mean(),
                "Port/tuck_spring_gate_mean":self.tuck_compensation_gate.mean(),
                "Port/tuck_spring_requested_abs_mean_Nm":self.tuck_compensation_effort.abs().mean(),
                "Port/tuck_spring_requested_abs_max_Nm":self.tuck_compensation_effort.abs().max(),
                "Port/leg_target_projected_fraction":(projection>1.e-10).float().mean(),
                "Port/leg_target_projection_reward_per_policy_step":
                    -self.cfg.port_leg_target_projection_penalty*self.step_dt*projection.mean(),
                "Port/constraint_gap_policy_sample_max_m":constraint_peak,
                "Port/constraint_gap_policy_sample_running_max_m":self.port_constraint_gap_peak.clone(),
                "Port/joint_speed_policy_sample_running_max_mixed_units":self.port_joint_speed_peak.clone(),
                "Port/rotary_speed_policy_sample_running_max_rad_s":self.port_rotary_speed_peak.clone(),
                "Port/spring_slider_speed_policy_sample_running_max_m_s":self.port_slider_speed_peak.clone(),
                "Port/driven_leg_speed_policy_sample_max_rad_s":self.robot.data.joint_vel[:, self._native_leg_index].abs().max(),
                "Port/wheel_speed_policy_sample_max_rad_s":self.robot.data.joint_vel[:, self._native_wheel_index].abs().max(),
                "Port/body_angular_speed_policy_sample_running_max_rad_s":self.port_body_angular_speed_peak.clone(),
                "Port/motor_leg_abs_mean_Nm":self.motor_effort[:, self._leg_output_index].abs().mean(),
                "Port/motor_wheel_abs_mean_Nm":self.motor_effort[:, 2::3].abs().mean(),
                "Port/spring_force_mean_N":self.spring_force.mean(),
                "Port/base_height_mean_m":self.robot.data.root_pos_w[:,2].mean(),
                "Port/height_command_mean_m":height_target.mean(),
                "Port/height_error_abs_mean_m":(height_reference-height_target).abs().mean(),
                "Port/automatic_behavior_stop_enabled":0.,
                "Port/reset_initial_penetration_running_peak_m":self.reset_penetration_peak.clone(),
                "Port/forward_error_abs_mean_m_s":(self.robot.data.root_lin_vel_b[:,0]-self.command[:,0]).abs().mean(),
                "Port/yaw_error_abs_mean_rad_s":(self.robot.data.root_ang_vel_b[:,2]-self.command[:,2]).abs().mean(),
                "Port/training_phase_start_update":float(self.port_training_phase or 0),
                "Port/gas_cancellation_feedforward_enabled":float(getattr(self.cfg,"port_gas_feedforward",True)),
            })
            if self.plant_spring_slider_damping is not None:
                logs["Port/spring_damping_abs_mean_Nm"] = self.spring_damping_torque.abs().mean()
            if getattr(self, "jump_pd_scheduler", None) is not None:
                logs["Port/pd_jump_blend_mean"] = self.jump_pd_scheduler.blend.mean()
            if getattr(self, "ekf_imu", None) is not None:
                if self.ekf_imu.lever_substeps > 1:
                    logs["Port/imu_ekf/lever_residual_rms_m_s2"] = (
                        self.ekf_imu.last_lever_residual.square().sum(dim=1).mean().sqrt())
                logs["Port/imu_ekf/gravity_error_deg_mean"] = self.ekf_imu.last_gravity_error_deg.mean()
                logs["Port/imu_ekf/accel_gate_accept_fraction"] = self.ekf_imu.last_gate_accept.float().mean()
        return observations

    def _get_delay_time_lag_obs(self,delay_attr,cfg_attr,enabled_attr):
        if not self._port_ready:
            return super()._get_delay_time_lag_obs(delay_attr,cfg_attr,enabled_attr)
        if delay_attr=="obs_delay":
            # Preserve the original four privileged age slots, in physics ticks.
            return self.policy_age.float().expand(-1,4)*self.cfg.decimation
        if delay_attr=="act_delay":
            # Original slots are (legs, wheels). The wheel slot is the mean
            # calibrated delay; the receipt retains both actual side values.
            age = torch.zeros(self.num_envs,2,device=self.device)
            if self.leg_timing is not None:
                age[:,0] = self.leg_timing.actuation_ticks.mean(dim=-1)
            age[:,1] = sum(self.wheel_delay_ms)*.0005/self.physics_dt
            if self.wheel_ground_dynamics is not None and self.wheel_ground_dynamics.motor is not None:
                age[:,1] = self.wheel_ground_dynamics.delay_ticks.mean(-1)
            return age
        return super()._get_delay_time_lag_obs(delay_attr,cfg_attr,enabled_attr)

    def _get_dynamic_priv_obs(self,root_quat_inv):
        value = super()._get_dynamic_priv_obs(root_quat_inv)
        if self._port_ready:
            count = self._privileged_extra_joint_count
            stiffness = torch.zeros(self.num_envs,self.robot.num_joints,device=self.device)
            damping = torch.zeros_like(stiffness)
            if getattr(self, "jump_pd_scheduler", None) is not None:
                eff_kp, eff_kd = self.jump_pd_scheduler.current_gains()
                for motor_pair in (self.motor_ids[:2], self.motor_ids[3:5]):
                    stiffness[:, motor_pair] = eff_kp[:, 0, :]
                    damping[:, motor_pair] = eff_kd[:, 0, :]
            else:
                for motor_pair in (self.motor_ids[:2], self.motor_ids[3:5]):
                    stiffness[:, motor_pair] = stiffness.new_tensor(self.cfg.port_leg_kp)
                    damping[:, motor_pair] = damping.new_tensor(self.cfg.port_leg_kd)
            damping[:, self._native_wheel_index] = .5
            ids = self._privileged_extra_actuate_idx
            value[:,:count] = self._clip_scale_critic_component("joint_stiffness",stiffness[:,ids])
            value[:,count:2*count] = self._clip_scale_critic_component("joint_damping",damping[:,ids])
        return value

    def _get_rear2_rear1_joint_limit_terms(self):
        # The source's two positive knee coordinates become mirrored native
        # CAD coordinates. Keep its three penalty formulas, but evaluate the
        # actual 40..110 degree branch and the correct outward velocity signs.
        ids,signs = self._port_knee_ids,self._port_knee_signs
        lower,upper = self._port_knee_limits
        ratio = min(max(float(self.cfg.rear2_rear1_joint_limit_boundary_ratio),0.),.49)
        margin = ((upper-lower)*ratio).clamp_min(1.e-6)
        position = self.joint_pos[:,ids]*signs
        below = ((lower+margin-position)/margin).clamp_min(0.)
        above = ((position-upper+margin)/margin).clamp_min(0.)
        torque = self.robot.data.applied_torque[:,ids]*signs
        velocity = self.joint_vel[:,ids]*signs
        return ((below+above).square().sum(-1),
            ((-torque).clamp_min(0.)*below+torque.clamp_min(0.)*above).square().sum(-1),
            ((-velocity).clamp_min(0.)*below+velocity.clamp_min(0.)*above).square().sum(-1))
