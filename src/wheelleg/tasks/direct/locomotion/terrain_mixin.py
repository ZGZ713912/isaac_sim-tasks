"""V9 native terrain adapter. Sensors below are reward and diagnostic inputs only."""
from __future__ import annotations

import math

import torch
from isaaclab.utils.math import quat_apply, quat_mul, quat_conjugate

from wheelleg.rewards.terrain import slope_geometry, slope_height, slope_leg_lengths


class TerrainEnvironmentMixin:
    def _spawn_v9_terrain(self, material):
        import isaaclab.sim as sim_utils
        from pxr import Gf, Usd, UsdGeom
        s = self._early_schedule
        if s.terrain is None:
            return
        t = s.terrain
        origin = self.terrain.env_origins.cpu()
        slope_cfg = s.spec.get("slope")
        if slope_cfg is not None:
            normals, rotations, centers = [x.cpu() for x in slope_geometry(t.slope_angle,t.slope_yaw,slope_cfg)]
        self._terrain_normal_readback_min_dot = 1.
        for task in ("slope","step_down","bump"):
            for i in s.mask(task).nonzero().flatten().tolist():
                path = self.scene.env_prim_paths[i]
                world = UsdGeom.Xformable(self.sim.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
                offset = origin[i]-torch.tensor(tuple(world))
                if task == "slope":
                    cfg = sim_utils.CuboidCfg(size=(slope_cfg["box_length_m"],slope_cfg["box_width_m"],slope_cfg["box_thickness_m"]),
                        collision_props=sim_utils.CollisionPropertiesCfg(),physics_material=material)
                    cfg.func(path+"/Slope",cfg,translation=tuple((offset+centers[i]).tolist()),orientation=tuple(rotations[i].tolist()))
                    matrix = UsdGeom.Xformable(self.sim.stage.GetPrimAtPath(path+"/Slope")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                    normal = matrix.TransformDir(Gf.Vec3d(0.,0.,1.)).GetNormalized()
                    dot = float(torch.dot(torch.tensor(tuple(normal)),normals[i]))
                    self._terrain_normal_readback_min_dot = min(self._terrain_normal_readback_min_dot,dot)
                    if dot <= .9999:
                        raise ValueError("Slope USD normal differs from the scalar-first quaternion contract")
                elif task == "step_down":
                    c,h = s.spec[task],float(t.terrain_height[i])
                    cfg = sim_utils.CuboidCfg(size=(c["box_length_m"],c["box_width_m"],h),
                        collision_props=sim_utils.CollisionPropertiesCfg(),physics_material=material)
                    cfg.func(path+"/StepDown",cfg,translation=tuple((offset+offset.new_tensor([c["box_length_m"]/2,0.,h/2])).tolist()))
                else:
                    c,h,yaw = s.spec[task],float(t.terrain_height[i]),float(t.bump_yaw[i])
                    length = float(t.bump_course.length[i]) if t.bump_course else c["strip_length_m"]
                    for k in range(4 if not t.bump_course or t.bump_course.series[i] else 1):
                        width = float(t.strip_widths[i,k]); along = float(t.strip_starts[i,k])+width/2
                        side = float(t.strip_offsets[i,k])
                        cfg = sim_utils.CuboidCfg(size=(width,length,h),
                            collision_props=sim_utils.CollisionPropertiesCfg(),physics_material=material)
                        cfg.func(path+f"/Bump_{k}",cfg,
                            translation=tuple((offset+offset.new_tensor([along*math.cos(yaw)-side*math.sin(yaw),along*math.sin(yaw)+side*math.cos(yaw),h/2])).tolist()),
                            orientation=(math.cos(yaw/2),0.,0.,math.sin(yaw/2)))
        if "balls" in t.ids:
            from wheelleg.tasks.direct.locomotion.ball_field import BallField
            self.ball_field = BallField(s, self.cfg.seed)
            self.ball_field.disabled = getattr(self.cfg, "port_skip_balls_diagnostic", False)
            if not self.ball_field.disabled:
                self.ball_field.spawn(self.sim.stage, self.scene.env_prim_paths, self.terrain.env_origins)

    def _reset_v9_terrain(self, env_ids):
        s,t = self.task_schedule,self.task_schedule.terrain
        if t is None:
            return
        self.terrain_objectives.reset(env_ids)
        ids = env_ids[t.terrain_lane[env_ids]]
        if not len(ids):
            return
        root = self.robot.data.default_root_state[ids].clone()
        root[:,:3] = self.terrain.env_origins[ids]
        root[:,0] += t.start_x[ids]; root[:,1] += t.start_y[ids]
        root[:,3:7] = 0.
        root[:,3],root[:,6] = (t.yaw[ids]/2).cos(),(t.yaw[ids]/2).sin()
        lengths = (s.height[ids,None]-.06).expand(-1,2).clone()
        slope = s.mask("slope")[ids] & t.active[ids]
        sid = ids[slope]
        lengths[slope] = slope_leg_lengths(s.height[sid],t.slope_angle[sid],t.slope_yaw[sid],t.yaw[sid])
        q = self.reset_lookup.sample(lengths,torch.zeros_like(lengths))
        minimum = self.collision_support.minimum_z(q,root[:,3:7])
        lift = torch.where(s.mask("step_down")[ids] & t.active[ids],t.terrain_height[ids],0.)
        if self.ball_field is not None:
            # Account for ball tops and the 2 mm clearance already added to the floor.
            balls = self.ball_field.cfg
            ball_lift = balls["diameter_m"]+balls["reset_clearance_m"]-.001
            lift += torch.where(s.mask("balls")[ids] & t.active[ids],ball_lift,0.)
        root[:,2] += -minimum+.002+lift
        if len(sid):
            cfg = s.spec["slope"]
            local = root[slope,:2]-self.terrain.env_origins[sid,:2]
            plane = slope_height(local,t.slope_angle[sid],t.slope_yaw[sid],cfg)
            root[slope,2] = self.terrain.env_origins[sid,2]+plane+s.height[sid]+.005
            _,rotation,_ = slope_geometry(t.slope_angle[sid],t.slope_yaw[sid],cfg)
            relative = quat_mul(quat_conjugate(rotation),root[slope,3:7])
            # Select the chassis: tilted wheel AABBs conservatively extend below
            # their actual cylinders and cannot serve as a penetration oracle.
            minimum_plane = self.collision_support.minimum_z(q[slope],relative,body_names=("base_link",),exact=True)
            separation = (s.height[sid]+.005)*t.slope_angle[sid].cos()
            clearance = minimum_plane+separation
            if (clearance < .02).any():
                raise ValueError("Slope reset chassis clearance is below 2 cm")
        root[:,7:] = 0.
        self.robot.write_joint_state_to_sim(q,torch.zeros_like(q),None,ids)
        self.robot.write_root_state_to_sim(root,ids)
        self.predefined_reset_ground_zero_torque_until_time[ids] = 0.
        if self.ball_field is not None:
            self.ball_field.reset(ids,self.terrain.env_origins)

    def _com_state(self):
        data,weights = self.robot.data,self._mixed_mass_fractions
        return ((data.body_com_pos_w[...,2]*weights).sum(-1)-self.terrain.env_origins[:,2],
                (data.body_com_lin_vel_w[...,2]*weights).sum(-1))

    def _observe_v9_terrain(self, age, xy, bottom, support, force_z, height, nonwheel, *, leg_reach,
                            com_vz=None, heading=None, forward_speed=None,
                            wheel_body_x=None, pitch_rate=None, force_along=None):
        data = self.robot.data
        if heading is None:
            heading = quat_apply(data.root_quat_w, self._mixed_forward_axis)[:, :2]
            heading = heading/heading.norm(dim=-1,keepdim=True).clamp_min(1e-6)
        speed = (data.root_lin_vel_w[:,:2]*heading).sum(-1) if forward_speed is None else forward_speed
        slip = None
        if self.ball_field is not None:
            offset = quat_apply(data.body_quat_w[:, self._mixed_wheel_index],self._mixed_wheel_offset.expand(self.num_envs,-1,-1))
            omega = data.body_ang_vel_w[:, self._mixed_wheel_index]
            center_velocity = data.body_lin_vel_w[:, self._mixed_wheel_index]+torch.cross(omega,offset,dim=-1)
            lateral = torch.stack((-heading[:,1],heading[:,0],torch.zeros_like(heading[:,0])),-1)
            rolling_speed = (omega*lateral[:,None]).sum(-1)*self._mixed_wheel_radius
            slip = (rolling_speed-(center_velocity[...,:2]*heading[:,None]).sum(-1)).abs().mean(-1)
        if com_vz is None:
            _,com_vz = self._com_state()
        root_xy = data.root_pos_w[:,:2]-self.terrain.env_origins[:,:2]
        power = None
        if self.cfg.port_mixed_spec.get("bump", {}).get("side_offset_m"):
            dq = data.joint_vel[:, self._native_leg_index]
            power = (self.motor_effort[:, self._leg_output_index]*dq).reshape(-1, 2, 2).sum(-1)
        self.terrain_objectives.observe(age,root_xy,xy,bottom,support,force_z,height,
            data.root_lin_vel_w[:,2],data.projected_gravity_b,speed,self.command[:,0],nonwheel,
            com_vz,slip,self.jump_observer,leg_reach=leg_reach,leg_power=power,
            wheel_body_x=wheel_body_x,pitch_rate=pitch_rate,force_along=force_along)

    def _log_v9_terrain(self, logs):
        from wheelleg.curriculum.terrain import STAND,SPIN,DRIVE,JUMP
        s,t,o = self.task_schedule,self.task_schedule.terrain,self.terrain_objectives
        from wheelleg.eval.diagnostics import level_statistics, masked_mean
        difficulty = torch.where(s.mask("jump"),s.apex,0.)
        if s.spin_course is not None:
            difficulty = torch.where(s.mask("spin"), self.command[:, 2].abs()*(30./math.pi), difficulty)
        if s.has_platform:
            difficulty = torch.where(s.mask("platform"),s.rise,difficulty)
        difficulty = torch.where(s.mask("slope"),torch.rad2deg(t.slope_angle)*t.active,difficulty)
        difficulty = torch.where(s.mask("step_down") | s.mask("bump"),t.terrain_height*t.active,difficulty)
        if o.balls is not None:
            difficulty = torch.where(s.mask("balls"),t.coverage,difficulty)
        stats = level_statistics(s.role,s.task_counts,o.roll,o.pitch,o.hold.radius,o.hold.radius_max,
            o.flight_landing_window,self._mixed_age(),difficulty,self.cfg.port_mixed_spec["level"]["reset_grace_s"])
        for i,task in enumerate(s.tasks):
            for key in ("roll_abs_mean_deg","pitch_abs_mean_deg","tilt_over_3deg_fraction","tilt_over_6deg_fraction",
                        "ordinary_tilt_over_3deg_fraction","ordinary_tilt_over_6deg_fraction","flight_landing_tilt_over_6deg_fraction"):
                logs["Level/"+task+"/"+key] = stats[key][i]
            logs["Hold/"+task+"/radius_mean_m"] = stats["radius_mean_m"][i]
            logs["Hold/"+task+"/radius_max_m"] = stats["radius_max_m"][i]
            logs["Mixed/"+task+"/difficulty_mean"] = stats["difficulty_mean"][i]
        limits = t.limits()
        scalar = lambda x: torch.full((), float(x), device=s.height.device)
        logs["Mixed/slope/angle_limit_deg"] = scalar(limits["slope"])
        logs["Mixed/slope/jump_prob"] = scalar(limits["jump_probability"])
        for mode,name in ((SPIN,"spin"),(STAND,"stand"),(DRIVE,"drive"),(JUMP,"jump")):
            logs["Mixed/slope/"+name+"_envs"] = (s.mask("slope") & t.active & (t.mode == mode)).sum().float()
        logs["Mixed/slope/flat_envs"] = (s.mask("slope") & ~t.active).sum().float()
        spin = s.mask("slope") & (t.mode == SPIN)
        logs["Mixed/slope/spin_rpm_abs_mean"] = t.spin_rpm.masked_fill(~spin, 0.).sum()/spin.sum().clamp_min(1)
        logs["Mixed/slope/spin_rpm_difficulty_mean"] = logs["Mixed/slope/spin_rpm_abs_mean"]
        logs["Mixed/slope/segment_success_count_per_step"] = o.slope_event.sum()
        down = o.step_down
        logs["Mixed/step_down/height_limit_m"] = scalar(limits["step_down"])
        logs["Mixed/step_down/window_envs"] = down.interval_window.sum().float()
        for name in ("success","stumble","timeout"):
            logs["Mixed/step_down/"+name+"_count_per_step"] = getattr(down,name+"_event").sum().float()
        mask = s.mask("step_down")
        logs["Mixed/step_down/landing_force_peak_bw"] = masked_mean(down.force_peak/down.weight, mask)
        logs["Mixed/step_down/window_tilt_max_deg_mean"] = masked_mean(down.max_tilt_w, mask)
        logs["Mixed/step_down/speed_ratio_min_mean"] = masked_mean(down.min_ratio_w, mask)
        if down.support_cfg is not None:
            window = down.window & ~down.timeout
            logs["Mixed/step_down/transfer_envs"] = (window & ~down.landed).sum().float()
            logs["Mixed/step_down/post_landing_envs"] = (window & down.landed).sum().float()
            logs["Mixed/step_down/lower_support_wheels_mean_count"] = (
                (window[:, None] & down.lower_contact).sum()/window.sum().clamp_min(1))
            for side, index in (("left", 0), ("right", 1)):
                acquired = down.support_acquired[:, index] & mask
                logs[f"Mixed/step_down/{side}_first_support_delay_s"] = (
                    (down.first_support_delay[:, index]*acquired).sum()/acquired.sum().clamp_min(1))
                logs[f"Mixed/step_down/{side}_support_acquired_envs"] = acquired.sum().float()
            logs["Mixed/step_down/unsupported_time_s_mean"] = masked_mean(down.support_delay_integral, mask)
            if down.active_suspension:
                logs["Mixed/step_down/pre_land_drop_max_m_mean"] = masked_mean(down.pre_land_drop_max, mask)
                logs["Mixed/step_down/dual_hold_done_fraction"] = masked_mean(down.dual_hold_done.float(), mask)
        if o.bump is not None:
            bump,mask = o.bump,s.mask("bump")
            logs["Mixed/bump/height_limit_m"] = scalar(limits["bump"])
            if bump.unilateral:
                for side, side_mask in (("left", t.strip_offsets > 0), ("right", t.strip_offsets < 0)):
                    logs[f"Bump/{side}_passed"] = (bump.passed_now & side_mask).sum().float()
                    logs[f"Bump/{side}_attempts"] = (bump.done_now & side_mask).sum().float()
                    logs[f"Bump/{side}_tuck_m_sum"] = (bump.peak_tuck*bump.done_now*side_mask).sum()
                    logs[f"Bump/{side}_work_J_sum"] = (bump.work*bump.done_now*side_mask).sum()
                    if bump.reflex is not None:
                        logs[f"Bump/{side}_mount_sum"] = (bump.best_mount*bump.done_now*side_mask).sum()
                    if bump.suspension:
                        logs[f"Bump/{side}_fork_m_sum"] = (bump.peak_fork_x*bump.done_now*side_mask).sum()
                        logs[f"Bump/{side}_lift_time_s_sum"] = (bump.lift_time*bump.lift_done*bump.done_now*side_mask).sum()
                        logs[f"Bump/{side}_lift_done_count"] = (bump.lift_done*bump.done_now*side_mask).sum().float()
                if bump.reflex is not None:
                    logs["Bump/impacted_count_per_step"] = bump.impacted_now.sum().float()
                    logs["Bump/pre_stall_count_per_step"] = bump.pre_stall_count.sum()
            logs["Mixed/bump/strip_success_count_per_step"] = bump.success_count.sum()
            logs["Mixed/bump/strip_failure_count_per_step"] = bump.failure_count.sum()
            logs["Mixed/bump/window_tilt_max_deg_mean"] = masked_mean(bump.max_tilt.amax(-1), mask)
            logs["Mixed/bump/speed_ratio_min_mean"] = masked_mean(bump.min_ratio.amin(-1), mask)
            logs["Mixed/bump/height_dev_max_m_mean"] = masked_mean(bump.max_hdev.amax(-1), mask)
        if o.balls is not None:
            balls,mask = o.balls,s.mask("balls")
            logs["Mixed/balls/coverage"] = masked_mean(t.coverage, mask)
            logs["Mixed/balls/tilt_max_deg_mean"] = masked_mean(balls.max_tilt, mask)
            logs["Mixed/balls/radius_max_m_mean"] = masked_mean(balls.max_radius, mask)
            logs["Mixed/balls/wheel_slip_mean_m_s"] = masked_mean(balls.slip_sum/balls.samples.clamp_min(1.), mask)
        if not getattr(self,"port_sequence_metrics_in_runner",False):
            logs.update(o.metrics())
