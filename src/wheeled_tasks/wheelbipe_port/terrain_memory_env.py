"""Kinematic gimbal + encoder odometry pilot. The V31 physical gimbal remains locked."""
import math
import torch
from .auto_jump import support_geometry
from .elevation_map import EgocentricElevationMap, ElevationMapConfig
from .perceptive_depth import measure_noisy_depth
from .stair_env import StairPerceptiveEnv
from .terrain_memory import optical_pose, register_frame
from .tof_array import rolling_twist, rotate_planar


class MemoryEnv(StairPerceptiveEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.settings = self.v102_spec["memory"]
        self.encoder = self.asset.encoder_geometry(self.device)
        self.hip_axes = torch.stack((self.encoder.side0_hip_axis_b, self.encoder.side1_hip_axis_b))
        self.wheel_axes = torch.stack((self.encoder.side0_wheel_axis_b, self.encoder.side1_wheel_axis_b))
        self.encoder_ids = [self.motor_ids[i] for i in (0, 1, 3, 4)]
        self.wheel_obs_ids = [4+i for i in self.wheel_target_order]
        self.grid = EgocentricElevationMap(self.num_envs, self.device, ElevationMapConfig(
            x_min_m=-.8, y_min_m=-.8, y_max_m=.8, max_age_s=3.,
            profile_x_min_m=-.4, profile_x_max_m=1.55))
        self.nominal_rays = torch.from_numpy(self.depth_cfg.rays()).to(self.device).reshape(-1, 3)
        self.odom = self.speed.new_zeros((self.num_envs, 3))
        self.last_odom = torch.zeros_like(self.odom)
        self.scan = self.speed.new_zeros((self.num_envs, 9))
        self.last_time = torch.zeros_like(self.speed)
        self.fresh_count = torch.zeros_like(self.speed)
        self.last_frame = torch.full_like(self.speed, -1.)
        geom = self.v102_spec["geometry"]
        for name, body in geom["bodies"].items():
            self.collision_support.bounds[name] = tuple(self.speed.new_tensor(v) for v in body["bounds"])
        self.occluded = torch.zeros_like(self.nominal_rays[:, 0], dtype=torch.bool)
        self.occluded[geom["occluded"]] = True

    def _custom_reset_random(self, ids):
        super()._custom_reset_random(ids)
        if not hasattr(self, "grid"):
            return
        self.grid.reset(ids)
        for t in (self.odom, self.last_odom, self.last_time, self.fresh_count):
            t[ids] = 0
        self.last_frame[ids] = -1
        self.scan[ids] = torch.rand(len(ids), 9, device=self.device, generator=self.generator)

    def _estimate(self):
        q = self.obs_joint_pos[:, self.leg_target_order] + self.default_joint_pos[:, self.encoder_ids]
        dq = self.obs_joint_vel[:, self.leg_target_order]
        g = self.encoder(q, dq)
        gyro = self.obs_root_ang_vel_b
        gravity, h, _ = support_geometry(self.obs_projected_gravity_b, g["wheel_body_m"],
                                            g["wheel_body_velocity_m_s"], gyro, self.radius)
        twist = rolling_twist(g, gravity, gyro, self.hip_axes, self.wheel_axes, dq,
                              self.obs_joint_vel[:, self.wheel_obs_ids], self.radius)
        valid = g["valid"].all(-1) & (gravity[:, 2] < -.55) & torch.isfinite(twist).all(1)
        dt = (self.sim_time_s - self.last_time).clamp(0., .025)
        delta = torch.where(valid[:, None], twist*dt[:, None], torch.zeros_like(twist))
        self.odom[:, :2] += rotate_planar(delta[:, :2], self.odom[:, 2]+delta[:, 2]*.5)
        self.odom[:, 2] += delta[:, 2]
        self.last_time.copy_(self.sim_time_s)
        return gravity, h.mean(1), valid

    def _step_depth_substep(self):
        t, s = self.sim_time_s, self.scan
        due = self.transport.due_mask(t)
        if due.any():
            gravity, h, valid = self._estimate()
            phase = 2*math.pi*s[:, 1] + (1.+3.*s[:, 2])*t
            yaw = (s[:, 3]-.5)*.42 + (.1+.45*s[:, 4])*phase.sin()
            pitch = .16*(phase*.63).cos()
            r, lens = optical_pose(yaw, pitch, self.lens_body_sim)
            root = self.robot.data.root_link_pose_w
            radial = self.bank.raycaster.cast_rays(
                self.patch_ids, root[:, :3] - self.terrain.env_origins, root[:, 3:7],
                self.rays_body @ r.transpose(1, 2), lens, self.depth_cfg.near_m, self.depth_cfg.far_m)
            radial[:, self.occluded] = torch.inf
            measured = measure_noisy_depth(radial.reshape_as(self.transport.latest_depth),
                                           self.depth_cfg, self.generator)
            # Encoder zero error plus a short-horizon relative attitude drift proxy.
            angle_err = (s[:, 5:7]-.5)*(.018+.002*t[:, None])
            pose = torch.cat((self.odom, h[:, None], gravity,
                              torch.stack((yaw, pitch), 1)+angle_err), 1)
            p = self.settings["blind_episode_probability"]
            dt = t - (.5 + 2*s[:, 7])
            burst = (s[:, 0] < p+self.settings["burst_episode_probability"]) & (dt >= 0) & (dt < .3+2*s[:, 8])
            unavailable = (s[:, 0] < p) | burst | ~valid | self.blind
            measured[unavailable] = torch.inf
            self.transport.enqueue(due, t, measured, pose)
        self.transport.deliver(t)

    def _build_depth_obs(self):
        _, _, good = self._estimate()
        delta = rotate_planar(self.odom[:, :2]-self.last_odom[:, :2], -self.last_odom[:, 2])
        self.grid.predict_motion(delta[:, 0], delta[:, 1], self.odom[:, 2]-self.last_odom[:, 2], self.step_dt)
        self.last_odom.copy_(self.odom)
        age = self.transport.newest_age(self.sim_time_s)
        depth = self.transport.latest_depth
        pose = self.transport.latest_pose
        healthy = (good & (age < self.settings["exposure_timeout_s"])
                   & torch.isfinite(depth).flatten(1).any(1) & torch.isfinite(pose).all(1))
        if self.blind or self.flatten_depth:
            healthy.zero_()
        fresh = healthy & (self.transport.newest_time > self.last_frame)
        self.grid.reset((~healthy).nonzero(as_tuple=True)[0])
        self.fresh_count.copy_(torch.where(healthy, self.fresh_count+fresh.float(), 0.))
        self.last_frame.copy_(self.transport.newest_time)
        if fresh.any():
            xy, z, valid = register_frame(depth, self.nominal_rays, self.lens_body_nom, pose, self.odom)
            self.grid.update_points(xy, z, valid, env_mask=fresh, point_age_s=age.clamp_max(1))
        self.grid.confidence.masked_fill_(self.grid.age >= self.grid.cfg.max_age_s, 0.)
        profiles = self.grid.sample_wheel_profiles()
        health = ((self.fresh_count-self.settings["reacquire_frames"]+1) /
                  (self.settings["blend_s"]*self.depth_cfg.rate_hz)).clamp(0., 1.)
        self.extras.setdefault("log", {}).update({
            "V102/Memory/active_fraction": (health > 0).float().mean(),
            "V102/Memory/under_wheel_confidence": profiles[:, :, 6:12, 1].mean(),
            "V102/Memory/scan_abs_yaw_rad": pose[:, 7].abs().mean(),
        })
        meta = torch.stack((pose[:, 7].sin(), pose[:, 7].cos(), pose[:, 8], health), 1)
        result = torch.cat((super()._build_depth_obs(), profiles.flatten(1), meta), 1)
        return torch.where(healthy[:, None], result, 0.)
