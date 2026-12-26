"""V33 flat spin sampling, phase-specific shaping and diagnostics."""
import math

import torch


RPM = 30./math.pi


class SpinCourse:
    def __init__(self, schedule):
        self.s = schedule
        self.cfg = schedule.spec["spin_course"]
        self.bins = schedule.height.new_tensor(self.cfg["height_bins_m"])
        for name in ("mode", "goal", "origin", "start", "duration", "stance", "next_stance", "last_radius", "last_error"):
            setattr(self, name, torch.zeros_like(schedule.height))

    def reset(self, ids):
        self.mode[ids] = self.s.random(len(ids))
        self.goal[ids] = 0.
        self.last_radius[ids] = 0.
        self.last_error[ids] = 0.

    def sample(self, ids, age, ceiling, height_range):
        s = self.s
        old, mode = self.goal[ids], self.mode[ids]
        new = s.commands[ids, 2]
        capped = s.random(len(ids)) < self.cfg["cap_probability"]
        mag = torch.where(capped, ceiling, new.abs())
        # 50% long holds, 20% same-direction changes, 20% ramp, 10% step.
        sign = torch.where(old == 0., new.sign(), torch.where(mode >= .7, -old.sign(), old.sign()))
        # Reserve explicit low and nominal holds in both directions.
        choice = s.random(len(ids))
        fixed = self.bins[(choice*5.).long().clamp_max(3)].clamp(*height_range)
        initial = torch.where(choice < .7, fixed, s.height[ids])
        self.stance[ids] = torch.where(old == 0., initial, self.stance[ids])
        self.next_stance[ids] = torch.where(self.stance[ids] <= .265, .305, .23).clamp(*height_range)
        s.wave_active[ids] = (mode >= .4) & (mode < .5)
        self.origin[ids], self.start[ids] = old, age[ids]
        mag = torch.where((mode >= .7) & (old != 0.), old.abs(), mag)
        self.goal[ids] = sign*mag
        low, high = self.cfg["ramp_s"]
        ramp = low+(high-low)*s.random(len(ids))
        self.duration[ids] = ((old != 0.) & (mode >= .7) & (mode < .9))*ramp
        s.next_sample[ids] = age[ids]+torch.where(mode < .5, 12., 5.)

    def step(self, age):
        s = self.s
        elapsed = age-self.start
        self.spin = s.mask("spin")
        fraction = torch.where(self.duration > 0., (elapsed/self.duration.clamp_min(.01)).clamp(0., 1.), 1.)
        s.commands[:, 2] = torch.where(self.spin, torch.lerp(self.origin, self.goal, fraction), s.commands[:, 2])
        # 20% of spin lanes practice RMCS height changes at constant RPM.
        change = self.spin & (self.mode >= .2) & (self.mode < .4)
        delta = self.next_stance-self.stance
        returning = elapsed >= 7.
        elapsed_change = (elapsed-torch.where(returning, 7., 2.)).clamp_min(0.)
        travel = elapsed_change*self.cfg["height_rate_m_s"]
        self.height_transition = change & (elapsed >= 2.) & (travel < delta.abs()+.4)
        offset = delta.sign()*torch.minimum(delta.abs(), travel)
        new_height = torch.where(returning, self.next_stance-offset, self.stance+offset)
        s.height.copy_(torch.where(self.spin, torch.where(change, new_height, self.stance), s.height))
        flipped = self.spin & (self.origin*self.goal < 0.)
        self.steady = self.spin & (elapsed >= self.cfg["settle_s"])
        self.reverse = flipped & ~self.steady
        self.after = flipped & self.steady
        self.first = self.spin & (self.origin == 0.)
        self.changed = elapsed < 1e-5

    def shape(self, terms, cmd, omega, obj, height, requested):
        self.height_error = height-requested
        self.requested = requested.clone()
        scaled = self.height_error.abs()/self.cfg["height_width_m"]
        # Cauchy tracking retains a gradient at 10-17 cm overshoot.
        gate = 1./(1.+scaled.square())
        terms["spin_height_hold"] = self.spin*gate
        terms["spin_height"] = self.spin*(torch.sqrt(1.+scaled.square())-1.)
        for key in ("track_ang_vel_z", "spin_wide_tracking"):
            terms[key] = torch.where(self.spin, terms[key]*(.2+.8*gate), terms[key])
        hold = obj.hold
        err = (cmd-omega).abs()
        tilt = torch.maximum(obj.roll.abs(), obj.pitch.abs())
        stable = torch.exp(-(tilt/6.).square())
        # Preserve the local quadratic. Avoid a flat cost beyond 8 rad/s and
        # reduce the price of inevitable error during braking.
        core = err.clamp_max(3.)
        cost = .25*core.square()+.6*(err-core)
        terms["track_ang_vel_z_square"] = torch.where(self.spin,
            cost*torch.where(self.reverse, .25, 1.), terms["track_ang_vel_z_square"])
        terms["spin_capture"] = (self.spin & (cmd.abs()*RPM >= 100.))*stable*gate*torch.exp(-(err/3.).square())
        remaining = (self.goal-omega).abs()
        progress = self.last_error-remaining
        terms["spin_reverse"] = self.reverse*(~self.changed)*(progress.clamp(-1., 1.)*stable- (tilt/6.).square().clamp_max(5.))
        self.last_error.copy_(remaining)
        d = hold.radius
        terms["position_hold"] = torch.where(self.spin, hold.valid*torch.exp(-(d/.1).square()), terms["position_hold"])
        # Exact potential difference: a fast excursion followed by a slow
        # return must not earn net credit from clipping the outbound cost.
        terms["spin_return"] = self.spin*hold.valid*20.*((self.last_radius/.3).tanh()-(d/.3).tanh())
        self.last_radius.copy_(d)

    def log(self, logs, cmd, omega, obj, reward, done):
        tilt = torch.maximum(obj.roll.abs(), obj.pitch.abs())
        values = torch.stack((cmd.abs()*RPM, omega*cmd.sign()*RPM, (cmd-omega).abs()*RPM,
            obj.hold.radius, tilt, (tilt > 6.).float(), reward, done.float(),
            (self.goal-omega).abs()*RPM, self.height_error.abs(), self.height_error,
            (self.height_error.abs() > .03).float(), self.requested), 1)
        labels = ("command_rpm", "along_rpm", "mae_rpm", "radius_m", "tilt_deg",
                  "over6_fraction", "paid", "terminated_fraction", "goal_mae_rpm", "height_mae_m",
                  "height_bias_m", "height_over3cm_fraction", "height_target_m")
        steady = self.steady & ~self.after & ~self.height_transition & ~self.s.wave_active
        high = steady & (cmd.abs()*RPM >= 135.)
        masks = dict(steady=steady, at150=steady & (cmd.abs()*RPM >= 149.99),
                     high_low=high & (self.requested < .27), high_mid=high & (self.requested >= .27) & (self.requested < .35),
                     high_tall=high & (self.requested >= .35), high_positive=high & (cmd > 0.),
                     high_negative=high & (cmd < 0.), height_change=self.height_transition,
                     wave=self.spin & self.s.wave_active, ramp=self.reverse & (self.duration > 0.), step=self.reverse & (self.duration == 0.),
                     post_reverse=self.after, startup=self.first & ~self.steady,
                     same_direction=self.spin & ~self.first & ~self.steady & ~self.reverse)
        for direction, selected in (("positive", cmd > 0.), ("negative", cmd < 0.)):
            low = high & selected & (self.requested < .27)
            prefix = f"Spin/high_low_{direction}/"
            logs[prefix+"envs"] = low.sum().float()
            logs[prefix+"height_error_m_sum"] = (self.height_error.abs()*low).sum()
            logs[prefix+"height_bias_m_sum"] = (self.height_error*low).sum()
            logs[prefix+"along_rpm_sum"] = (omega*cmd.sign()*RPM*low).sum()
        weights = torch.stack(list(masks.values())).float()
        counts = weights.sum(1)
        totals = weights @ values
        means = totals/counts[:, None].clamp_min(1.)
        for i, phase in enumerate(masks):
            prefix = f"Spin/{phase}/"
            logs[prefix+"envs"] = counts[i]
            for j, label in enumerate(labels):
                logs[prefix+label] = means[i, j]
                # Ratio of rollout sums remains meaningful for sparse windows.
                logs[prefix+label+"_sum"] = totals[i, j]


MODE_WORLD_LOCK = 0
MODE_WORLD_SLEW = 1
MODE_WORLD_SCAN = 2
MODE_TORQUE_BURST = 3
MODE_PASSIVE_DRAG = 4
MODE_CHASSIS_FOLLOW = 5
_GIMBAL_SEGMENTS = 24
_MODE_KEYS = ("world_lock", "world_slew", "world_scan", "torque_burst", "drag_or_coupled")


def _wrap_pi(angle):
    return torch.remainder(angle + math.pi, 2. * math.pi) - math.pi


def _quat_yaw(quat_wxyz):
    w, x, y, z = quat_wxyz.unbind(-1)
    return torch.atan2(2. * (w * z + x * y), 1. - 2. * (y * y + z * z))


def validate_gimbal_scan(cfg, total_updates):
    def finite(x):
        return type(x) in (int, float) and math.isfinite(x)

    def pair(val, *, positive=False, nonneg=False):
        if not isinstance(val, list) or len(val) != 2 or not all(map(finite, val)) or val[0] > val[1]:
            return False
        if positive and val[0] <= 0.:
            return False
        if nonneg and val[0] < 0.:
            return False
        return True

    mode = cfg.get("mode", "chassis_sine")
    ramp = cfg.get("ramp")
    if (not isinstance(ramp, list) or len(ramp) != 2 or not all(type(v) is int for v in ramp)
            or not 0 <= ramp[0] < ramp[1] <= total_updates):
        raise ValueError("Invalid gimbal_scan.ramp")
    if mode == "chassis_sine":
        for key in ("amplitude_rad", "period_min_s", "period_max_s", "kp", "kd", "cap_nm"):
            val = cfg.get(key)
            if not isinstance(val, list) or len(val) != 2 or not all(finite(v) and v > 0. for v in val):
                raise ValueError(f"Invalid gimbal_scan.{key}")
        if any(lo > hi for lo, hi in zip(cfg["period_min_s"], cfg["period_max_s"])):
            raise ValueError("Invalid gimbal_scan period bounds")
        return
    if mode != "world_randomized":
        raise ValueError(f"Unsupported gimbal_scan.mode: {mode}")
    for key in ("hardware_max_torque_nm", "no_load_speed_rad_s", "zero_torque_speed_rad_s",
                "nominal_kp", "nominal_kd", "nominal_cap_nm"):
        val = cfg.get(key)
        if not isinstance(val, list) or len(val) != 2 or not all(finite(v) and v > 0. for v in val):
            raise ValueError(f"Invalid gimbal_scan.{key}")
    if any(lo >= hi for lo, hi in zip(cfg["no_load_speed_rad_s"], cfg["zero_torque_speed_rad_s"])):
        raise ValueError("gimbal_scan.no_load_speed_rad_s must be below zero_torque_speed_rad_s")
    if any(nom > hw for nom, hw in zip(cfg["nominal_cap_nm"], cfg["hardware_max_torque_nm"])):
        raise ValueError("gimbal_scan.nominal_cap_nm exceeds hardware_max_torque_nm")
    for key in ("reset_yaw_range_rad", "reset_pitch_range_rad", "pitch_target_limits_rad", "scan_drift_rad_s"):
        if not pair(cfg.get(key)):
            raise ValueError(f"Invalid gimbal_scan.{key}")
    p_lo, p_hi = cfg["pitch_target_limits_rad"]
    if not (-0.5236 <= p_lo < p_hi <= 0.6109):
        raise ValueError("gimbal_scan.pitch_target_limits_rad must stay within CAD [-30, +35] deg")
    if not (p_lo <= cfg["reset_pitch_range_rad"][0] <= cfg["reset_pitch_range_rad"][1] <= p_hi):
        raise ValueError("gimbal_scan.reset_pitch_range_rad must lie inside pitch_target_limits_rad")
    for key in ("initial_hold_s", "segment_duration_s", "slew_delta_yaw_rad", "burst_duration_s"):
        if not pair(cfg.get(key), positive=True):
            raise ValueError(f"Invalid gimbal_scan.{key}")
    for key in ("kp_range", "kd_range", "cap_nm_range", "slew_rate_rad_s",
                "scan_amplitude_rad", "scan_period_s", "burst_torque_nm"):
        axes = cfg.get(key)
        if not isinstance(axes, list) or len(axes) != 2 or not all(pair(ax, positive=True) for ax in axes):
            raise ValueError(f"Invalid gimbal_scan.{key}")
    for ax in range(2):
        hw = cfg["hardware_max_torque_nm"][ax]
        if cfg["cap_nm_range"][ax][1] > hw or cfg["burst_torque_nm"][ax][1] > hw:
            raise ValueError("gimbal_scan torque ranges exceed hardware_max_torque_nm")
    fric = cfg.get("yaw_friction")
    if (not isinstance(fric, dict)
            or not pair(fric.get("coulomb_nm"), nonneg=True)
            or not pair(fric.get("viscous_nm_s_per_rad"), nonneg=True)
            or not pair(fric.get("ff_compensation_range"), nonneg=True)
            or not (finite(fric.get("smoothing_rad_s")) and fric["smoothing_rad_s"] > 0.)
            or not (finite(fric.get("ff_limit_nm")) and fric["ff_limit_nm"] >= 0.)):
        raise ValueError("Invalid gimbal_scan.yaw_friction")
    for key in ("mode_weights_spin", "mode_weights_other"):
        weights = cfg.get(key)
        if (not isinstance(weights, dict) or set(weights) != set(_MODE_KEYS)
                or any(not finite(v) or v < 0. for v in weights.values())
                or abs(sum(weights.values()) - 1.) > 1e-6
                or weights["world_lock"] >= 1.):
            raise ValueError(f"Invalid gimbal_scan.{key}")


class GimbalScan:
    """Independent two-axis gimbal disturbance controller, no changes to the policy interface."""
    def __init__(self, robot, s):
        self.robot = robot
        self.ids = [robot.cad_joint_names.index(name) for name in ("M_joint1", "M_joint2")]
        c = s.spec["gimbal_scan"]
        self.cfg = c
        self.mode = c.get("mode", "chassis_sine")
        self.ramp = c["ramp"]
        self.s = s
        n = len(s.height)
        device, dtype = s.height.device, s.height.dtype
        self.error = torch.zeros(n, 2, device=device, dtype=dtype)
        self.last_torque = torch.zeros(n, 2, device=device, dtype=dtype)
        self.last_world_yaw_vel = torch.zeros(n, device=device, dtype=dtype)
        self.last_rel_yaw_vel = torch.zeros(n, device=device, dtype=dtype)
        self.last_mode = torch.zeros(n, device=device, dtype=torch.long)
        self.last_scale = 0.
        if self.mode == "chassis_sine":
            for key in ("amplitude_rad", "period_min_s", "period_max_s", "kp", "kd", "cap_nm"):
                setattr(self, key, s.height.new_tensor(c[key]))
            self.phase = torch.zeros(n, 2, device=device, dtype=dtype)
            self.rate = self.phase.clone()
            return
        self._env_idx = torch.arange(n, device=device, dtype=torch.long)
        self.hw_max_torque = s.height.new_tensor(c["hardware_max_torque_nm"])
        self.no_load_speed = s.height.new_tensor(c["no_load_speed_rad_s"])
        self.zero_torque_speed = s.height.new_tensor(c["zero_torque_speed_rad_s"])
        self.nominal_kp = s.height.new_tensor(c["nominal_kp"])
        self.nominal_kd = s.height.new_tensor(c["nominal_kd"])
        self.nominal_cap = s.height.new_tensor(c["nominal_cap_nm"])
        self.pitch_lo, self.pitch_hi = float(c["pitch_target_limits_rad"][0]), float(c["pitch_target_limits_rad"][1])
        self.kp_lo = s.height.new_tensor([ax[0] for ax in c["kp_range"]])
        self.kp_hi = s.height.new_tensor([ax[1] for ax in c["kp_range"]])
        self.kd_lo = s.height.new_tensor([ax[0] for ax in c["kd_range"]])
        self.kd_hi = s.height.new_tensor([ax[1] for ax in c["kd_range"]])
        self.cap_lo = s.height.new_tensor([ax[0] for ax in c["cap_nm_range"]])
        self.cap_hi = s.height.new_tensor([ax[1] for ax in c["cap_nm_range"]])
        self.slew_lo = s.height.new_tensor([ax[0] for ax in c["slew_rate_rad_s"]])
        self.slew_hi = s.height.new_tensor([ax[1] for ax in c["slew_rate_rad_s"]])
        self.scan_amp_lo = s.height.new_tensor([ax[0] for ax in c["scan_amplitude_rad"]])
        self.scan_amp_hi = s.height.new_tensor([ax[1] for ax in c["scan_amplitude_rad"]])
        self.scan_per_lo = s.height.new_tensor([ax[0] for ax in c["scan_period_s"]])
        self.scan_per_hi = s.height.new_tensor([ax[1] for ax in c["scan_period_s"]])
        self.burst_tau_lo = s.height.new_tensor([ax[0] for ax in c["burst_torque_nm"]])
        self.burst_tau_hi = s.height.new_tensor([ax[1] for ax in c["burst_torque_nm"]])
        fric = c["yaw_friction"]
        self.fric_coulomb_range = fric["coulomb_nm"]
        self.fric_viscous_range = fric["viscous_nm_s_per_rad"]
        self.fric_smooth = float(fric["smoothing_rad_s"])
        self.fric_ff_range = fric["ff_compensation_range"]
        self.fric_ff_limit = float(fric["ff_limit_nm"])
        self.non_lock_spin = 1. - float(c["mode_weights_spin"]["world_lock"])
        self.non_lock_other = 1. - float(c["mode_weights_other"]["world_lock"])
        self._cdf_spin = self._active_mode_cdf(c["mode_weights_spin"], device, dtype)
        self._cdf_other = self._active_mode_cdf(c["mode_weights_other"], device, dtype)
        k = _GIMBAL_SEGMENTS
        self.init_world_yaw = torch.zeros(n, device=device, dtype=dtype)
        self.init_pitch = torch.zeros(n, device=device, dtype=dtype)
        self.coulomb_nm = torch.zeros(n, device=device, dtype=dtype)
        self.viscous_nm_s = torch.zeros(n, device=device, dtype=dtype)
        self.ff_comp = torch.ones(n, device=device, dtype=dtype)
        self.seg_start_t = torch.zeros(n, k, device=device, dtype=dtype)
        self.seg_end_t = torch.ones(n, k, device=device, dtype=dtype)
        self.seg_mode_u = torch.ones(n, k, device=device, dtype=dtype)
        self.seg_mode_kind = torch.zeros(n, k, device=device, dtype=torch.long)
        self.seg_yaw_target = torch.zeros(n, k, device=device, dtype=dtype)
        self.seg_yaw_rel_target = torch.zeros(n, k, device=device, dtype=dtype)
        self.seg_pitch_target = torch.zeros(n, k, device=device, dtype=dtype)
        self.seg_kp = self.nominal_kp.expand(n, k, 2).clone()
        self.seg_kd = self.nominal_kd.expand(n, k, 2).clone()
        self.seg_cap = self.nominal_cap.expand(n, k, 2).clone()
        self.seg_slew_rate = torch.full((n, k, 2), 10., device=device, dtype=dtype)
        self.seg_scan_amp = torch.zeros(n, k, 2, device=device, dtype=dtype)
        self.seg_scan_freq = torch.ones(n, k, 2, device=device, dtype=dtype)
        self.seg_scan_phase = torch.zeros(n, k, 2, device=device, dtype=dtype)
        self.seg_scan_drift = torch.zeros(n, k, device=device, dtype=dtype)
        self.seg_burst_dur = torch.full((n, k), .15, device=device, dtype=dtype)
        self.seg_burst_tau = torch.zeros(n, k, 2, device=device, dtype=dtype)

    @staticmethod
    def _active_mode_cdf(weights, device, dtype):
        drag = float(weights["drag_or_coupled"])
        probs = torch.tensor([
            float(weights["world_slew"]),
            float(weights["world_scan"]),
            float(weights["torque_burst"]),
            0.5 * drag,
            0.5 * drag,
        ], device=device, dtype=dtype)
        total = probs.sum().clamp_min(1e-9)
        cdf = (probs / total).cumsum(0)
        cdf[-1] = 1.
        return cdf

    def _chassis_kinematics(self, env_ids=None):
        data = self.robot.data
        n = len(self.s.height) if env_ids is None else len(env_ids)
        device, dtype = self.s.height.device, self.s.height.dtype
        quat = getattr(data, "root_quat_w", None)
        if quat is None:
            chassis_yaw = torch.zeros(n, device=device, dtype=dtype)
        else:
            chassis_yaw = _quat_yaw(quat if env_ids is None else quat[env_ids])
        ang_vel_b = getattr(data, "root_ang_vel_b", None)
        if ang_vel_b is None:
            ang_vel_b = torch.zeros(n, 3, device=device, dtype=dtype)
        elif env_ids is not None:
            ang_vel_b = ang_vel_b[env_ids]
        grav_b = getattr(data, "projected_gravity_b", None)
        if grav_b is None:
            grav_b = torch.zeros(n, 3, device=device, dtype=dtype)
            grav_b[:, 2] = -1.
        elif env_ids is not None:
            grav_b = grav_b[env_ids]
        return chassis_yaw, ang_vel_b, grav_b

    def reset(self, ids):
        if not len(ids):
            return
        if self.mode == "chassis_sine":
            u = self.s.random(6*len(ids)).reshape(-1, 3, 2)
            self.phase[ids] = 2*math.pi*u[:, 0]
            period = torch.lerp(self.period_min_s, self.period_max_s, u[:, 1])
            self.rate[ids] = torch.where(u[:, 2] < .5, -2*math.pi, 2*math.pi)/period
            return
        m = len(ids)
        k = _GIMBAL_SEGMENTS
        c = self.cfg
        # Per-episode draws: initial yaw/pitch + yaw friction & FF compensation.
        ep = self.s.random(5 * m).reshape(m, 5)
        y_lo, y_hi = c["reset_yaw_range_rad"]
        p_lo, p_hi = c["reset_pitch_range_rad"]
        q0_yaw = y_lo + (y_hi - y_lo) * ep[:, 0]
        q0_pitch = p_lo + (p_hi - p_lo) * ep[:, 1]
        q0 = torch.stack((q0_yaw, q0_pitch), dim=1)
        if hasattr(self.robot, "write_joint_state_to_sim"):
            self.robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), self.ids, ids)
        else:
            self.robot.data.joint_pos[ids[:, None], self.ids] = q0
            self.robot.data.joint_vel[ids[:, None], self.ids] = 0.
        chassis_yaw, _, grav_b = self._chassis_kinematics(ids)
        init_world_yaw = _wrap_pi(chassis_yaw + q0_yaw)
        cy, sy = q0_yaw.cos(), q0_yaw.sin()
        base_pitch0 = (-(grav_b[:, 0] * cy + grav_b[:, 1] * sy)).clamp(-1., 1.).asin()
        init_pitch = (base_pitch0 + q0_pitch).clamp(self.pitch_lo, self.pitch_hi)
        self.init_world_yaw[ids] = init_world_yaw
        self.init_pitch[ids] = init_pitch
        c_lo, c_hi = self.fric_coulomb_range
        v_lo, v_hi = self.fric_viscous_range
        f_lo, f_hi = self.fric_ff_range
        self.coulomb_nm[ids] = c_lo + (c_hi - c_lo) * ep[:, 2]
        self.viscous_nm_s[ids] = v_lo + (v_hi - v_lo) * ep[:, 3]
        self.ff_comp[ids] = f_lo + (f_hi - f_lo) * ep[:, 4]

        # Pre-sample K segments per reset (zero CPU sync during 200 Hz physics).
        seg = self.s.random(m * k * 25).reshape(m, k, 25)
        h_lo, h_hi = c["initial_hold_s"]
        d_lo, d_hi = c["segment_duration_s"]
        dur = d_lo + (d_hi - d_lo) * seg[:, :, 0]
        dur[:, 0] = h_lo + (h_hi - h_lo) * seg[:, 0, 0]
        end_t = dur.cumsum(dim=1)
        start_t = end_t - dur
        self.seg_start_t[ids] = start_t
        self.seg_end_t[ids] = end_t
        self.seg_mode_u[ids] = seg[:, :, 1]

        spin_mask = self.s.mask("spin")[ids]
        cdf = torch.where(spin_mask[:, None], self._cdf_spin[None, :], self._cdf_other[None, :])
        kind_u = seg[:, :, 2]
        # Map uniform draw to active disturbance mode in {1..5}.
        kind = (kind_u[:, :, None] >= cdf[:, None, :4]).sum(dim=-1) + 1
        self.seg_mode_kind[ids] = kind

        dy_lo, dy_hi = c["slew_delta_yaw_rad"]
        delta_mag = dy_lo + (dy_hi - dy_lo) * seg[:, :, 3]
        delta_sign = torch.where(seg[:, :, 4] < .5, -1., 1.)
        delta_yaw = delta_sign * delta_mag
        delta_yaw[:, 0] = 0.
        self.seg_yaw_target[ids] = _wrap_pi(init_world_yaw[:, None] + delta_yaw.cumsum(dim=1))
        self.seg_yaw_rel_target[ids] = -math.pi + 2. * math.pi * seg[:, :, 5]
        pitch_t = self.pitch_lo + (self.pitch_hi - self.pitch_lo) * seg[:, :, 6]
        pitch_t[:, 0] = init_pitch
        self.seg_pitch_target[ids] = pitch_t

        self.seg_kp[ids] = torch.lerp(self.kp_lo, self.kp_hi, seg[:, :, 7:9])
        self.seg_kd[ids] = torch.lerp(self.kd_lo, self.kd_hi, seg[:, :, 9:11])
        self.seg_cap[ids] = torch.lerp(self.cap_lo, self.cap_hi, seg[:, :, 11:13])
        self.seg_slew_rate[ids] = torch.lerp(self.slew_lo, self.slew_hi, seg[:, :, 13:15])
        self.seg_scan_amp[ids] = torch.lerp(self.scan_amp_lo, self.scan_amp_hi, seg[:, :, 15:17])
        scan_period = torch.lerp(self.scan_per_lo, self.scan_per_hi, seg[:, :, 17:19])
        self.seg_scan_freq[ids] = (2. * math.pi) / scan_period
        self.seg_scan_phase[ids] = 2. * math.pi * seg[:, :, 19:21]
        dr_lo, dr_hi = c["scan_drift_rad_s"]
        self.seg_scan_drift[ids] = dr_lo + (dr_hi - dr_lo) * seg[:, :, 21]
        bd_lo, bd_hi = c["burst_duration_s"]
        self.seg_burst_dur[ids] = bd_lo + (bd_hi - bd_lo) * seg[:, :, 22]
        burst_mag = torch.lerp(self.burst_tau_lo, self.burst_tau_hi, seg[:, :, 23:25])
        burst_sign = torch.stack((
            torch.where(seg[:, :, 4] < .5, -1., 1.),
            torch.where(seg[:, :, 5] < .5, -1., 1.),
        ), dim=-1)
        self.seg_burst_tau[ids] = burst_sign * burst_mag

    def _speed_droop(self, torque, dq):
        motoring = (torque * dq) > 0.
        speed = dq.abs()
        span = (self.zero_torque_speed - self.no_load_speed).clamp_min(1e-3)
        factor = ((self.zero_torque_speed - speed) / span).clamp(0., 1.)
        return torch.where(motoring, torque * factor, torque)

    def apply(self, age, update):
        start, end = self.ramp
        scale = min(1., max(0., (update-start)/max(1, end-start)))
        self.last_scale = scale
        q = self.robot.data.joint_pos[:, self.ids]
        dq = self.robot.data.joint_vel[:, self.ids]
        if self.mode == "chassis_sine":
            t = age[:, None]
            arg = self.phase+self.rate*t
            u = t.clamp(0., 1.)
            gain = scale*self.amplitude_rad
            amp = gain*u.square()*(3.-2.*u)
            velocity = amp*self.rate*arg.cos()+gain*6.*u*(1.-u)*arg.sin()
            self.error = amp*arg.sin()-q
            torque = self.kp*self.error+self.kd*(velocity-dq)
            # M_link2 gravity moment in the nominal upright body frame.
            torque[:, 1] += 1.2475*9.81*(.066232*q[:, 1].cos()-.017753*q[:, 1].sin())
            applied = torque.clamp(-self.cap_nm, self.cap_nm)
            self.last_torque = applied
            self.robot.set_joint_effort_target(applied, joint_ids=self.ids)
            return

        chassis_yaw, ang_vel_b, grav_b = self._chassis_kinematics()
        world_yaw = _wrap_pi(chassis_yaw + q[:, 0])
        world_yaw_vel = ang_vel_b[:, 2] + dq[:, 0]
        cy, sy = q[:, 0].cos(), q[:, 0].sin()
        base_pitch = (-(grav_b[:, 0] * cy + grav_b[:, 1] * sy)).clamp(-1., 1.).asin()
        base_pitch_vel = ang_vel_b[:, 0] * sy - ang_vel_b[:, 1] * cy
        world_pitch = base_pitch + q[:, 1]
        world_pitch_vel = base_pitch_vel + dq[:, 1]

        idx = torch.searchsorted(self.seg_end_t, age[:, None]).squeeze(-1).clamp_max(_GIMBAL_SEGMENTS - 1)
        row = self._env_idx
        dt_seg = (age - self.seg_start_t[row, idx]).clamp_min(0.)
        mode_u = self.seg_mode_u[row, idx]
        non_lock_prob = torch.where(self.s.mask("spin"), self.non_lock_spin, self.non_lock_other)
        active_disturb = (idx > 0) & (mode_u < scale * non_lock_prob)
        mode = torch.where(active_disturb, self.seg_mode_kind[row, idx], 0)
        self.last_mode = mode

        kp = torch.lerp(self.nominal_kp[None, :], self.seg_kp[row, idx], scale)
        kd = torch.lerp(self.nominal_kd[None, :], self.seg_kd[row, idx], scale)
        cap = torch.lerp(self.nominal_cap[None, :], self.seg_cap[row, idx], scale).clamp_max(self.hw_max_torque)
        slew_rate = self.seg_slew_rate[row, idx]
        eff_scale = 0.25 + 0.75 * scale

        is_lock = mode == MODE_WORLD_LOCK
        is_scan = mode == MODE_WORLD_SCAN
        is_burst = mode == MODE_TORQUE_BURST
        is_drag = mode == MODE_PASSIVE_DRAG
        is_follow = mode == MODE_CHASSIS_FOLLOW

        # World-frame reference for lock / slew / scan.
        yaw_center = torch.where(is_lock, self.init_world_yaw, self.seg_yaw_target[row, idx])
        pitch_center = torch.where(is_lock, self.init_pitch, self.seg_pitch_target[row, idx])
        scan_arg = self.seg_scan_phase[row, idx] + self.seg_scan_freq[row, idx] * dt_seg[:, None]
        scan_in = (dt_seg / 0.15).clamp(0., 1.)
        scan_amp = self.seg_scan_amp[row, idx] * (eff_scale * scan_in[:, None])
        scan_drift = self.seg_scan_drift[row, idx] * (eff_scale * scan_in)
        scan_yaw_ref = _wrap_pi(yaw_center + scan_drift * dt_seg + scan_amp[:, 0] * scan_arg[:, 0].sin())
        scan_yaw_rate = scan_drift + scan_amp[:, 0] * self.seg_scan_freq[row, idx, 0] * scan_arg[:, 0].cos()
        scan_pitch_ref = (pitch_center + scan_amp[:, 1] * scan_arg[:, 1].sin()).clamp(self.pitch_lo, self.pitch_hi)
        scan_pitch_rate = scan_amp[:, 1] * self.seg_scan_freq[row, idx, 1] * scan_arg[:, 1].cos()

        yaw_ref = torch.where(is_scan, scan_yaw_ref, yaw_center)
        yaw_rate_ref = torch.where(is_scan, scan_yaw_rate, 0.)
        pitch_ref = torch.where(is_scan, scan_pitch_ref, pitch_center)
        pitch_rate_ref = torch.where(is_scan, scan_pitch_rate, 0.)

        # Physical yaw slip-ring / gearbox friction and RMCS-like feedforward with mismatch.
        tau_fric_yaw = -(self.coulomb_nm * torch.tanh(dq[:, 0] / self.fric_smooth) + self.viscous_nm_s * dq[:, 0])
        ff_comp_eff = 1. + scale * (self.ff_comp - 1.)
        tau_fric_ff = (-tau_fric_yaw * ff_comp_eff).clamp(-self.fric_ff_limit, self.fric_ff_limit)

        # World-frame yaw velocity-limited PD servo.
        err_yaw_world = _wrap_pi(yaw_ref - world_yaw)
        v_cmd_yaw = ((kp[:, 0] / kd[:, 0]) * err_yaw_world + yaw_rate_ref).clamp(-slew_rate[:, 0], slew_rate[:, 0])
        tau_yaw_world = kd[:, 0] * (v_cmd_yaw - world_yaw_vel) + tau_fric_ff

        # Chassis-relative follow mode.
        err_yaw_rel = _wrap_pi(self.seg_yaw_rel_target[row, idx] - q[:, 0])
        v_cmd_rel = ((kp[:, 0] / kd[:, 0]) * err_yaw_rel).clamp(-slew_rate[:, 0], slew_rate[:, 0])
        tau_yaw_follow = kd[:, 0] * (v_cmd_rel - dq[:, 0]) + tau_fric_ff

        # Direct random-magnitude torque burst followed by world-frame braking.
        in_burst = is_burst & (dt_seg < self.seg_burst_dur[row, idx])
        burst_tau = self.seg_burst_tau[row, idx] * eff_scale
        burst_yaw = torch.where((world_yaw_vel * burst_tau[:, 0] > 0.) & (world_yaw_vel.abs() > 18.), 0., burst_tau[:, 0])
        tau_yaw_brake = -kd[:, 0] * world_yaw_vel + tau_fric_ff
        tau_yaw_burst = torch.where(in_burst, burst_yaw, tau_yaw_brake)

        tau_motor_yaw = torch.where(is_follow, tau_yaw_follow, tau_yaw_world)
        tau_motor_yaw = torch.where(is_burst, tau_yaw_burst, tau_motor_yaw)
        tau_motor_yaw = torch.where(is_drag, 0., tau_motor_yaw)

        # World-frame pitch servo with tilted-chassis gravity compensation and safe joint-limit clamp.
        pitch_grav_ff = 1.2475 * 9.81 * (0.066232 * world_pitch.cos() - 0.017753 * world_pitch.sin())
        q_pitch_des_raw = pitch_ref - base_pitch
        q_pitch_des = q_pitch_des_raw.clamp(self.pitch_lo, self.pitch_hi)
        at_lim = (q_pitch_des_raw < self.pitch_lo) | (q_pitch_des_raw > self.pitch_hi)
        err_pitch = q_pitch_des - q[:, 1]
        v_cmd_pitch = ((kp[:, 1] / kd[:, 1]) * err_pitch + torch.where(at_lim, 0., pitch_rate_ref)).clamp(
            -slew_rate[:, 1], slew_rate[:, 1])
        vel_meas_pitch = torch.where(at_lim, dq[:, 1], world_pitch_vel)
        tau_pitch_world = kd[:, 1] * (v_cmd_pitch - vel_meas_pitch) + pitch_grav_ff

        pushing_out = ((q[:, 1] <= self.pitch_lo) & (burst_tau[:, 1] < 0.)) | ((q[:, 1] >= self.pitch_hi) & (burst_tau[:, 1] > 0.))
        tau_pitch_burst_pulse = torch.where(pushing_out, pitch_grav_ff - kd[:, 1] * dq[:, 1], pitch_grav_ff + burst_tau[:, 1])
        tau_pitch_drag = pitch_grav_ff - 0.35 * dq[:, 1]
        tau_motor_pitch = torch.where(in_burst, tau_pitch_burst_pulse, tau_pitch_world)
        tau_motor_pitch = torch.where(is_drag, tau_pitch_drag, tau_motor_pitch)

        # Apply MG4010E-i10 torque envelope (4.5 Nm max) and high-speed droop.
        eff_cap = torch.where(in_burst[:, None], self.hw_max_torque[None, :], cap)
        tau_motor = torch.stack((tau_motor_yaw, tau_motor_pitch), dim=1)
        tau_motor = tau_motor.clamp(-eff_cap, eff_cap)
        tau_motor = self._speed_droop(tau_motor, dq)

        tau_net = torch.stack((tau_motor[:, 0] + tau_fric_yaw, tau_motor[:, 1]), dim=1)
        tau_net = tau_net.clamp(-6.0, 6.0)
        self.error = torch.stack((torch.where(is_follow, err_yaw_rel, err_yaw_world), err_pitch), dim=1)
        self.last_torque = tau_net
        self.last_world_yaw_vel = world_yaw_vel
        self.last_rel_yaw_vel = dq[:, 0]
        self.robot.set_joint_effort_target(tau_net, joint_ids=self.ids)

    def log(self, logs):
        for i, axis in enumerate(("yaw", "pitch")):
            logs[f"Gimbal/{axis}_mae_rad"] = self.error[:, i].abs().mean()
            logs[f"Gimbal/{axis}_abs_rad"] = self.robot.data.joint_pos[:, self.ids[i]].abs().mean()
        if self.mode == "world_randomized":
            for i, axis in enumerate(("yaw", "pitch")):
                tau_abs = self.last_torque[:, i].abs()
                logs[f"Gimbal/{axis}_torque_abs_nm"] = tau_abs.mean()
                logs[f"Gimbal/{axis}_torque_peak_nm"] = tau_abs.max()
            spin = self.s.mask("spin")
            spin_count = spin.sum().clamp_min(1)
            logs["Gimbal/spin_world_yaw_vel_abs_rad_s"] = (
                torch.where(spin, self.last_world_yaw_vel.abs(), 0.).sum() / spin_count)
            logs["Gimbal/spin_rel_yaw_vel_abs_rad_s"] = (
                torch.where(spin, self.last_rel_yaw_vel.abs(), 0.).sum() / spin_count)
            logs["Gimbal/disturbance_scale"] = self.error.new_tensor(self.last_scale)
