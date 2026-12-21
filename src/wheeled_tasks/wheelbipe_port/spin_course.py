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


class GimbalScan:
    """Independent position servos, no changes to the policy interface."""
    def __init__(self, robot, s):
        self.robot = robot
        self.ids = [robot.cad_joint_names.index(name) for name in ("M_joint1", "M_joint2")]
        c = s.spec["gimbal_scan"]
        self.ramp = c["ramp"]
        for key in ("amplitude_rad", "period_min_s", "period_max_s", "kp", "kd", "cap_nm"):
            setattr(self, key, s.height.new_tensor(c[key]))
        self.phase = s.height.new_zeros(len(s.height), 2)
        self.rate = self.phase.clone()
        self.error = self.phase.clone()
        self.s = s

    def reset(self, ids):
        u = self.s.random(6*len(ids)).reshape(-1, 3, 2)
        self.phase[ids] = 2*math.pi*u[:, 0]
        period = torch.lerp(self.period_min_s, self.period_max_s, u[:, 1])
        self.rate[ids] = torch.where(u[:, 2] < .5, -2*math.pi, 2*math.pi)/period

    def apply(self, age, update):
        start, end = self.ramp
        scale = min(1., max(0., (update-start)/max(1, end-start)))
        t = age[:, None]
        arg = self.phase+self.rate*t
        u = t.clamp(0., 1.)
        gain = scale*self.amplitude_rad
        amp = gain*u.square()*(3.-2.*u)
        velocity = amp*self.rate*arg.cos()+gain*6.*u*(1.-u)*arg.sin()
        q = self.robot.data.joint_pos[:, self.ids]
        dq = self.robot.data.joint_vel[:, self.ids]
        self.error = amp*arg.sin()-q
        torque = self.kp*self.error+self.kd*(velocity-dq)
        # M_link2 gravity moment in the nominal upright body frame.
        torque[:, 1] += 1.2475*9.81*(.066232*q[:, 1].cos()-.017753*q[:, 1].sin())
        self.robot.set_joint_effort_target(torque.clamp(-self.cap_nm, self.cap_nm), joint_ids=self.ids)
