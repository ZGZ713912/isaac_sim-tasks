"""V33 flat spin sampling, phase-specific shaping and diagnostics."""
import math

import torch


RPM = 30./math.pi


class SpinCourse:
    def __init__(self, schedule):
        self.s = schedule
        self.cfg = schedule.spec["spin_course"]
        for name in ("mode", "goal", "origin", "start", "duration", "stance", "last_radius", "last_error"):
            setattr(self, name, torch.zeros_like(schedule.height))

    def reset(self, ids):
        self.mode[ids] = self.s.random(len(ids))
        self.goal[ids] = 0.
        self.last_radius[ids] = 0.
        self.last_error[ids] = 0.

    def sample(self, ids, age, ceiling):
        s = self.s
        old, mode = self.goal[ids], self.mode[ids]
        new = s.commands[ids, 2]
        capped = s.random(len(ids)) < self.cfg["cap_probability"]
        mag = torch.where(capped, ceiling, new.abs())
        # 50% long holds, 20% same-direction changes, 20% ramp, 10% step.
        sign = torch.where(old == 0., new.sign(), torch.where(mode >= .7, -old.sign(), old.sign()))
        self.stance[ids] = torch.where(old == 0., s.height[ids], self.stance[ids])
        s.height[ids] = self.stance[ids]
        s.wave_active[ids] &= mode < .5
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
        flipped = self.spin & (self.origin*self.goal < 0.)
        self.steady = self.spin & (elapsed >= self.cfg["settle_s"])
        self.reverse = flipped & ~self.steady
        self.after = flipped & self.steady
        self.first = self.spin & (self.origin == 0.)
        self.changed = elapsed < 1e-5

    def shape(self, terms, cmd, omega, obj):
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
        terms["spin_capture"] = (self.spin & (cmd.abs()*RPM >= 100.))*stable*torch.exp(-(err/3.).square())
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
            (self.goal-omega).abs()*RPM), 1)
        labels = ("command_rpm", "along_rpm", "mae_rpm", "radius_m", "tilt_deg",
                  "over6_fraction", "paid", "terminated_fraction", "goal_mae_rpm")
        steady = self.steady & ~self.after
        masks = dict(steady=steady, at150=steady & (cmd.abs()*RPM >= 149.99),
                     ramp=self.reverse & (self.duration > 0.), step=self.reverse & (self.duration == 0.),
                     post_reverse=self.after, startup=self.first & ~self.steady,
                     same_direction=self.spin & ~self.first & ~self.steady & ~self.reverse)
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
