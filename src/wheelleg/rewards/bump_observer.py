"""Reward-only V37 curb observer. Never feeds contacts into policy inputs."""
import torch

from wheelleg.rewards.terrain import BumpObserver


def relax_wheel_costs(terms, bump, rapid):
    gate = torch.where(rapid, 1., bump.relief)
    scale = 1. - (1. - bump.course.cfg["maneuver_scale"])*gate
    for name in ("action_smoothness_wheel", "wheel_command_oscillation", "wheel_common_ringing",
                 "still_wheel_action_rate", "still_wheel_torque_smoothness"):
        if name in terms:
            terms[name] = terms[name]*scale


def command_relief(oscillation, command, remaining, dt):
    """Brief response to external acceleration, braking or yaw steps only."""
    delta = (command-oscillation.previous_command[:, :3]).abs()
    step = (delta[:, 0] >= .4) | (delta[:, 2] >= 1.)
    fresh = oscillation.command_ticks < 0
    # Reset lanes have no valid command history.
    previous = torch.where(fresh, 0., (remaining-dt).clamp_min(0.))
    return torch.where(oscillation.flat_lanes & step & ~fresh, .16, previous)


class MasteryObserver(BumpObserver):
    def __init__(self, schedule, dt):
        super().__init__(schedule, dt)
        self.course = schedule.terrain.bump_course
        self.entry_other = torch.zeros_like(self.entry_reach)
        self.best_recovery = torch.zeros_like(self.max_tilt)
        self.physical = torch.zeros_like(self.settled)
        self.recovery = torch.zeros_like(self.max_tilt)
        self.relief = torch.zeros_like(schedule.height)
        self.refusal = torch.zeros_like(schedule.height)

    def begin_interval(self):
        super().begin_interval()
        self.relief.zero_()
        self.refusal.zero_()

    def observe(self, age, xy, roll, pitch, speed, cmd, height_error, nonwheel,
                *, leg_reach, force_z, leg_power, wheel_bottom, wheel_body_x, pitch_rate, force_along):
        c, rc, t = self.cfg, self.reflex, self.s.terrain
        course = self.course
        q = course.quality_tensor
        dual = course.dual[:, None]
        lane = self.s.mask("bump") & t.active
        h = t.terrain_height[:, None].clamp_min(.01)
        start = t.strip_starts
        end = start+t.strip_widths
        margin = c["window_margin_m"]
        side = (t.strip_offsets < 0).long()

        # For a full-width obstacle, the trailing/lower/less retracted wheel limits credit.
        def target(pair):
            return torch.where(dual, pair.amin(1, keepdim=True), pair.gather(1, side))

        x = xy[..., 0]
        front = x.amax(1, keepdim=True)
        rear = x.amin(1, keepdim=True)
        tilt = torch.maximum(roll.abs(), pitch.abs())[:, None]
        ratio = (speed/cmd.clamp_min(.1))[:, None]
        support = (force_z > 5.).all(1, keepdim=True)
        entry = (lane[:, None] & course.required & ~self.settled & ~self.in_window
                 & (front >= start-margin) & (front <= start))
        self.in_window |= entry
        self.entered_at = torch.where(entry, age[:, None], self.entered_at)
        self.ever_entered |= entry.any(1)
        active = self.in_window
        self.interval_window |= active.any(1)
        elapsed = age[:, None]-self.entered_at
        self.max_tilt = torch.where(active, torch.maximum(self.max_tilt, tilt), self.max_tilt)
        self.min_ratio = torch.where(active, torch.minimum(self.min_ratio, ratio), self.min_ratio)
        # A dual-wheel platform raises the reference surface by its full height.
        over = t.bump_windows(xy)
        on_strip = torch.where(dual, over.all(1), over.gather(1, side[:, None]).squeeze(1))
        deviation = (height_error[:, None]-h*(dual & on_strip)).abs()
        self.max_hdev = torch.where(active, torch.maximum(self.max_hdev, deviation), self.max_hdev)
        self.nonwheel_seen |= active & (nonwheel[:, None] > 2.)
        lip = active & (target(x) >= start-.085) & (target(x) <= start+.12)
        hit = lip & (target(force_along) < -rc["impact_force_n"])
        self.impacted_now |= hit & ~self.impacted
        self.impacted |= hit
        begin = lip & (hit | (target(x) >= start-.065)) & ~self.climb_started
        self.climb_start_at = torch.where(begin, age[:, None], self.climb_start_at)
        self.climb_started |= begin
        dt = (age[:, None]-self.climb_start_at).clamp_min(0.)
        # Restore damping after the impact even if the policy remains stuck.
        fade = (1.-(dt-.12)/.18).clamp(0., 1.)
        self.relief = torch.maximum(self.relief, (fade*active*self.impacted).amax(1))

        # Each wheel has its own neutral reach. The less retracted leg limits dual credit.
        reach = leg_reach.gather(1, side)
        other = leg_reach.gather(1, 1-side)
        self.entry_reach = torch.where(entry, reach, self.entry_reach)
        self.entry_other = torch.where(entry, other, self.entry_other)
        tuck = self.entry_reach-reach
        tuck = torch.where(dual, torch.minimum(tuck, self.entry_other-other), tuck).clamp_min(0.)
        self.peak_tuck = torch.maximum(self.peak_tuck, tuck*active)
        fork = (wheel_body_x[:, 0]-wheel_body_x[:, 1]).abs()[:, None]
        self.peak_fork_x = torch.maximum(self.peak_fork_x, fork*active)
        self.work += self.dt*lip*~entry*(reach < self.prev_reach)*target(leg_power).clamp_min(0.)
        self.prev_reach.copy_(reach)
        clear = (target(wheel_bottom)/h).clamp(0., 1.)
        lifted = lip & (clear >= .85) & ~self.lift_done
        self.lift_time = torch.where(lifted, dt, self.lift_time)
        self.lift_done |= lifted
        upright = torch.exp(-(tilt/(15.+q*(rc["upright_sigma_deg"]-15.))).square())
        fast = .55+.45*torch.exp(-((dt-rc["response_window_s"]).clamp_min(0.)/rc["response_decay_s"]).square())
        lift = (lip*self.climb_started*upright*fast*(.55*(tuck/h).clamp_max(1.)+.45*clear)
                *(.4+.6*(self.work/rc["work_norm_j"]).clamp_max(1.)))
        mount = lip*on_strip*clear*upright*(.5+.5*torch.exp(-(fork/rc["neutral_x_sigma_m"]).square()))
        top = active & on_strip & support & (clear >= .65)
        self.contacted |= top
        calm = torch.exp(-(tilt/(12.+q*(rc["top_tilt_sigma_deg"]-12.))).square()
                         -(pitch_rate[:, None]/(2.+q*(rc["top_wy_sigma_rad_s"]-2.))).square())
        top_score = top*calm*(.4+.6*ratio.clamp(0., 1.))
        for key, score in (("lift", lift), ("mount", mount), ("top", top_score)):
            best = getattr(self, "best_"+key)
            self.tuck_credit += rc[key+"_bonus"]*(score-best).clamp_min(0.).sum(1)
            setattr(self, "best_"+key, torch.maximum(best, score))

        # Require two grounded wheels past the far edge, sustained recovery and forward speed.
        crossed = active & self.contacted & (rear > end+margin) & ~self.nonwheel_seen
        recovered = (crossed & support & (tilt <= 8.-5.*q) & (ratio >= .50+.35*q)
                     & (height_error.abs()[:, None] <= .08-.04*q))
        # Partial credit for correcting pitch and speed, capped once per obstacle.
        recovery_score = crossed*support*calm*torch.exp(-((ratio-1.)/.45).square())
        self.tuck_credit += .5*rc["cross_bonus"]*(recovery_score-self.best_recovery).clamp_min(0.).sum(1)
        self.best_recovery = torch.maximum(self.best_recovery, recovery_score)
        self.recovery = torch.where(recovered, self.recovery+self.dt, 0.)
        deadline = (t.strip_widths+2*margin)/cmd[:, None].clamp_min(.1)+c["stall_extra_s"]
        stalled = elapsed > deadline
        physical = recovered & (self.recovery >= course.cfg["recovery_s"]-1e-6) & ~stalled
        strict = c["success"]
        passed = (physical & (self.max_tilt <= strict["max_tilt_deg"])
                  & (self.max_hdev <= strict["max_height_dev_m"])
                  & (self.min_ratio >= strict["min_speed_ratio"])
                  & ((leg_reach[:, 0]-leg_reach[:, 1]).abs()[:, None] < .025))
        settle = active & (physical | stalled | (front < start-margin-.05))
        self.physical |= physical
        self.strip_succeeded |= passed
        self.passed_now |= passed
        self.done_now |= settle
        self.success_count += passed.sum(1)
        self.failure_count += (settle & ~physical).sum(1)
        self.settled |= settle
        self.in_window = active & ~settle
        self.tuck_credit += (physical*(c["event_bonuses"]["physical"]+.5*rc["cross_bonus"]*calm)).sum(1)

        finish = torch.where(course.series, end[:, -1], end[:, 0])+margin
        pos = torch.minimum(rear[:, 0], finish)
        moving = lane & (tilt[:, 0] < 20.) & (nonwheel <= 2.)
        self.progress_credit += (pos-self.best_x).clamp_min(0.)*moving
        self.best_x = torch.where(moving, torch.maximum(self.best_x, pos), self.best_x)
        late = age > (start[:, 0]-margin-t.start_x)/cmd.clamp_min(.2)+rc["pre_stall_extra_s"]
        refused = lane & late & ~self.ever_entered
        self.pre_stall_count += (refused & ~self.pre_stalled).float()
        self.pre_stalled |= refused
        self.refusal += self.dt*refused

    def reward_terms(self, roll, pitch, speed, cmd, vz, policy_dt):
        terms = super().reward_terms(roll, pitch, speed, cmd, vz, policy_dt)
        terms["bump_events"] -= self.refusal/policy_dt
        terms["bump_level"] *= .25+.75*self.course.quality
        terms["bump_body_vz"] *= (1.+5.*self.course.quality)/6.
        return terms
