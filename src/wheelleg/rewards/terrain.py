"""Terrain objectives coordinator and public facade."""
from __future__ import annotations

import torch

from .bump_legacy import BumpObserver
from .step_down import StepDownObserver
from .terrain_geometry import (
    BallsObserver,
    LowCrouchStandupObserver,
    PositionHold,
    STEP_DOWN_SUPPORT_TERMS,
    deadband_square,
    level_costs,
    roll_pitch_deg,
    slope_geometry,
    slope_height,
    slope_leg_lengths,
)

__all__ = [
    "BumpObserver", "PositionHold", "STEP_DOWN_SUPPORT_TERMS", "TerrainObjectives",
    "deadband_square", "level_costs", "roll_pitch_deg", "slope_geometry", "slope_height", "slope_leg_lengths",
]


class TerrainObjectives:
    """Physical measurements, never passed back to the command scheduler."""
    def __init__(self, schedule, dt, mass, *, max_leg_reach=None):
        self.s, self.dt = schedule, dt
        self.hold = PositionHold(schedule)
        self.standup = LowCrouchStandupObserver(schedule) if schedule.standup_active is not None else None
        self.step_down = StepDownObserver(schedule, dt, mass, max_leg_reach=max_leg_reach)
        if "bump" in schedule.tasks and schedule.terrain.bump_course:
            from wheelleg.rewards.bump_observer import MasteryObserver
            self.bump = MasteryObserver(schedule, dt)
        else:
            self.bump = BumpObserver(schedule, dt) if "bump" in schedule.tasks else None
        self.balls = BallsObserver(schedule) if "balls" in schedule.tasks else None
        z = schedule.height
        for name in ("air_land_time", "slope_land_time", "jump_land_time", "slope_jump_tilt", "slope_jump_offset",
                     "slope_spin_radius", "slope_spin_tilt", "episode_max_tilt", "speed", "com_vz",
                     "roll", "pitch", "body_vz", "slope_event"):
            setattr(self,name,torch.zeros_like(z))
        self.spin_anchor = torch.zeros(len(z),2,device=z.device)
        for name in ("air_landed", "slope_landed", "jump_landed", "spin_started", "spin_finished", "spin_success",
                     "slope_jump_window", "slope_interval_window", "slope_requested", "flight_landing_window"):
            setattr(self,name,torch.zeros_like(z,dtype=torch.bool))
        outcomes = tuple(task for task in ("slope", "slope_jump", "step_down", "bump")
                         if ("slope" if task == "slope_jump" else task) in schedule.tasks)
        if self.balls is not None:
            outcomes += ("balls",)
        self.totals = {task: {key: torch.zeros((),device=z.device,dtype=torch.float64)
            for key in ("completed", "success", "terminated", "tilt_sum", "radius_sum")}
            for task in outcomes}

    def reset(self, ids):
        for observer in (self.hold,self.standup,self.step_down,self.bump):
            if observer is not None:
                observer.reset(ids)
        if self.balls is not None:
            self.balls.reset(ids)
        for value in vars(self).values():
            if isinstance(value,torch.Tensor):
                value[ids] = 0

    def begin_interval(self, age, xy, command, jump_observer, policy_dt):
        from wheelleg.curriculum.terrain import JUMP
        for observer in (self.step_down,self.bump):
            if observer is not None:
                observer.begin_interval()
        if self.balls is not None:
            self.balls.begin_interval()
        self.slope_event.zero_()
        self.slope_interval_window.zero_()
        slope_jump = self.s.mask("slope") & (self.s.terrain.mode == JUMP)
        request = slope_jump & (age >= self.s.delay)
        hold_s = self.s.spec.get("slope", {}).get("jump", {}).get("hold_after_landing_s", 0.)
        blocked = request & (~self.slope_landed | (age < self.slope_land_time+hold_s))
        jump_return = request & ~blocked & (self.s.terrain.speed.abs() < 1e-6)
        self.hold.update(xy,command,policy_dt,blocked=blocked,request=request,jump_return=jump_return,
                         immediate=self.s.standup_immediate)
        self.slope_requested = request

    def observe(self, age, root_xy, wheel_xy, bottom, support, force_z, height, velocity_z,
                gravity, speed, cmd, nonwheel, com_vz, slip, jump_observer, *, leg_reach=None, leg_power=None,
                wheel_body_x=None, pitch_rate=None, force_along=None):
        from wheelleg.curriculum.terrain import SPIN,JUMP
        s,t = self.s,self.s.terrain
        self.roll,self.pitch = roll_pitch_deg(gravity)
        self.speed,self.com_vz,self.body_vz = speed,com_vz,velocity_z.clone()
        tilt = torch.maximum(self.roll.abs(),self.pitch.abs())
        self.episode_max_tilt = torch.maximum(self.episode_max_tilt,tilt)
        contact = ((force_z > s.spec["jump"]["force_threshold_n"]) & ((bottom-support) < s.spec["jump"]["landing_clearance_m"])).all(-1)
        first_jump_land = jump_observer.flown & ~self.jump_landed & contact
        self.jump_land_time = torch.where(first_jump_land,age,self.jump_land_time)
        self.jump_landed |= first_jump_land
        self.flight_landing_window = jump_observer.flown & (~self.jump_landed | (age <= self.jump_land_time+.5))
        first_air_land = s.mask("airborne") & ~self.air_landed & contact
        self.air_land_time = torch.where(first_air_land,age,self.air_land_time)
        self.air_landed |= first_air_land
        if self.standup is not None:
            self.standup.observe(age, root_xy, height - s.height, self.pitch)
        if "slope" not in s.tasks:
            if self.bump is not None:
                self.bump.observe(age, wheel_xy, self.roll, self.pitch, speed, cmd, height-s.height,
                                  nonwheel, leg_reach=leg_reach, force_z=force_z, leg_power=leg_power,
                                  wheel_bottom=bottom, wheel_body_x=wheel_body_x, pitch_rate=pitch_rate,
                                  force_along=force_along)
            self.step_down.observe(age,wheel_xy,bottom,support,force_z,height,velocity_z,
                self.roll,self.pitch,speed,cmd,nonwheel,leg_reach=leg_reach)
            return
        jump_lane = s.mask("slope") & (t.mode == JUMP)
        first_land = jump_lane & jump_observer.flown & ~self.slope_landed & contact
        self.slope_land_time = torch.where(first_land,age,self.slope_land_time)
        self.slope_landed |= first_land
        self.slope_jump_offset = torch.where(first_land,(root_xy-self.hold.jump_anchor).norm(dim=-1),self.slope_jump_offset)
        ref = s.reference(age)
        window = jump_lane & (ref["push"] | ref["after_push"]) & (age >= s.delay) & (~self.slope_landed
            | (age < self.slope_land_time+s.spec["slope"]["jump"]["level_window_after_landing_s"]))
        self.slope_jump_window = window
        self.slope_interval_window |= window
        self.slope_jump_tilt = torch.maximum(self.slope_jump_tilt,tilt*window)
        spin_cfg = s.spec["slope"]["spin"]
        spin = s.mask("slope") & t.active & (t.mode == SPIN)
        in_segment = spin & (age >= spin_cfg["pre_hold_s"]) & (age < spin_cfg["pre_hold_s"]+spin_cfg["spin_s"])
        start = in_segment & ~self.spin_started
        self.spin_anchor.copy_(torch.where(start[:, None], root_xy, self.spin_anchor))
        self.spin_started |= in_segment
        radius = (root_xy-self.spin_anchor).norm(dim=-1)
        self.slope_spin_radius = torch.maximum(self.slope_spin_radius,radius*in_segment)
        self.slope_spin_tilt = torch.maximum(self.slope_spin_tilt,tilt*in_segment)
        end = spin & self.spin_started & ~self.spin_finished & (age >= spin_cfg["pre_hold_s"]+spin_cfg["spin_s"])
        c = s.spec["slope"]["spin_success"]
        passed = end & (self.slope_spin_radius <= c["max_radius_m"]) & (self.slope_spin_tilt <= c["max_tilt_deg"])
        self.slope_event += passed*c["bonus"]
        self.spin_success |= passed
        self.spin_finished |= end
        self.step_down.observe(age,wheel_xy,bottom,support,force_z,height,velocity_z,self.roll,self.pitch,speed,cmd,nonwheel,
                               leg_reach=leg_reach)
        if self.bump is not None:
            self.bump.observe(age,wheel_xy,self.roll,self.pitch,speed,cmd,
                              height-s.height,nonwheel)
        if self.balls is not None:
            hold_radius = torch.where(self.hold.valid,(root_xy-self.hold.anchor).norm(dim=-1),0.)
            self.balls.observe(root_xy,self.roll,self.pitch,slip,hold_radius=hold_radius)

    def finish(self, timeout, terminated, jump_observer):
        from wheelleg.curriculum.terrain import JUMP
        if self.standup is not None:
            self.standup.finish(timeout, terminated)
        if self.balls is not None:
            self.balls.finish(timeout,terminated)
        self.step_down.success_event &= ~terminated
        self.step_down.success &= ~terminated
        self.spin_success &= ~terminated
        self.slope_event *= ~terminated
        done = timeout | terminated
        slope_jump = self.s.mask("slope") & (self.s.terrain.mode == JUMP)
        jump_observer.succeeded[slope_jump & terminated] = False
        jump_observer.success_event[slope_jump & terminated] = False
        for task,row in self.totals.items():
            if task == "slope_jump":
                mask,passed,tilt,radius = slope_jump,jump_observer.succeeded,self.slope_jump_tilt,self.slope_jump_offset
            elif task == "slope":
                mask = self.s.mask(task) & self.s.terrain.active & ~slope_jump
                passed,tilt,radius = self.spin_success,self.episode_max_tilt,self.slope_spin_radius
            elif task == "step_down":
                mask,passed,tilt,radius = self.s.mask(task) & self.s.terrain.active,self.step_down.success,self.step_down.max_tilt_w,self.hold.radius_max
            elif task == "balls":
                mask,passed,tilt,radius = self.s.mask(task) & self.s.terrain.active,self.balls.success_event,self.balls.max_tilt,self.balls.max_radius
            else:
                mask = self.s.mask(task) & self.s.terrain.active
                passed = self.bump.strip_succeeded.any(-1) & (~self.bump.settled | self.bump.strip_succeeded).all(-1)
                if self.bump.unilateral:
                    course = self.s.terrain.bump_course
                    if course:
                        course.finish(self.bump, done, terminated)
                        passed = (self.bump.strip_succeeded | ~course.required).all(-1)
                    else:
                        passed = self.bump.strip_succeeded.all(-1)
                tilt,radius = self.bump.max_tilt.amax(-1),self.hold.radius_max
            selected = mask & done
            row["completed"] += selected.sum()
            row["success"] += (selected & passed & ~terminated).sum()
            row["terminated"] += (selected & terminated).sum()
            row["tilt_sum"] += (tilt*selected).sum()
            row["radius_sum"] += (radius*selected).sum()

    def reward_terms(self, age, policy_dt):
        c,s,t = self.s.spec["level"],self.s,self.s.terrain
        valid = (age >= c["reset_grace_s"]) & ~(s.mask("airborne") & self.air_landed
            & (age < self.air_land_time+c["airborne_grace_after_landing_s"]))
        r,p = self.roll,self.pitch
        slope = s.mask("slope") & t.active & ~self.slope_interval_window
        terms = level_costs(r, p, c, valid)
        terms.update(slope_level=slope*(deadband_square(r,1.5,2.,25.)+.5*deadband_square(p,1.5,2.,25.)),
            slope_jump_level=self.slope_interval_window*(deadband_square(r,3.,3.,25.)+deadband_square(p,3.,3.,25.)),
            slope_events=self.slope_event/policy_dt)
        terms.update(self.hold.reward_terms())
        terms.update(self.step_down.reward_terms(r,p,self.speed,s.commands[:,0],self.com_vz,policy_dt))
        if self.bump is not None:
            terms.update(self.bump.reward_terms(r,p,self.speed,s.commands[:,0],self.body_vz,policy_dt))
        if self.balls is not None:
            terms.update(self.balls.reward_terms(r,p,policy_dt))
        return terms

    def metrics(self):
        result = {}
        if self.bump is not None and self.s.terrain.bump_course:
            self.s.terrain.bump_course.logs(result)
        if self.standup is not None:
            result.update(self.standup.metrics())
        for task,row in self.totals.items():
            prefix = "Mixed/"+task+"/"
            result[prefix+"completed_episodes_total"] = row["completed"]
            result[prefix+"success_fraction"] = row["success"]/row["completed"].clamp_min(1.)
            result[prefix+"terminated_episodes_total"] = row["terminated"]
            if task == "slope_jump":
                result[prefix+"landing_tilt_max_deg_mean"] = row["tilt_sum"]/row["completed"].clamp_min(1.)
                result[prefix+"landing_offset_m_mean"] = row["radius_sum"]/row["completed"].clamp_min(1.)
        return result
