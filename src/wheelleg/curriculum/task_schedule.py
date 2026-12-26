"""Per-environment disjoint task schedule, command sampling, and curriculum progression."""
from __future__ import annotations

import math
import torch

from .jump_mastery import JumpMasteryState
from .validation import DRIVE_OFF, FLAT, OVER, jump_timing, quota_counts, step_profile, tasks_for, validate

class TaskSchedule:
    """One fixed task per lane; resets cannot overwrite another task's quota."""
    def __init__(self, count, device, seed, spec):
        self.spec, self.device = validate(spec), device
        self.tasks = tasks_for(spec)
        self.generator = torch.Generator(device=device).manual_seed(int(seed)+54173)
        counts = quota_counts(count, spec)
        roles = torch.cat([torch.full((counts[n],), i, device=device, dtype=torch.long)
                           for i, n in enumerate(self.tasks)])
        self.role = roles[torch.randperm(count, device=device, generator=self.generator)]
        # V9 lanes are immutable. Reuse read-only masks instead of launching
        # repeated GPU comparisons in every physics observer. Legacy profiles
        # retain their original allocation/query behavior and command streams.
        self._task_masks = ({name:self.role == i for i,name in enumerate(self.tasks)}
                            if "step_down" in self.tasks else None)
        self.task_counts = (torch.tensor(list(counts.values()),device=device,dtype=torch.float32)
                            if self._task_masks is not None else None)
        self.commands = torch.zeros(count, 3, device=device)
        self.height = torch.full((count,), spec["jump"]["standing_height_m"], device=device)
        self.pre_jump_height = torch.full((count,), spec["jump"]["standing_height_m"], device=device)
        self.next_sample = torch.zeros(count, device=device)
        if "correction_fraction" in spec.get("arc_commands", {}):
            self.arc_yaw = torch.zeros_like(self.height)
            self.arc_entry = torch.zeros_like(self.height)
            self.arc_exit = torch.zeros_like(self.height)
        self.spin_course = None
        if "spin_course" in spec:
            from wheelleg.curriculum.spin_course import SpinCourse
            self.spin_course = SpinCourse(self)
        self.delay = torch.zeros_like(self.height)
        self.apex = torch.zeros_like(self.height)
        if "fast_forward_jump" in spec:
            self.fast_jump_vx = torch.zeros_like(self.height)
        if "high_jump" in spec:
            self.high_jump = torch.zeros_like(self.apex, dtype=torch.bool)
            self.high_progress = torch.zeros_like(self.apex)
        self.drop = torch.zeros_like(self.height)
        self.wave_phase = torch.zeros_like(self.height)
        self.wave_active = torch.zeros(count, device=device, dtype=torch.bool)
        self.wave_freq_hz = torch.full((count,), float(spec["sampling"]["height_wave_hz"]), device=device)
        self.handover_active = torch.zeros(count, device=device, dtype=torch.bool)
        self.handover_duration = torch.full((count,), float(spec["jump"]["outcome_seconds"]), device=device)
        self.post_jump_commands = torch.zeros(count, 3, device=device)
        self.post_jump_height = torch.full((count,), spec["jump"]["standing_height_m"], device=device)
        self.standup_active = None
        self.standup_leg_length = None
        self.standup_leg_angle = None
        self.standup_pitch_rad = None
        self.standup_immediate = None
        if "low_crouch_standup_reset" in spec:
            self.standup_active = torch.zeros(count, device=device, dtype=torch.bool)
            self.standup_leg_length = torch.zeros(count, device=device)
            self.standup_leg_angle = torch.zeros(count, device=device)
            self.standup_pitch_rad = torch.zeros(count, device=device)
            self.standup_immediate = torch.zeros(count, device=device, dtype=torch.bool)
        self.update = 0
        self.mastery = (
            JumpMasteryState(spec["jump"]["mastery_curriculum"], evaluation=bool(spec.get("evaluation")))
            if "mastery_curriculum" in spec["jump"] else None
        )
        self.has_platform = "platform" in self.tasks
        self.step_up = "step_up" in spec.get("platform", {})
        if self.has_platform:
            # Lane geometry is fixed at scene construction: one static box per
            # platform lane, its height cycled from the contract list by rank.
            p = spec["platform"]
            lane = self.mask("platform")
            self.platform_rank = torch.where(lane, lane.long().cumsum(0)-1, -1)
            heights = torch.tensor(p["lane_heights_m"], device=device)
            self.rise = torch.where(lane, heights[self.platform_rank.clamp_min(0) % len(heights)], 0.)
            self.mode = torch.full((count,), FLAT, device=device, dtype=torch.long)
            self.platform_speed = torch.zeros_like(self.height)
            self.trigger_distance = torch.full_like(self.height, 1e9)
            self.odometry = torch.zeros_like(self.height)
            self.start_x = torch.zeros_like(self.height)
            if self.step_up:
                self.step_up_practice = torch.zeros_like(self.mode)
                self.practice_leg_reach = torch.zeros_like(self.height)
                self.practice_wheel_gap = torch.zeros_like(self.height)
            self.height_limit = 0.
            # Per-lane time-only reference; flat-jump constants except on
            # step-up episodes (see step_profile).
            j = spec["jump"]
            self.ref_stance = torch.full_like(self.height, j["standing_height_m"])
            self.ref_crouch = torch.full_like(self.height, j["crouch_height_m"])
            self.ref_release = torch.full_like(self.height, j["release_height_m"])
            self.ref_raise_s = torch.zeros_like(self.height)
            self.ref_hold_s = torch.zeros_like(self.height)
            self.ref_crouch_s = torch.full_like(self.height, j["crouch_seconds"])
        self.terrain = None
        if "step_down" in self.tasks:
            from wheelleg.curriculum.terrain import TerrainSchedule
            self.terrain = TerrainSchedule(self)
        self.reset(torch.arange(count, device=device), 0)

    def mask(self, name):
        if name not in self.tasks:
            return torch.zeros_like(self.role, dtype=torch.bool)
        if self._task_masks is not None:
            return self._task_masks[name]
        return self.role == self.tasks.index(name)

    def requesters(self):
        """Select the jump requests while preserving cached task memberships."""
        selected = self.mask("jump")
        if self.has_platform and not self.step_up:
            selected = selected | self.mask("platform")
        if self.terrain is not None:
            from wheelleg.curriculum.terrain import JUMP
            selected = selected | (self.mask("slope") & (self.terrain.mode == JUMP))
        return selected

    def random(self, count):
        return torch.rand(count, device=self.device, generator=self.generator)

    def moving_ramp(self):
        moving = self.spec["jump"].get("moving_jump")
        if not moving:
            return 1.
        if self.mastery is not None:
            return self.mastery.stage2_progress
        return min(max((self.update-moving["start_update"])/
            (moving["full_update"]-moving["start_update"]), 0.), 1.)

    def platform_height_limit(self, update):
        u = self.spec["platform"]["unlock"]
        if update < u["start_update"]:
            return 0.
        progress = min(max((update-u["start_update"])/max(u["full_update"]-u["start_update"], 1), 0.), 1.)
        return u["start_height_m"]+progress*(u["final_height_m"]-u["start_height_m"])

    def crouch_timing(self):
        """External-command-only crouch target height and duration per lane."""
        j = self.spec["jump"]
        profile = j.get("crouch_profile")
        if profile is None:
            return j["crouch_height_m"], j["crouch_seconds"]
        start_h = self.pre_jump_height
        crouch_h = torch.full_like(start_h, j["crouch_height_m"])
        if profile.get("hold_below_crouch", True):
            crouch_h = torch.minimum(start_h, crouch_h)
        extra = (start_h - j["standing_height_m"]).clamp_min(0.) * float(profile["extra_seconds_per_m"])
        crouch_s = torch.full_like(start_h, j["crouch_seconds"]) + extra
        return crouch_h, crouch_s

    def reset(self, ids, update):
        j = self.spec["jump"]
        self.update = update
        progress = (self.mastery.stage1_progress if self.mastery is not None
                    else min(max(update/j["difficulty_full_update"], 0.), 1.))
        def sample(key):
            low, high = [a+(b-a)*progress for a, b in zip(j[key+"_start_m"], j[key+"_final_m"])]
            return low+(high-low)*self.random(len(ids))
        self.apex[ids] = sample("apex")
        if high := self.spec.get("high_jump"):
            start, end = high["ramp"]
            low, top = high["apex_m"]
            if self.spec.get("evaluation"):
                chosen = self.apex[ids] >= top-1.e-6
                fraction = 1.
            elif self.mastery is not None:
                active_high = self.mastery.stage >= 2 and self.mastery.stage2_progress >= 0.35
                fraction = self.mastery.high_jump_progress()
                chosen = (self.random(len(ids)) < high["fraction"]) & active_high
            else:
                fraction = min(1., max(0., (update-start)/(end-start)))
                chosen = (self.random(len(ids)) < high["fraction"]) & (update >= start)
            selected = chosen & self.mask("jump")[ids]
            self.high_jump[ids] = selected
            self.high_progress[ids] = fraction
            self.apex[ids] = torch.where(selected, low+(top-low)*fraction, self.apex[ids])
        self.drop[ids] = sample("air_clearance")
        low, high = j["request_delay_s"]
        self.delay[ids] = low+(high-low)*self.random(len(ids))
        self.wave_phase[ids] = 2*math.pi*self.random(len(ids))
        self.next_sample[ids] = 0.
        if self.spin_course is not None:
            self.spin_course.reset(ids)
        self.pre_jump_height[ids] = j["standing_height_m"]
        if (pre_range := j.get("pre_jump_height_range_m")) is not None:
            if self.mastery is not None:
                pre_enabled = self.mastery.stage >= 1
                frac = self.mastery.stage1_progress
            else:
                start_u = j.get("pre_jump_height_start_update", 0)
                pre_enabled = update >= start_u
                if (full_u := j.get("pre_jump_height_full_update")) is not None and full_u > start_u:
                    frac = min(max((update - start_u) / (full_u - start_u), 0.), 1.)
                else:
                    frac = 1.
            if pre_enabled:
                jump_ids = ids[self.mask("jump")[ids]]
                if len(jump_ids):
                    p_lo, p_hi = pre_range
                    stand = j["standing_height_m"]
                    p_lo = stand + (p_lo - stand) * frac
                    p_hi = stand + (p_hi - stand) * frac
                    sampled = p_lo + (p_hi - p_lo) * self.random(len(jump_ids))
                    if (hs := j.get("pre_jump_height_sampling")) is not None and not self.spec.get("evaluation"):
                        draw = self.random(len(jump_ids))
                        hb_lo, hb_hi = hs["high_band_m"]
                        eff_lo, eff_hi = max(p_lo, hb_lo), min(p_hi, hb_hi)
                        if eff_hi > eff_lo:
                            high_sample = eff_lo + (eff_hi - eff_lo) * self.random(len(jump_ids))
                            sampled = torch.where(draw < float(hs["high_band_fraction"]), high_sample, sampled)
                        presets = torch.tensor(
                            [min(max(float(v), p_lo), p_hi) for v in hs["presets_m"]],
                            device=self.device, dtype=sampled.dtype)
                        pick_idx = (self.random(len(jump_ids)) * len(presets)).long().clamp_max(len(presets) - 1)
                        sampled = torch.where(draw >= 1. - float(hs["preset_fraction"]), presets[pick_idx], sampled)
                    self.pre_jump_height[jump_ids] = sampled
        self.wave_active[ids] = False
        self.wave_freq_hz[ids] = float(self.spec["sampling"]["height_wave_hz"])
        self.handover_active[ids] = False
        self.handover_duration[ids] = float(j["outcome_seconds"])
        self.post_jump_commands[ids] = 0.
        self.post_jump_height[ids] = j["standing_height_m"]
        if ((pjh := j.get("post_jump_handover")) is not None and not self.spec.get("evaluation")
                and (self.mastery is None or self.mastery.stage >= 1)):
            jump_ids = ids[self.mask("jump")[ids]]
            if len(jump_ids):
                phase = next(row for row in reversed(self.spec["phases"]) if row["start_update"] <= update)
                active_ho = self.random(len(jump_ids)) < float(pjh["fraction"])
                self.handover_active[jump_ids] = active_ho
                d_lo, d_hi = pjh["request_duration_range_s"]
                if "crouch_profile" in j:
                    _, crouch_s = self.crouch_timing()
                    extra_crouch = (crouch_s[jump_ids] - j["crouch_seconds"]).clamp_min(0.)
                    self.handover_duration[jump_ids] = d_lo + (d_hi - d_lo) * self.random(len(jump_ids)) + extra_crouch
                else:
                    self.handover_duration[jump_ids] = d_lo + (d_hi - d_lo) * self.random(len(jump_ids))
                vx_lo = max(float(pjh["vx_range_m_s"][0]), -float(phase["vx_max_m_s"]))
                vx_hi = min(float(pjh["vx_range_m_s"][1]), float(phase["vx_max_m_s"]))
                wz_lo = max(float(pjh["wz_range_rad_s"][0]), -float(phase["yaw_max_rad_s"]))
                wz_hi = min(float(pjh["wz_range_rad_s"][1]), float(phase["yaw_max_rad_s"]))
                h_lo = max(float(pjh["height_range_m"][0]), float(phase["height_range_m"][0]))
                h_hi = min(float(pjh["height_range_m"][1]), float(phase["height_range_m"][1]))
                self.post_jump_commands[jump_ids, 0] = vx_lo + (vx_hi - vx_lo) * self.random(len(jump_ids))
                self.post_jump_commands[jump_ids, 2] = wz_lo + (wz_hi - wz_lo) * self.random(len(jump_ids))
                self.post_jump_height[jump_ids] = h_lo + (h_hi - h_lo) * self.random(len(jump_ids))
        if "fast_forward_jump" in self.spec:
            self._reset_fast_jump(ids, update)
        if (mhw := self.spec.get("moving_height_wave")) is not None:
            motion_mask = torch.zeros(len(ids), device=self.device, dtype=torch.bool)
            for tname in mhw["motion_tasks"]:
                motion_mask |= self.mask(tname)[ids]
            spin_mask = self.mask("spin")[ids]
            u = self.random(len(ids))
            active_wave = (motion_mask & (u < mhw["motion_fraction"])) | (spin_mask & (u < mhw["spin_fraction"]))
            self.wave_active[ids] = active_wave
            f_lo, f_hi = mhw["freq_hz_range"]
            freq = f_lo+(f_hi-f_lo)*self.random(len(ids))
            self.wave_freq_hz[ids] = torch.where(active_wave, freq, float(self.spec["sampling"]["height_wave_hz"]))
        if self.has_platform:
            self._reset_platform(ids[self.mask("platform")[ids]], update)
        if self.terrain is not None:
            self.terrain.reset(ids, update)
        if self.standup_active is not None:
            lcr = self.spec["low_crouch_standup_reset"]
            self.standup_active[ids] = False
            self.standup_immediate[ids] = False
            if not self.spec.get("evaluation"):
                lane_mask = torch.zeros(len(ids), device=self.device, dtype=torch.bool)
                for tname in lcr["tasks"]:
                    lane_mask |= self.mask(tname)[ids]
                chosen = lane_mask & (self.random(len(ids)) < float(lcr["fraction"]))
                selected = ids[chosen]
                if len(selected):
                    l_lo, l_hi = lcr["leg_length_range_m"]
                    a_lo, a_hi = lcr["leg_angle_range_rad"]
                    p_lo, p_hi = lcr["pitch_range_deg"]
                    self.standup_active[selected] = True
                    self.standup_leg_length[selected] = l_lo + (l_hi - l_lo) * self.random(len(selected))
                    self.standup_leg_angle[selected] = a_lo + (a_hi - a_lo) * self.random(len(selected))
                    self.standup_pitch_rad[selected] = (
                        (p_lo + (p_hi - p_lo) * self.random(len(selected))) * (math.pi / 180.)
                    )
                    self.standup_immediate[selected] = bool(lcr.get("immediate_position_hold", True))
        evaluation = self.spec.get("evaluation")
        if evaluation:
            selected = ids[self.mask(evaluation["target"])[ids]]
            cell = evaluation["cell"]
            self.height[selected] = cell["height"]
            self.pre_jump_height[selected] = cell["height"]
            self.wave_active[selected] = False
            if self.standup_active is not None and cell.get("standup_leg_length_m") is not None:
                self.standup_active[selected] = True
                self.standup_leg_length[selected] = float(cell["standup_leg_length_m"])
                self.standup_leg_angle[selected] = float(cell.get("standup_leg_angle_rad", 0.0))
                self.standup_pitch_rad[selected] = math.radians(float(cell.get("standup_pitch_deg", 0.0)))
                self.standup_immediate[selected] = bool(
                    self.spec["low_crouch_standup_reset"].get("immediate_position_hold", True)
                )
            if self.terrain is not None:
                if "yaw_deg" in cell and cell["task"] != "bump":
                    self.terrain.yaw[selected] = math.radians(cell["yaw_deg"])
                if "rpm" in cell:
                    self.terrain.sign[selected] = 1. if cell["rpm"] >= 0 else -1.
                if cell.get("mode") == "jump":
                    from wheelleg.curriculum.terrain import JUMP
                    self.terrain.mode[selected] = JUMP
                    a,b = self.spec["slope"]["jump"]["request_delay_s"]
                    self.delay[selected] = a+(b-a)*self.random(len(selected))
                    self.terrain.speed[selected] = cell["speed"]

    def _reset_fast_jump(self, ids, update):
        cfg = self.spec["fast_forward_jump"]
        self.fast_jump_vx[ids] = 0.
        lanes = ids[self.mask("jump")[ids]]
        if not len(lanes):
            return
        evaluation = self.spec.get("evaluation")
        if evaluation:
            command = evaluation["cell"].get("command")
            if evaluation["target"] != "jump" or command is None or not evaluation["cell"].get("fast_forward"):
                return
            self.fast_jump_vx[lanes] = command[0]
        else:
            if self.mastery is not None:
                if self.mastery.stage < 2 or self.mastery.stage2_progress < 0.25:
                    return
                progress = self.mastery.fast_jump_progress()
            else:
                start, end = cfg["ramp"]
                if update < start:
                    return
                progress = min(1., (update-start)/(end-start))
            low, high = cfg["speed_start_m_s"], cfg["speed_final_m_s"]
            ceiling = low+(high-low)*progress
            lanes = lanes[self.random(len(lanes)) < cfg["fraction"]]
            draw = self.random(len(lanes))
            speed = low+(ceiling-low)*self.random(len(lanes))
            speed = torch.where(draw < cfg["focus_fraction"],
                                min(ceiling, cfg["focus_speed_m_s"]), speed)
            speed = torch.where(draw >= 1.-cfg["ceiling_fraction"], ceiling, speed)
            self.fast_jump_vx[lanes] = speed
        lo, hi = cfg["runup_s"]
        self.delay[lanes] = lo+(hi-lo)*self.random(len(lanes))
        # Keep the speed command throughout the jump and recovery interval.
        self.handover_active[lanes] = False

    def _reset_platform(self, ids, update):
        """Episode mode, speed, reference, run-up and start pose; terrain never drives the request."""
        if not len(ids):
            return
        p, j = self.spec["platform"], self.spec["jump"]
        n = len(ids)
        self.height_limit = self.platform_height_limit(update)
        unlocked = self.rise[ids] <= self.height_limit+1e-6
        if self.step_up:
            from wheelleg.curriculum.step_up import FULL_ASCENT, GROUND_RECOVERY, HIP_RECOVERY, KNEE_RECOVERY

            lo, hi = p["speed_range_m_s"]
            self.platform_speed[ids] = lo+(hi-lo)*self.random(n)
            lo, hi = p["start_distance_m"]
            draw = self.random(n)
            practice = p["recovery_practice"]
            progress = min(update/self.spec["total_updates"], 1.)
            early_near, late_near = p["near_start_fraction"]
            use_near = self.random(n) < early_near+(late_near-early_near)*progress
            near_lo, near_hi = p["near_start_distance_m"]
            distance = torch.where(use_near, near_lo+(near_hi-near_lo)*draw, lo+(hi-lo)*draw)
            fraction = practice["start_fraction"]+(practice["final_fraction"]-practice["start_fraction"])*progress
            rehearse = (update >= practice["enable_update"]) & (self.random(n) < fraction)
            start_deck, end_deck = practice["deck_ramp_updates"]
            deck_progress = min(max((update-start_deck)/max(end_deck-start_deck, 1), 0.), 1.)
            deck = self.random(n) < deck_progress*(1.-practice["ground_final_fraction"])
            ground = rehearse & ~deck
            flex = self.random(n) < practice["knee_practice_fraction"]
            suffix = torch.where(ground, GROUND_RECOVERY, torch.where(flex, KNEE_RECOVERY, HIP_RECOVERY))
            self.step_up_practice[ids] = torch.where(rehearse, suffix, FULL_ASCENT)
            lo, hi = practice["chassis_past_edge_m"]
            depth_draw = self.random(n)
            hip_lo, hip_hi = practice["hip_chassis_past_edge_m"]
            past_edge = torch.where(flex, lo+(hi-lo)*depth_draw, hip_lo+(hip_hi-hip_lo)*depth_draw)
            from_edge = torch.where(unlocked, -distance, -p["flat_offset_m"])
            offset = torch.where(rehearse & deck, past_edge, from_edge)
            self.start_x[ids] = p["near_edge_x_m"]+torch.where(ground, -p["flat_offset_m"], offset)
            lo, hi = practice["wheel_above_belly_m"]
            self.practice_wheel_gap[ids] = lo+(hi-lo)*self.random(n)
            swept_lo,swept_hi = practice["swept_leg_reach_m"]
            folded_lo,folded_hi = practice["folded_leg_reach_m"]
            reach_draw = self.random(n)
            self.practice_leg_reach[ids] = torch.where(flex | ground, swept_lo+(swept_hi-swept_lo)*reach_draw,
                                                       folded_lo+(folded_hi-folded_lo)*reach_draw)
            self.mode[ids] = torch.where(unlocked | rehearse, OVER, FLAT)
            return
        over = self.random(n) < p["over_fraction"]
        mode = torch.where(unlocked, torch.where(over, OVER, DRIVE_OFF), FLAT)
        low, high = p["speed_range_m_s"]
        speed = low+(high-low)*self.random(n)
        a, b = p["runup_seconds"]
        runup = speed*(a+(b-a)*self.random(n))
        jitter = speed*p["timing_jitter_s"]*(2*self.random(n)-1)
        lo, hi = p["drive_off_start_m"]
        before_far = lo+(hi-lo)*self.random(n)
        step = step_profile(self.rise[ids], self.spec)
        is_over = mode == OVER
        near, wheel = p["near_edge_x_m"], p["wheel_center_offset_x_m"]
        # At the reference apex the wheel centre is half a radius before the
        # near face; the raised stance has already carried the armor over it.
        over_x = near-.5*j["wheel_radius_m"]-wheel-speed*step["to_apex"]-runup+jitter
        self.start_x[ids] = torch.where(is_over, over_x,
            torch.where(mode == DRIVE_OFF, near+p["length_m"]-wheel-before_far, near-p["flat_offset_m"]))
        # Step-up: odometry run-up. Locked lanes keep the time-based flat-jump
        # request already sampled in reset(); drive-off never requests.
        self.trigger_distance[ids] = torch.where(is_over, runup, 1e9)
        self.delay[ids] = torch.where(mode == FLAT, self.delay[ids], 1e3)
        self.mode[ids] = mode
        self.platform_speed[ids] = speed
        self.apex[ids] = torch.where(is_over, step["apex"], self.apex[ids])
        for name in ("stance", "crouch", "release", "raise_s", "hold_s", "crouch_s"):
            flat = {"stance": j["standing_height_m"], "crouch": j["crouch_height_m"],
                    "release": j["release_height_m"], "raise_s": 0., "hold_s": 0.,
                    "crouch_s": j["crouch_seconds"]}[name]
            getattr(self, "ref_"+name)[ids] = torch.where(is_over, step[name], flat)
        self.odometry[ids] = 0.

    def advance_platform_requests(self, age, distance):
        """Explicit step-up request from wheel odometry along the commanded run-up.

        A lane that has not covered its run-up by the deadline is requested
        anyway, so standing still never avoids the step-up outcome.
        """
        if not self.has_platform or self.step_up:
            return
        over = self.mask("platform") & (self.mode == OVER)
        self.odometry += torch.where(over, distance, 0.)
        fire = over & (self.delay > 999.) & ((self.odometry >= self.trigger_distance)
            | (age >= self.spec["platform"]["request_deadline_s"]))
        self.delay = torch.where(fire, age, self.delay)

    def support_height(self, xy):
        """Ground height under env-local points (..., 2); reward/acceptance only."""
        if not self.has_platform:
            if self.terrain is not None:
                return self.terrain.support_height(xy)
            return torch.zeros(xy.shape[:-1], device=xy.device)
        p = self.spec["platform"]
        near = p["near_edge_x_m"]
        inside = ((xy[..., 0] >= near) & (xy[..., 0] <= near+p["length_m"])
                  & (xy[..., 1].abs() <= .5*p["width_m"]))
        rise = self.rise.reshape(-1, *([1]*(xy.dim()-2)))
        lane = self.mask("platform").reshape_as(rise)
        value = torch.where(inside & lane, rise, 0.)
        if self.terrain is not None:
            value = value+self.terrain.support_height(xy)
        return value

    def update_commands(self, age, phase):
        due = age >= self.next_sample
        if self.terrain is not None:
            due &= ~self.terrain.terrain_lane
        ids = due.nonzero().flatten()
        if len(ids):
            index = self.tasks.index
            r = self.role[ids]
            n, vmax, yawmax = len(ids), phase["vx_max_m_s"], phase["yaw_max_rad_s"]
            speed = .1+(max(vmax, .1)-.1)*self.random(n)
            low = self.random(n) < self.spec["sampling"]["low_speed_probability"]
            lo, hi = self.spec["sampling"]["low_speed_range_m_s"]
            speed = torch.where(low, lo+(min(hi, vmax)-lo)*self.random(n), speed)
            cmd = torch.zeros(n, 3, device=self.device)
            cmd[:, 0] = torch.where(r == index("forward"), speed, 0.)
            cmd[:, 0] = torch.where(r == index("reverse"), -speed, cmd[:, 0])
            # Alternate signs by lane and sample generation, preserving both
            # directions even when a task contains only one or two lanes.
            generation = torch.floor(age[ids]/self.spec["sampling"]["command_hold_seconds"]).long()
            sign = torch.where((ids+generation) % 2 == 0, 1., -1.)
            turn = r == index("turn")
            travel_sign = torch.where((ids//2+generation//2) % 2 == 0, 1., -1.)
            cmd[:, 0] = torch.where(turn, travel_sign*.2, cmd[:, 0])
            cmd[:, 2] = torch.where(turn, sign*(.25+max(yawmax-.25, 0.)*self.random(n)), 0.)
            dash = r == index("dash")
            dash_sign = torch.where((ids+generation//2) % 2 == 0, 1., -1.)
            sprint = generation % 2 == 0
            cmd[:, 0] = torch.where(dash & sprint, dash_sign*vmax*(.75+.25*self.random(n)), cmd[:, 0])
            spin = r == index("spin")
            spin_cfg = self.spec.get("spin_curriculum")
            if spin_cfg is not None:
                completed = phase.get("completed_update", phase["start_update"])
                ramp = spin_cfg["ramp"]
                progress = min(max((completed-ramp[0])/max(ramp[1]-ramp[0], 1), 0.), 1.)
                # Keep the early balance course. Once the ramp starts, V31 anchors
                # interpolation to a fixed speed independent of ordinary yaw phases.
                start = spin_cfg.get("start_rad_s", yawmax) if completed >= ramp[0] else yawmax
                spinmax = max(start, start+(spin_cfg["max_rad_s"]-start)*progress)
                low_frac = spin_cfg["min_fraction"]
                cmd[:, 2] = torch.where(spin, sign*spinmax*(low_frac+(1.-low_frac)*self.random(n)), cmd[:, 2])
            else:
                # Retain the original late-course spin range, including 100 rpm.
                spin_starts = self.spec["special_mode_starts"]
                spinmax = 4.5*math.pi if phase.get("completed_update", 0) >= spin_starts["spin_mid"] else yawmax
                if phase["start_update"] >= spin_starts["spin_low"]:
                    spinmax = max(spinmax, 3.25*math.pi)
                cmd[:, 2] = torch.where(spin, sign*spinmax*(.5+.5*self.random(n)), cmd[:, 2])
            arc = self.spec.get("arc_commands")
            if arc:
                # Arcs: the same speed samples plus a yaw rate whose centripetal
                # acceleration stays below the configured wheel-slip margin.
                lanes = (r == index("forward")) | (r == index("reverse")) | dash
                vx = cmd[:, 0].abs()
                cap = arc["max_centripetal_m_s2"]
                limit = torch.minimum(torch.full_like(vx, yawmax), cap/vx.clamp_min(1e-3))
                turn_draw = self.random(n)
                pick = (lanes & (turn_draw < arc["probability"]) & (vx >= arc["min_speed_m_s"])
                        & (limit > arc["min_yaw_rad_s"]))
                yaw_sign = torch.where(self.random(n) < .5, 1., -1.)
                yaw_draw = self.random(n)
                yaw_low = arc["min_yaw_rad_s"]
                yaw = yaw_sign*(yaw_low+(limit-yaw_low).clamp_min(0.)*yaw_draw)
                fast = arc.get("fast")
                if fast is not None and vmax >= fast["minimum_phase_vx_m_s"]:
                    p = arc["probability"]*fast["conditional_probability"]
                    fraction = fast["speed_fraction_min"]
                    fast_vx = vmax*(fraction+(1.-fraction)*(turn_draw/p).clamp_max(1.))
                    fast_limit = torch.minimum(torch.full_like(vx, yawmax), cap/fast_vx)
                    fast_pick = pick & ~low & (turn_draw < p) & (fast_limit > yaw_low)
                    lateral = fast["lateral_fraction_min"]
                    fast_yaw = yaw_sign*(yaw_low+(fast_limit-yaw_low)*(lateral+(1.-lateral)*yaw_draw))
                    cmd[:, 0] = torch.where(fast_pick, cmd[:, 0].sign()*fast_vx, cmd[:, 0])
                    yaw = torch.where(fast_pick, fast_yaw, yaw)
                if "correction_fraction" in arc:
                    correction = self.random(n) < arc["correction_fraction"]
                    if "brief_tap_fraction" in arc:
                        tap = correction & (self.random(n) < arc["brief_tap_fraction"])
                        trim = correction & ~tap
                    else:
                        tap = torch.zeros_like(correction)
                        trim = correction
                    small = .35*(.25+.75*self.random(n))
                    small = torch.minimum(small, arc["correction_max_m_s2"]/cmd[:, 0].abs().clamp_min(.1))
                    yaw = torch.where(trim, yaw.sign()*small, yaw)
                    self.arc_yaw[ids] = torch.where(pick, yaw, 0.)
                    self.arc_entry[ids] = age[ids]+arc["entry_s"]
                    length = .12+.38*self.random(n)
                    if "brief_tap_fraction" in arc:
                        t_lo, t_hi = arc["brief_tap_duration_s"]
                        tap_len = t_lo+(t_hi-t_lo)*self.random(n)
                        length = torch.where(tap, tap_len, length)
                    self.arc_exit[ids] = torch.where(correction, self.arc_entry[ids]+length, age[ids]+arc["exit_s"])
                cmd[:, 2] = torch.where(pick, yaw, cmd[:, 2])
            self.commands[ids] = cmd
            hlow, hhigh = phase["height_range_m"]
            self.height[ids] = hlow+(hhigh-hlow)*self.random(n)
            if (self.standup_active is not None and not self.spec.get("evaluation")
                    and (lcr := self.spec.get("low_crouch_standup_reset")) is not None):
                hpf = float(lcr.get("height_preset_fraction", 0.))
                presets = lcr.get("height_presets_m", ())
                if hpf > 0. and presets:
                    st_mask = self.standup_active[ids] & (generation == 0)
                    if st_mask.any():
                        pick_preset = st_mask & (self.random(n) < hpf)
                        vals = torch.tensor(
                            [min(max(float(v), hlow), hhigh) for v in presets],
                            device=self.device, dtype=self.height.dtype)
                        pidx = (self.random(n) * len(vals)).long().clamp_max(len(vals) - 1)
                        self.height[ids] = torch.where(pick_preset, vals[pidx], self.height[ids])
            jump_only = r == index("jump")
            airborne_only = r == index("airborne")
            self.height[ids[jump_only]] = self.pre_jump_height[ids[jump_only]]
            self.height[ids[airborne_only]] = self.spec["jump"]["standing_height_m"]
            moving = self.spec["jump"].get("moving_jump")
            if moving:
                ramp = self.moving_ramp()
                rank = (self.mask("jump").long().cumsum(0)-1)[ids]
                direction = torch.where((rank//2+generation) % 2 == 0, 1., -1.)
                if "speed_range_m_s" in moving:
                    fraction = moving["fraction"]
                    travel = (torch.floor((rank+1)*fraction) > torch.floor(rank*fraction)) & (r == index("jump"))
                    a, b = moving["speed_range_m_s"]
                    jump_speed = (a+(b-a)*self.random(n))*ramp
                else:
                    travel = (rank % 2 == 0) & (r == index("jump"))
                    jump_speed = moving["maximum_vx_m_s"]*ramp
                self.commands[ids, 0] = torch.where(travel, direction*jump_speed, self.commands[ids, 0])
            hold = torch.where(r == index("stand"),
                self.spec["sampling"]["standing_command_hold_seconds"], self.spec["sampling"]["command_hold_seconds"])
            if self.has_platform:
                plat = r == index("platform")
                platform_speed = self.platform_speed[ids]
                if not self.step_up:
                    platform_speed = torch.where(self.mode[ids] == FLAT, platform_speed*self.moving_ramp(), platform_speed)
                self.commands[ids] = torch.where(plat[:, None], 0., self.commands[ids])
                self.commands[ids, 0] = torch.where(plat, platform_speed, self.commands[ids, 0])
                self.height[ids[plat]] = self.spec["jump"]["standing_height_m"]
                hold = torch.where(plat, 1e3, hold)
            if "fast_forward_jump" in self.spec:
                fast = self.fast_jump_vx[ids] > 0.
                self.commands[ids, 0] = torch.where(fast, self.fast_jump_vx[ids], self.commands[ids, 0])
                hold = torch.where(fast, 1e3, hold)
            self.next_sample[ids] = age[ids]+hold
            if self.spin_course is not None:
                self.spin_course.sample(ids[spin], age, spinmax, phase["height_range_m"])
                self.wave_active[ids] &= self.arc_yaw[ids] == 0.
        if hasattr(self, "arc_yaw"):
            inside = (age >= self.arc_entry) & (age < self.arc_exit)
            self.commands[:, 2] = torch.where(self.arc_yaw != 0., self.arc_yaw*inside, self.commands[:, 2])
        if self.spin_course is not None:
            self.spin_course.step(age)
        if self.terrain is not None:
            self.terrain.update_commands(age)
        evaluation = self.spec.get("evaluation")
        if evaluation:
            selected = self.mask(evaluation["target"])
            cell = evaluation["cell"]
            if cell.get("command") is not None:
                self.commands[selected] = self.commands.new_tensor(cell["command"])
            elif cell["task"] == "jump":
                self.commands[selected] = 0.
            self.height[selected] = cell["height"]
            if cell.get("mode") == "height":
                self.height[selected] = .32+.06*torch.sin(age[selected]*math.pi)
            if cell["task"] == "balls" and cell.get("mode","").startswith("spin"):
                spin = (age[selected] >= evaluation["start_s"]) & (age[selected] < evaluation["end_s"])
                self.commands[selected] = 0.
                self.commands[selected,2] = self.terrain.sign[selected]*float(cell["mode"][4:])*math.pi/30.*spin
            if cell.get("mode") == "brake":
                self.commands[selected] = 0.
                self.commands[selected,0] = torch.where(age[selected] < 2.5,.6,0.)
            if cell.get("kind") == "arc":
                turning = (age[selected] >= cell["entry_s"]) & (age[selected] < cell["exit_s"])
                self.commands[selected, 2] = torch.where(turning, self.commands[selected, 2], 0.)
        if self.step_up:
            from wheelleg.curriculum.step_up import FULL_ASCENT, GROUND_RECOVERY

            # Recovery resets skip the run-up and rehearse with the same
            # forward request that would already be active at the step.
            platform = self.mask("platform")
            step = self.spec["platform"]["step_up"]
            ramp = ((age-step["stand_before_drive_s"])/step["forward_ramp_s"]).clamp(0., 1.)
            ramp.masked_fill_(self.step_up_practice != FULL_ASCENT, 1.)
            ground = self.step_up_practice == GROUND_RECOVERY
            ramp.masked_fill_(ground, 0.)
            self.commands[:, 0] = torch.where(platform, self.platform_speed*ramp, self.commands[:, 0])
            self.height.masked_fill_(platform, step["high_stance_height_m"])
            self.height.masked_fill_(ground, self.spec["jump"]["standing_height_m"])
        hlow, hhigh = phase["height_range_m"]
        wave = (hlow+hhigh)/2+(hhigh-hlow)/2*torch.sin(
            2*math.pi*self.wave_freq_hz*age+self.wave_phase)
        cmds = self.commands
        heights = torch.where(self.mask("height") | self.wave_active, wave, self.height)
        handed_over = self.handover_active & ((age - self.delay) >= self.handover_duration)
        cmds = torch.where(handed_over[:, None], self.post_jump_commands, cmds)
        heights = torch.where(handed_over, self.post_jump_height, heights)
        return cmds, heights

    def reference(self, age):
        if self.has_platform and not self.step_up:
            return self._staged_reference(age)
        j = self.spec["jump"]
        jumper = self.requesters()
        t = age-self.delay
        crouch_h, crouch_s = self.crouch_timing()
        release_v = (2*9.81*(self.apex-j["release_height_m"])).sqrt()
        duration = 2*(j["release_height_m"]-crouch_h)/release_v
        push_time = (t-crouch_s).clamp_min(0.)
        crouch = jumper & (t >= 0) & (t < crouch_s)
        push = jumper & (t >= crouch_s) & (push_time <= duration)
        v2 = j.get("reward_version", 1) >= 2
        flight_seconds = 2*release_v/9.81 if v2 else 1.
        handed_over = self.handover_active & (t >= self.handover_duration)
        flight = jumper & (push_time > duration) & (push_time < duration+flight_seconds) & ~handed_over
        active = ((jumper & (t >= 0) & ~handed_over) | self.mask("airborne")) & (age < j["outcome_seconds"])
        p = (t/crouch_s).clamp(0., 1.)
        standing = torch.full_like(age, j["standing_height_m"])
        start_h = self.pre_jump_height
        h = torch.where(crouch, start_h+(crouch_h-start_h)*(3*p.square()-2*p.pow(3)), standing)
        acceleration = release_v/duration
        if (push_h := j.get("push_height_target_m")) is not None:
            h = torch.where(push, float(push_h), h)
        else:
            h = torch.where(push, crouch_h+.5*acceleration*push_time.square(), h)
        if v2:
            h = torch.where(flight, j["release_height_m"], h)
        v = torch.where(push, acceleration*push_time, 0.)
        return dict(height=h, velocity=v, push=push, flight=flight, active=active,
                    crouch=crouch, after_push=jumper & (push_time > duration),
                    release_velocity=release_v, requested=jumper & (t >= 0) & ~handed_over)

    def _staged_reference(self, age):
        """Per-lane raise -> hold -> crouch -> push -> flight; flat lanes have no raise/hold.

        With flat constants this equals the historical reference. ``crouch``
        marks every pre-push preparation stage so tracking pays the raise too.
        """
        j = self.spec["jump"]
        jumper = self.requesters()
        t = age-self.delay
        stance, low, release = self.ref_stance, self.ref_crouch, self.ref_release
        release_v = (2*9.81*(self.apex-release)).sqrt()
        duration = 2*(release-low)/release_v
        hold_end = self.ref_raise_s+self.ref_hold_s
        push_start = hold_end+self.ref_crouch_s
        push_time = (t-push_start).clamp_min(0.)
        prepare = jumper & (t >= 0) & (t < push_start)
        push = jumper & (t >= push_start) & (push_time <= duration)
        flight = jumper & (push_time > duration) & (push_time < duration+2*release_v/9.81)
        active = ((jumper & (t >= 0)) | self.mask("airborne")) & (age < j["outcome_seconds"])
        smooth = lambda x: 3*x.square()-2*x.pow(3)
        rise = smooth((t/self.ref_raise_s.clamp_min(1e-6)).clamp(0., 1.))
        down = smooth(((t-hold_end)/self.ref_crouch_s).clamp(0., 1.))
        standing = j["standing_height_m"]
        h = torch.where(t < hold_end, standing+(stance-standing)*rise, stance+(low-stance)*down)
        h = torch.where(prepare, h, torch.full_like(age, standing))
        acceleration = release_v/duration
        h = torch.where(push, low+.5*acceleration*push_time.square(), h)
        h = torch.where(flight, release, h)
        v = torch.where(push, acceleration*push_time, 0.)
        return dict(height=h, velocity=v, push=push, flight=flight, active=active,
                    crouch=prepare, after_push=jumper & (push_time > duration),
                    release_velocity=release_v, requested=jumper & (t >= 0))

    def context(self, base, age):
        """No sensor or observer parameter is accepted at this boundary."""
        result = base.clone()
        handed_over = self.handover_active & ((age - self.delay) >= self.handover_duration)
        jump = self.requesters() & (age >= self.delay) & ~handed_over
        air = self.mask("airborne")
        selected = jump | air
        result.masked_fill_(selected[:, None], 0.)
        result[:, 4] = torch.where(selected, 1., result[:, 4])
        result[:, 5] = torch.where(jump, self.apex, result[:, 5])
        elapsed = torch.where(jump, age-self.delay, age).clamp(0., 6.)
        result[:, 6] = torch.where(selected, elapsed, result[:, 6])
        if self.has_platform and not self.step_up:
            # Step-jump request: the operator-declared rise rides in the
            # reserved "stair" slot; flat requests keep it at zero.
            step = jump & self.mask("platform") & (self.mode == OVER)
            result[:, 1] = torch.where(step, self.rise, result[:, 1])
        return result


