"""V9 time-only terrain commands. Physical observations never enter this module."""
from __future__ import annotations

import math

import torch

GROUND_TASKS = ("slope", "step_down", "bump")
TERRAIN_TASKS = (*GROUND_TASKS, "balls")
STAND, SPIN, DRIVE, JUMP = 1, 2, 3, 4


def ramp(update, span, start, final):
    progress = min(max((update-span[0])/max(span[1]-span[0], 1), 0.), 1.)
    return start+(final-start)*progress


def unlocked_limit(update, cfg, unit):
    u = cfg["unlock"]
    if update < u["start_update"]:
        return 0.
    return ramp(update, (u["start_update"], u["full_update"]), u["start_"+unit], u["final_"+unit])


def validate_terrain(spec):
    """Fail closed on nonfinite geometry, time, physical and reward parameters."""
    def finite(value):
        if isinstance(value, dict):
            return all(finite(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return all(finite(v) for v in value)
        return not isinstance(value, (int, float)) or math.isfinite(value)
    ground_tasks = tuple(task for task in GROUND_TASKS if task in spec.get("tasks", GROUND_TASKS))
    required = (*ground_tasks, "level", "position_hold", "terrain_reward_weights")
    if "balls" in spec or "balls" in spec.get("tasks", ()):
        required += ("balls",)
    for key in required:
        if key not in spec or not finite(spec[key]):
            raise ValueError("Invalid or missing V9 terrain block: "+key)
    for name, unit, ceiling in (("slope", "angle_deg", 12.), ("step_down", "height_m", .25),
                                ("bump", "height_m", .07)):
        if name not in ground_tasks:
            continue
        cfg = spec[name]
        values = cfg["lane_angles_deg" if name == "slope" else "lane_heights_m"]
        u = cfg["unlock"]
        if (not values or min(values) < 0. or max(values) > ceiling+1e-8
                or not 0 <= u["start_update"] <= u["full_update"]
                or not 0 <= u["start_"+unit] <= u["final_"+unit] <= ceiling
                or cfg["episode_seconds"] <= 0):
            raise ValueError("Invalid V9 "+name+" curriculum")
        if name == "bump":
            if (m := cfg.get("mastery")) is not None:
                if (not isinstance(m, dict) or values != sorted(set(values)) or min(values) <= 0
                        or not all(isinstance(m.get(k), int) and m[k] > 0 for k in
                                   ("min_episodes_per_group", "required_windows", "series_ramp_updates", "review_updates"))
                        or not all(0. <= m.get(k, -1.) <= 1. for k in
                                   ("pass_fraction", "max_terminated_fraction", "max_stall_fraction",
                                    "retention_fraction", "maneuver_scale"))
                        or not 0. < m.get("recovery_s", 0.) < cfg["stall_extra_s"]
                        or m.get("dual_width_m", 0.) < 2*cfg["side_offset_m"]+cfg["strip_length_m"]
                        or m.get("platform_length_m", 0.) <= max(cfg["strip_widths_m"])
                        or not all(len(m.get(k, ())) == 2 and 0. < m[k][0] <= m[k][1] for k in
                                   ("early_speed_m_s", "early_height_m", "final_height_m"))
                        or (len(values) == 1 and spec.get("evaluation", {}).get("target") != "bump")):
                    raise ValueError("Invalid bump.mastery")
            if (jitter := cfg.get("start_x_jitter_m")) is not None:
                if (not isinstance(jitter, (list, tuple)) or len(jitter) != 2
                        or not -2. <= jitter[0] <= jitter[1] < cfg["first_strip_x_m"] - cfg["window_margin_m"] - .1):
                    raise ValueError("Invalid bump.start_x_jitter_m")
            if (scaled := cfg.get("scaled_during_window")) is not None:
                if (not isinstance(scaled, dict)
                        or any(not isinstance(k, str) or type(v) not in (int, float) or not 0. <= v <= 1.
                               for k, v in scaled.items())):
                    raise ValueError("Invalid bump.scaled_during_window")
            if (reflex := cfg.get("reflex_reward")) is not None:
                pos = ("impact_force_n", "work_norm_j", "min_pass_work_j", "lift_bonus", "mount_bonus",
                       "top_bonus", "cross_bonus", "level_deadband_deg", "level_scale_deg", "pre_stall_extra_s")
                mode = reflex.get("mode", "forward_swing") if isinstance(reflex, dict) else None
                if (not isinstance(reflex, dict)
                        or mode not in ("forward_swing", "active_suspension")
                        or any(type(reflex.get(k)) not in (int, float) or reflex[k] <= 0. for k in pos)):
                    raise ValueError("Invalid bump.reflex_reward")
                if mode == "active_suspension":
                    susp_pos = ("upright_sigma_deg", "top_tilt_sigma_deg", "top_wy_sigma_rad_s",
                                "neutral_x_sigma_m", "response_window_s", "response_decay_s", "max_cross_tilt_deg")
                    if any(type(reflex.get(k)) not in (int, float) or reflex[k] <= 0. for k in susp_pos):
                        raise ValueError("Invalid bump.reflex_reward active_suspension parameters")
    from wheelleg.rewards.terrain import STEP_DOWN_SUPPORT_TERMS
    down = spec["step_down"]
    support = down.get("support_recovery")
    weights = spec["terrain_reward_weights"]
    if support is not None:
        positive_fields = ("leg_reach_margin_m", "reach_limit_descent_s", "dual_support_hold_s", "return_s",
                           "height_error_scale_m", "leg_reach_error_scale_m", "vertical_speed_error_scale_m_s")
        sd_mode = support.get("mode", "legacy") if isinstance(support, dict) else None
        if (not isinstance(support, dict)
                or sd_mode not in ("legacy", "active_suspension")
                or any(type(support.get(key)) not in (int, float) or support[key] <= 0. for key in positive_fields)
                or support["dual_support_hold_s"]+support["return_s"] > down["window_after_landing_s"]
                or any(type(weights.get(key)) not in (int, float) or weights[key] >= 0. for key in STEP_DOWN_SUPPORT_TERMS)):
            raise ValueError("Invalid step-down support and recovery settings")
        if sd_mode == "active_suspension":
            sd_pos = ("upper_leg_min_body_height_m", "premature_drop_multiplier", "level_deadband_deg",
                      "level_scale_deg", "first_touch_bonus", "dual_hold_bonus",
                      "touch_tilt_sigma_deg", "touch_drop_sigma_m", "touch_vz_sigma_m_s")
            if (any(type(support.get(k)) not in (int, float) or support[k] <= 0. for k in sd_pos)
                    or support["premature_drop_multiplier"] < 1.):
                raise ValueError("Invalid step-down active_suspension settings")
    elif any(key in weights for key in STEP_DOWN_SUPPORT_TERMS):
        raise ValueError("Step-down support weights require support and recovery settings")
    if down.get("heading_ramp") is not None:
        if (not 0 <= down["heading_ramp"][0] < down["heading_ramp"][1]
                or not 0 <= down["heading_start_deg"] <= down["heading_offset_deg"] <= 45
                or not 0 < down["straight_fraction"] < 1):
            raise ValueError("Invalid step-down heading curriculum")
    if (low_frac := down.get("low_speed_fraction")) is not None:
        if (not 0. <= float(low_frac) < 1.
                or not down["speed_min_m_s"] < float(down.get("low_speed_max_m_s", 0.)) <= down["speed_max_final_m_s"]):
            raise ValueError("Invalid step-down low-speed sampling bounds")
    for name in (name for name in ("slope", "balls") if name in spec):
        f = spec[name]["mode_fractions"]
        if any(v < 0. for v in f.values()) or abs(sum(f.values())-1.) > 1e-9:
            raise ValueError("Invalid V9 mode fractions")
    if "balls" in spec:
        b = spec["balls"]
        if (not 0 < b["diameter_m"] <= .02 or not 0 < b["mass_kg"] <= .01
                or not 0 < b["coverage_start"] <= b["coverage_final"] <= .30
                or b["patch_side_m"] <= 0 or b["layouts"] < 1
                or not 0 <= b["coverage_review_probability"] <= 1):
            raise ValueError("Invalid V9 ball field")
        if not .001 <= b.get("reset_clearance_m",.001) <= .02:
            raise ValueError("V9 ball reset collision clearance must be 1..20 mm")
    from wheelleg.config.loader import solver_settings
    solver_settings(spec)
    jump = spec.get("slope", {}).get("jump")
    if ((jump is not None and (not 0 <= jump["probability_final"] <= .30 or jump["angle_limit_final_deg"] > 12))
            or not 0 < spec["position_hold"]["hold_sigma_m"]
            or not 0 < spec["level"]["roll_scale_deg"]
            or not 0 < spec["level"]["pitch_scale_deg"]):
        raise ValueError("Invalid V9 level/hold/jump settings")


class TerrainSchedule:
    """Fixed geometry and reset-sampled modes; a seeded child of TaskSchedule."""
    def __init__(self, schedule):
        self.s, self.spec = schedule, schedule.spec
        z = schedule.height
        self.rank = {}
        self.ids = {task:schedule.mask(task).nonzero().flatten()
                    for task in TERRAIN_TASKS if task in schedule.tasks}
        for task in self.ids:
            mask = schedule.mask(task)
            self.rank[task] = torch.where(mask, mask.long().cumsum(0)-1, -1)
        for name in ("yaw", "start_x", "start_y", "speed", "yaw_rate", "spin_rpm", "coverage",
                     "episode_count", "terrain_height", "slope_angle", "slope_yaw", "bump_yaw"):
            setattr(self, name, torch.zeros_like(z))
        self.mode = torch.zeros_like(z, dtype=torch.long)
        self.active = torch.zeros_like(z, dtype=torch.bool)
        self.sign = torch.ones_like(z)
        self.terrain_lane = torch.zeros_like(self.active)
        self.segment = torch.full_like(self.mode, -1)
        self.bump_course = None
        self.force_full_ball_coverage = False
        for task in self.ids:
            self.terrain_lane |= schedule.mask(task)
        self.slope_angle = self.fixed("slope", "lane_angles_deg")*math.pi/180.
        self.slope_yaw = (2*math.pi*torch.frac(self.rank["slope"].clamp_min(0)*.6180339887)
                          if "slope" in self.ids else torch.zeros_like(z))
        for task in ("step_down", "bump"):
            self.terrain_height += self.fixed(task, "lane_heights_m")
        self.bump_yaw = self.fixed("bump", "lane_yaws_deg")*math.pi/180.
        if "bump" in self.ids:
            widths = torch.tensor(self.spec["bump"]["strip_widths_m"], device=z.device)
            rank = self.rank["bump"].clamp_min(0)
            self.strip_widths = widths[(rank[:, None]+torch.arange(4, device=z.device)) % len(widths)]
            side = 1.-2.*((rank[:, None]+torch.arange(4, device=z.device)) % 2)
            self.strip_offsets = side*self.spec["bump"].get("side_offset_m", 0.)
            if "mastery" in self.spec["bump"]:
                from wheelleg.curriculum.bump_mastery import BumpMastery
                self.bump_course = BumpMastery(self)
            self.strip_starts = torch.full_like(self.strip_widths, self.spec["bump"]["first_strip_x_m"])
            self.strip_starts[:, 1:] += (self.strip_widths[:, :-1]+self.spec["bump"]["gap_m"]).cumsum(-1)

    def fixed(self, task, key):
        if task not in self.ids:
            return torch.zeros_like(self.s.height)
        values = torch.tensor(self.spec[task][key], device=self.s.device, dtype=self.s.height.dtype)
        return torch.where(self.s.mask(task), values[self.rank[task].clamp_min(0) % len(values)], 0.)

    def limits(self, update=None):
        u = self.s.update if update is None else update
        if "slope" not in self.ids:
            return dict(slope=0., step_down=unlocked_limit(u, self.spec["step_down"], "height_m"),
                        bump=self.bump_course.limit(u) if self.bump_course else unlocked_limit(u, self.spec["bump"], "height_m") if "bump" in self.ids else 0.,
                        spin_rpm=0., jump_probability=0., jump_angle=0., coverage=0.)
        p = self.spec["slope"]
        j = p["jump"]
        coverage = 0.
        if "balls" in self.ids:
            b = self.spec["balls"]
            if u >= b["coverage_ramp"][0]:
                coverage = ramp(u, b["coverage_ramp"], b["coverage_start"], b["coverage_final"])
        return dict(slope=unlocked_limit(u, p, "angle_deg"),
            step_down=unlocked_limit(u, self.spec["step_down"], "height_m"),
            bump=self.bump_course.limit(u) if self.bump_course else unlocked_limit(u, self.spec["bump"], "height_m"),
            spin_rpm=ramp(u, p["spin"]["rpm_ramp"], p["spin"]["rpm_start"], p["spin"]["rpm_final"]),
            jump_probability=ramp(u, j["probability_ramp"], 0., j["probability_final"]),
            jump_angle=ramp(u, j["angle_limit_ramp"], j["angle_limit_start_deg"], j["angle_limit_final_deg"]),
            coverage=coverage)

    def uniform(self, ids, bounds):
        return bounds[0]+(bounds[1]-bounds[0])*self.s.random(len(ids))

    def reset(self, ids, update):
        limits = self.limits(update)
        s = self.s
        for task in self.ids:
            lane = ids[s.mask(task)[ids]]
            if not len(lane):
                continue
            c, n = self.spec[task], len(lane)
            self.sign[lane] = torch.where((self.rank[task][lane]+self.episode_count[lane].long()) % 2 == 0, 1., -1.)
            self.episode_count[lane] += 1
            self.yaw[lane] = self.uniform(lane, [-math.pi, math.pi]) if task in ("slope", "balls") else 0.
            self.start_x[lane] = self.start_y[lane] = self.yaw_rate[lane] = 0.
            self.coverage[lane] = 0.
            self.segment[lane] = -1
            s.height[lane] = self.uniform(lane, c["height_range_m"])
            s.next_sample[lane] = 1e3
            s.delay[lane] = 1e3
            if task == "slope":
                self.active[lane] = self.slope_angle[lane] <= math.radians(limits[task])+1e-7
                pick = s.random(n)
                f = c["mode_fractions"]
                mode = torch.where(pick < f["spin"], SPIN, torch.where(pick < f["spin"]+f["stand"], STAND, DRIVE))
                j = c["jump"]
                jump = ((s.random(n) < limits["jump_probability"])
                    & (self.slope_angle[lane] <= math.radians(limits["jump_angle"])+1e-7) & self.active[lane])
                # Keep at least 70% non-jump exposure even for small reset
                # batches; independent Bernoulli draws alone exceed the quota.
                outside = s.mask("slope").clone()
                outside[lane] = False
                available = max(0,math.floor(int(s.mask("slope").sum())*j["probability_final"])
                    -int((outside & (self.mode == JUMP)).sum()))
                chosen = jump.nonzero().flatten()
                if len(chosen) > available:
                    jump[chosen[torch.argsort(s.random(len(chosen)))[available:]]] = False
                self.mode[lane] = torch.where(jump, JUMP, mode)
                review = self.uniform(lane, c["spin"]["review_fraction_of_max"])*limits["spin_rpm"]
                late = (update >= c["spin"]["late_update"]) & (s.random(n) < c["spin"]["late_band_probability"])
                self.spin_rpm[lane] = torch.where(late, self.uniform(lane, c["spin"]["late_band_rpm"]), review)
                self.speed[lane] = self.uniform(lane, c["drive"]["speed_range_m_s"])*self.sign[lane]
                self.yaw_rate[lane] = (self.uniform(lane, c["drive"]["yaw_range_rad_s"])*self.sign[lane]
                    *(s.random(n) < c["drive"]["arc_probability"]))
                self.start_x[lane] = self.uniform(lane, [-c["spawn_offset_m"], c["spawn_offset_m"]])
                self.start_y[lane] = self.uniform(lane, [-c["spawn_offset_m"], c["spawn_offset_m"]])
                jump_ids = lane[jump]
                s.delay[jump_ids] = self.uniform(jump_ids, j["request_delay_s"])
                self.speed[jump_ids] = self.uniform(jump_ids, j["moving_speed_m_s"])*self.sign[jump_ids]*(s.random(len(jump_ids)) < j["moving_fraction"])
            elif task == "step_down":
                self.active[lane] = self.terrain_height[lane] <= limits[task]+1e-7
                self.mode[lane] = DRIVE
                vmax = ramp(update, c["speed_ramp"], c["speed_max_start_m_s"], c["speed_max_final_m_s"])
                self.speed[lane] = self.uniform(lane, [c["speed_min_m_s"], vmax])
                if (low_frac := c.get("low_speed_fraction")) is not None and low_frac > 0.:
                    low_hi = min(vmax, float(c["low_speed_max_m_s"]))
                    if low_hi > c["speed_min_m_s"]:
                        low_speed = self.uniform(lane, [c["speed_min_m_s"], low_hi])
                        self.speed[lane] = torch.where(s.random(n) < low_frac, low_speed, self.speed[lane])
                self.yaw[lane] = self.uniform(lane, [-c["heading_offset_deg"], c["heading_offset_deg"]])*math.pi/180
                if c.get("heading_ramp") is not None:
                    limit = ramp(update, c["heading_ramp"], c["heading_start_deg"], c["heading_offset_deg"])
                    angle = self.uniform(lane, [0., limit])*math.pi/180
                    # Explicit straight review plus alternating left/right approaches.
                    straight = s.random(n) < c["straight_fraction"]
                    self.yaw[lane] = torch.where(straight, 0., angle*self.sign[lane])
                distance = self.uniform(lane, c["start_distance_m"])
                self.start_x[lane] = c["box_length_m"]-(distance-.011)*self.yaw[lane].cos()
                self.start_y[lane] = self.uniform(lane, [-c["lateral_offset_m"], c["lateral_offset_m"]])
            elif task == "bump":
                self.active[lane] = self.terrain_height[lane] <= limits[task]+1e-7
                self.mode[lane] = DRIVE
                reverse = s.random(n) < c["reverse_fraction"]
                self.yaw[lane] = torch.where(reverse, math.pi, 0.)
                self.speed[lane] = self.uniform(lane, c["speed_range_m_s"])*torch.where(reverse, -1., 1.)
                self.yaw_rate[lane] = c["arc_yaw_rad_s"]*self.sign[lane]*(s.random(n) < c["arc_fraction"])
                if (jitter := c.get("start_x_jitter_m")) is not None:
                    self.start_x[lane] = self.uniform(lane, jitter)
                if self.bump_course:
                    self.bump_course.sample(lane, update)
            else:
                self.active[lane] = limits["coverage"] > 0.
                review = self.uniform(lane, [c["coverage_review_min"], max(c["coverage_review_min"], limits["coverage"])])
                self.coverage[lane] = torch.where(s.random(n) < c["coverage_review_probability"], review, limits["coverage"])*self.active[lane]
                if self.force_full_ball_coverage:
                    self.coverage[lane] = limits["coverage"]
                f, pick = c["mode_fractions"], s.random(n)
                self.mode[lane] = torch.where(pick < f["stand"], STAND, torch.where(pick < f["stand"]+f["spin"], SPIN, DRIVE))
                self.spin_rpm[lane] = self.uniform(lane, c["spin_rpm"])
                self.speed[lane] = self.uniform(lane, c["shuttle"]["speed_m_s"])
                self.yaw_rate[lane] = c["shuttle"]["arc_yaw_rad_s"]*self.sign[lane]*(s.random(n) < .3)
            self.start_x[lane] = torch.where(self.active[lane], self.start_x[lane], -c["flat_offset_m"])

    def update_commands(self, age):
        s = self.s
        for task in self.ids:
            ids = self.ids[task]
            c, t = self.spec[task], age[ids]
            mode = self.mode[ids]
            cmd = torch.zeros(len(ids), 3, device=s.device)
            if task == "slope":
                spin = (mode == SPIN) & (t >= c["spin"]["pre_hold_s"]) & (t < c["spin"]["pre_hold_s"]+c["spin"]["spin_s"])
                drive = (mode == DRIVE) & (t >= 1.) & (t < 1.+c["drive"]["drive_s"])
                jumping = (mode == JUMP) & (t >= s.delay[ids])
                cmd[:, 0] = self.speed[ids]*(drive | jumping)
                cmd[:, 2] = torch.where(spin, self.sign[ids]*self.spin_rpm[ids]*math.pi/30., self.yaw_rate[ids]*drive)
                segment = torch.floor(t/c["stand"]["segment_s"]).long()
            elif task == "balls":
                spin = (mode == SPIN) & (t >= 1.) & (t < 5.)
                direction = torch.where(torch.floor(t/c["shuttle"]["period_s"]).long() % 2 == 0, 1., -1.)
                cmd[:, 0] = self.speed[ids]*direction*(mode == DRIVE)
                cmd[:, 2] = torch.where(spin, self.sign[ids]*self.spin_rpm[ids]*math.pi/30., self.yaw_rate[ids]*(mode == DRIVE)*direction)
                segment = torch.floor(t/2.).long()
            else:
                cmd[:, 0] = self.speed[ids]
                cmd[:, 2] = self.yaw_rate[ids]
                segment = torch.zeros_like(mode)
            changed = (mode == STAND) & (segment != self.segment[ids])
            sample = ids[changed]
            if len(sample):
                s.height[sample] = self.uniform(sample, c["height_range_m"])
            self.segment[ids] = segment
            s.commands[ids] = cmd

    def support_height(self, xy):
        from wheelleg.rewards.terrain import slope_height
        shape = (-1,)+ (1,)*(xy.dim()-2)
        slope = self.s.mask("slope") & self.active
        height = (slope_height(xy, self.slope_angle, self.slope_yaw, self.spec["slope"])
                  if "slope" in self.ids else torch.zeros(xy.shape[:-1], device=xy.device))
        height = torch.where(slope.reshape(shape), height, 0.)
        c = self.spec["step_down"]
        inside = (xy[..., 0] >= 0) & (xy[..., 0] <= c["box_length_m"]) & (xy[..., 1].abs() <= c["box_width_m"]/2)
        lane = (self.s.mask("step_down") & self.active).reshape(shape)
        if self.spec.get("bump", {}).get("side_offset_m"):
            height += self.bump_strip_height(xy.reshape(len(xy), -1, 2)).reshape_as(height)
        return torch.where(lane & inside, self.terrain_height.reshape(shape), height)

    def bump_windows(self, xy, margin=0.):
        normal = torch.stack((self.bump_yaw.cos(), self.bump_yaw.sin()), -1)
        along = (xy*normal[:, None]).sum(-1)
        cross = (xy*torch.stack((-normal[:, 1], normal[:, 0]), -1)[:, None]).sum(-1)
        length = self.bump_course.length[:, None, None] if self.bump_course else self.spec["bump"]["strip_length_m"]
        inside = ((along[..., None] >= self.strip_starts[:, None]-margin)
            & (along[..., None] <= (self.strip_starts+self.strip_widths)[:, None]+margin)
            & ((cross[..., None]-self.strip_offsets[:, None]).abs() <= length/2))
        if self.bump_course:
            inside &= self.bump_course.required[:, None]
        return inside & (self.s.mask("bump") & self.active)[:, None, None]

    def bump_strip_height(self, xy):
        return self.bump_windows(xy).any(-1)*self.terrain_height[:, None]
