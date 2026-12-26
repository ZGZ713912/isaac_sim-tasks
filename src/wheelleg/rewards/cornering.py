"""Flat-ground inward lean and bilateral support objectives for Wheelbipe."""
from __future__ import annotations

import math

import torch

ARC_TASKS = ("forward", "reverse", "turn", "dash")
REWARD_NAMES = ("cornering_leg_reach", "cornering_low_wheel_load")
POLICY_STATS = ("policy_samples", "lean_target_deg", "lean_actual_deg", "lean_error_deg", "reach_delta_m",
                "reach_target_delta_m", "reach_error_m", "height_adjustment_abs_m",
                "vx_error_m_s", "yaw_error_rad_s", "yaw_actual_rad_s")
PHYSICS_STATS = ("physics_samples", "weak_wheel_load_bw", "wheel_force_low_fraction")
STAT_NAMES = POLICY_STATS+PHYSICS_STATS
GRAVITY = 9.81


def validate_cornering(spec):
    c = spec["cornering"]
    positive = ("activation_m_s2", "release_m_s2", "reference_tau_s", "reach_margin_m", "reach_scale_m")
    if any(not math.isfinite(c[name]) or c[name] <= 0. for name in positive):
        raise ValueError("Cornering reference scales must be positive and finite")
    cap = spec["arc_commands"]["max_centripetal_m_s2"]
    if (not math.isfinite(cap) or not c["release_m_s2"] < c["activation_m_s2"] < cap
            or not 0. < c["minimum_wheel_load_bw"] < .5):
        raise ValueError("Invalid cornering activation or wheel load fraction")
    if "full_bank_m_s2" in c:
        mode = c.get("reference_mode", "measured")
        onset = c.get("onset_hold_s", 0.)
        fixed_h = c.get("fixed_height_bank", mode == "measured")
        if (mode not in ("measured", "command_deadzone")
                or not isinstance(fixed_h, bool)
                or not (isinstance(onset, (int, float)) and not isinstance(onset, bool)
                        and math.isfinite(onset) and 0. <= float(onset) <= .25)
                or not (c["activation_m_s2"] < c["full_bank_m_s2"] <= cap
                        and 0. < c["max_bank_deg"] <= 15.
                        and 0. < spec["arc_commands"]["correction_max_m_s2"] < c["release_m_s2"])):
            raise ValueError("Invalid correction and banking thresholds")
    if "brief_tap_fraction" in spec["arc_commands"]:
        arc = spec["arc_commands"]
        btf = arc["brief_tap_fraction"]
        btd = arc.get("brief_tap_duration_s")
        if (not isinstance(btf, (int, float)) or isinstance(btf, bool) or not 0. <= float(btf) <= 1.
                or not isinstance(btd, (list, tuple)) or len(btd) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                           and math.isfinite(v) for v in btd)
                or not 0. < float(btd[0]) <= float(btd[1]) <= .25):
            raise ValueError("Invalid arc_commands brief_tap settings")
    weights = c["reward_weights"]
    if set(weights) != set(REWARD_NAMES) or any(not math.isfinite(w) or w >= 0. for w in weights.values()):
        raise ValueError("Cornering reward weights must be finite costs")
    for name in ("vx_mae_m_s", "yaw_mae_rad_s", "reach_mae_m"):
        if not math.isfinite(c["evaluation"][name]) or c["evaluation"][name] <= 0.:
            raise ValueError("Cornering diagnostic tolerances must be positive and finite")
    fast = spec["arc_commands"]["fast"]
    if (not 0. < fast["conditional_probability"] <= 1.
            or not 0. < fast["speed_fraction_min"] <= 1.
            or not 0. < fast["lateral_fraction_min"] <= 1.
            or not 0. < fast["minimum_phase_vx_m_s"] <= max(p["vx_max_m_s"] for p in spec["phases"])):
        raise ValueError("Invalid high-speed arc sampler")


def reachable_stance(height, lean, wheel_y, radius, half_width, lower, upper):
    """Plane support geometry for positive lean toward chassis +y (left).

    r is downward wheel-centre reach along chassis -z. With zero pitch,
    ground contact imposes height = wheel vertical extent + y*sin(lean) + r*cos(lean).
    """
    cosine, sine = lean[:, None].cos(), lean[:, None].sin()
    offset = radius*cosine+half_width*sine.abs()+wheel_y*sine
    low = (offset+lower*cosine).amax(-1)
    high = (offset+upper*cosine).amin(-1)
    target_height = height.clamp(min=low, max=high)
    return target_height, (target_height[:, None]-offset)/cosine


def cornering_statistics(sums):
    result = dict(zip(STAT_NAMES, sums.unbind(-1)))
    policy, physics = (result[name].clamp_min(1.) for name in ("policy_samples", "physics_samples"))
    for name in POLICY_STATS[1:]:
        result[name] = result[name]/policy
    for name in PHYSICS_STATS[1:]:
        result[name] = result[name]/physics
    return result


class CorneringObjectives:
    def __init__(self, spec, lanes, mass, wheel_y, radius, half_width, lower, upper, policy_dt):
        self.settings = spec["cornering"]
        self.limit = spec["arc_commands"]["max_centripetal_m_s2"]
        self.grace = spec["level"]["reset_grace_s"]
        self.dt = policy_dt
        self.bank = "full_bank_m_s2" in self.settings
        self.reference_mode = self.settings.get("reference_mode", "measured") if self.bank else "legacy"
        self.onset_hold_s = float(self.settings.get("onset_hold_s", 0.)) if self.bank else 0.
        self.fixed_height_bank = bool(
            self.settings.get("fixed_height_bank", self.reference_mode == "measured")
        ) if self.bank else False
        self.alpha = -math.expm1(-policy_dt/self.settings["reference_tau_s"])
        self.lanes, self.weight = lanes, mass*GRAVITY
        self.unloaded_force_n = spec["jump"]["force_threshold_n"]
        margin = self.settings["reach_margin_m"]
        self.geometry = wheel_y, radius, half_width, lower+margin, upper-margin
        extremes = mass.new_tensor([-1., 0., 1.])*math.atan(self.limit/GRAVITY)
        _, feasible = reachable_stance(mass.new_full((3,), .305), extremes, *self.geometry)
        if (not wheel_y[0] > wheel_y[1]
                or not ((feasible >= lower+margin-1.e-6) & (feasible <= upper-margin+1.e-6)).all()):
            raise ValueError("Cornering reference exceeds the calibrated wheel reach")
        self.filtered_lateral = torch.zeros_like(mass)
        self.lean = torch.zeros_like(mass)
        self.lean_rate = torch.zeros_like(mass)
        self.lateral = torch.zeros_like(mass)
        self.eligible = torch.zeros_like(lanes)
        self.active = torch.zeros_like(lanes)
        self.held = torch.zeros_like(lanes)
        self.correcting = torch.zeros_like(lanes)
        self.exiting = torch.zeros_like(lanes)
        self.onset_time = torch.zeros_like(mass)
        self.intent_sign = torch.zeros_like(mass)
        self.intent_latched = torch.zeros_like(lanes)
        self.height = torch.zeros_like(mass)
        self.reach = mass.new_zeros((len(lanes), 2))
        self.leg_cost = torch.zeros_like(mass)
        self.load_cost = torch.zeros_like(mass)
        self.interval_sums = mass.new_zeros((len(lanes), len(STAT_NAMES)))
        self.rollout_sums = mass.new_zeros((len(STAT_NAMES),))
        self.roll_error = torch.zeros_like(mass)
        self.rate_error = torch.zeros_like(mass)
        self.height_error = torch.zeros_like(mass)

    def reset(self, ids):
        self.filtered_lateral[ids] = 0.
        self.active[ids] = False
        if self.bank:
            self.lean[ids] = 0.
            self.lean_rate[ids] = 0.
            self.held[ids] = False
            self.onset_time[ids] = 0.
            self.intent_sign[ids] = 0.
            self.intent_latched[ids] = False

    def begin_interval(self, command, height, age, *, speed=None, yaw_rate=None):
        if self.bank:
            self._bank_reference(command, height, age, speed, yaw_rate)
            self.interval_sums.zero_()
            self.load_cost.zero_()
            return
        eligible = self.lanes & (age >= self.grace)
        lateral = (command[:, 0]*command[:, 2]).clamp(-self.limit, self.limit)
        requested = eligible & (lateral.abs() >= self.settings["activation_m_s2"])
        self.filtered_lateral.lerp_(torch.where(requested, lateral, 0.), self.alpha)
        self.active = eligible & (requested | (self.filtered_lateral.abs() >= self.settings["release_m_s2"]))
        self.lean = (self.filtered_lateral/GRAVITY).atan()
        self.height, self.reach = reachable_stance(height, self.lean, *self.geometry)
        self.interval_sums.zero_()
        self.load_cost.zero_()

    def _bank_reference(self, command, height, age, speed, yaw_rate):
        c = self.settings
        intent_raw = command[:, 0]*command[:, 2]
        intent = intent_raw.clamp(-self.limit, self.limit)
        # Quasi-steady lateral acceleration estimate (logged across modes;
        # drives the reference directly only in V33/V34 "measured" mode).
        lateral = (speed*yaw_rate).clamp(-self.limit, self.limit)
        self.eligible = self.lanes & (age >= self.grace)
        if self.reference_mode == "command_deadzone":
            # Deadzone + brief-tap onset hold on commanded lateral acceleration:
            # keeps small A/D heading trims (|vx*wz| < activation) and brief
            # <= onset_hold_s taps upright, then smoothly ramps to full V28
            # quasi-static inward lean atan(a_lat/g) by full_bank_m_s2.
            mag = intent.abs()
            sgn = intent.sign()
            threshold = torch.where(self.intent_latched, c["release_m_s2"], c["activation_m_s2"])
            above = self.eligible & (mag >= threshold)
            same_dir = above & ((self.intent_sign == 0.) | (sgn == self.intent_sign))
            self.onset_time = torch.where(
                same_dir, (self.onset_time+self.dt).clamp_max(1.),
                torch.where(above, torch.full_like(self.onset_time, self.dt), 0.))
            self.intent_sign = torch.where(above, sgn, 0.)
            held = above & (self.onset_time+1.e-6 >= self.onset_hold_s)
            self.intent_latched = held
            self.held = held
            u = ((mag-c["release_m_s2"])/(c["full_bank_m_s2"]-c["release_m_s2"])).clamp(0., 1.)
            target = intent*u.square()*(3.-2.*u)
            self.filtered_lateral.lerp_(torch.where(held, target, 0.), self.alpha)
            self.active = self.eligible & (held | (self.filtered_lateral.abs() >= c["release_m_s2"]))
        else:
            # V33/V34 measured-lateral banking path. Never reward banking into a
            # turn that has not started or is going the other way.
            threshold = torch.where(self.active, c["release_m_s2"], c["activation_m_s2"])
            self.active = (self.eligible & (intent_raw.abs() >= c["activation_m_s2"])
                           & (lateral*intent_raw.sign() >= threshold))
            self.held = self.active
            u = ((lateral.abs()-c["release_m_s2"])/(c["full_bank_m_s2"]-c["release_m_s2"])).clamp(0., 1.)
            target = lateral*u.square()*(3.-2.*u)
            self.filtered_lateral.lerp_(torch.where(self.active, target, 0.), self.alpha)
        cap = math.radians(c["max_bank_deg"])
        previous = self.lean
        if self.fixed_height_bank:
            # Limit bank at fixed operator height. Conservative bounds follow from
            # sin(a)<=a and 1-cos(a)<=a^2/2 for both sides of reachable_stance.
            y, r, width, lower, upper = self.geometry
            space = torch.minimum(height[:, None]-r-lower, r+upper-height[:, None]).clamp_min(0.)
            bound = (space/(y.abs()+width+.5*(r+upper)*cap)).amin(-1).clamp_max(cap)
            lean = (self.filtered_lateral/GRAVITY).atan().clamp(-bound, bound)
            self.lean = torch.where(self.eligible, lean, 0.)
            self.height = height.clone()
            _, self.reach = reachable_stance(height, self.lean, *self.geometry)
        else:
            lean = (self.filtered_lateral/GRAVITY).atan().clamp(-cap, cap)
            self.lean = torch.where(self.eligible, lean, 0.)
            adj_height, self.reach = reachable_stance(height, self.lean, *self.geometry)
            self.height = torch.where(self.eligible, adj_height, height)
        self.lean_rate = torch.where(self.eligible, (self.lean-previous)/self.dt, 0.)
        self.lateral = lateral
        if self.reference_mode == "command_deadzone":
            self.correcting = self.eligible & ~self.active & (intent_raw.abs() > 0.)
            self.exiting = self.eligible & ~self.held & (self.lean.abs() > .003)
        else:
            self.correcting = self.eligible & (intent_raw.abs() < c["activation_m_s2"]) & (intent_raw.abs() > 0.)
            self.exiting = self.eligible & ~self.active & (self.lean.abs() > .003)

    def motion_terms(self, height, gravity, omega):
        # Differentiate atan2(g_y,-g_z). Pure world yaw must not look like
        # roll damping demand on a pitched chassis.
        gx, gy, gz = gravity.unbind(-1)
        wx, wy, wz = omega.unbind(-1)
        rate = -wx+gx*(gy*wy+gz*wz)/(gy.square()+gz.square()).clamp_min(.2)
        self.rate_error = rate-self.lean_rate
        self.height_error = height-self.height
        roll = ((self.roll_error.abs()-.006).clamp_min(0.)/.035).square().clamp_max(9.)
        damping = ((self.rate_error.abs()-.035).clamp_min(0.)/.32).square().clamp_max(6.)
        return dict(motion_roll=self.eligible*roll, motion_roll_rate=self.eligible*damping,
                    arc_height=self.eligible*((self.height_error/.03).square().clamp_max(12.)))

    def motion_log(self, logs):
        bank = self.held if self.reference_mode == "command_deadzone" else self.active
        for name, mask in (("correction", self.correcting), ("bank", bank),
                           ("return", self.exiting), ("level", self.eligible & ~bank & ~self.exiting)):
            prefix = f"Arc/{name}/"
            logs[prefix+"envs"] = mask.sum().float()
            for key, value in (("lean_deg", self.lean.rad2deg()), ("roll_error_deg", self.roll_error.rad2deg()),
                               ("rate_error_rad_s", self.rate_error), ("height_error_m", self.height_error),
                               ("lateral_m_s2", self.lateral)):
                logs[prefix+key+"_abs_sum"] = (value.abs()*mask).sum()

    def observe_support(self, force_z, enabled):
        valid = self.active & enabled & torch.isfinite(force_z).all(-1)
        minimum_force = torch.where(valid, force_z.amin(-1).clamp_min(0.), 0.)
        load_bw = minimum_force/self.weight
        floor = self.settings["minimum_wheel_load_bw"]
        self.load_cost += (1.-load_bw/floor).clamp_min(0.).square()*valid
        self.interval_sums[:, len(POLICY_STATS):] += torch.stack(
            (valid.float(), load_bw, (valid & (minimum_force <= self.unloaded_force_n)).float()), -1)

    def observe_pose(self, gravity, reach, command, height, vx, yaw_rate):
        # atan2(g_y,-g_z) is positive when the chassis leans left.
        actual_lean = torch.atan2(gravity[:, 1], -gravity[:, 2])
        self.roll_error = actual_lean-self.lean
        delta = reach[:, 0]-reach[:, 1]
        target = self.reach[:, 0]-self.reach[:, 1]
        error = (delta-target).abs()
        xsq = (error/self.settings["reach_scale_m"]).square()
        self.leg_cost = torch.where(self.eligible if self.bank else self.active, xsq/(1.+xsq), 0.)
        samples = torch.stack((self.active.float(), torch.rad2deg(self.lean), torch.rad2deg(actual_lean),
            torch.rad2deg(self.roll_error.abs()), delta, target, error, (self.height-height).abs(),
            (vx-command[:, 0]).abs(), (yaw_rate-command[:, 2]).abs(), yaw_rate), -1)
        self.interval_sums[:, :len(POLICY_STATS)] = torch.where(self.active[:, None], samples, 0.)

    def reward_terms(self, decimation):
        return dict(zip(REWARD_NAMES, (self.leg_cost, self.load_cost/decimation)))

    def record(self, valid):
        self.rollout_sums += torch.where(valid[:, None], self.interval_sums, 0.).sum(0)

    def take_metrics(self):
        totals = self.rollout_sums.clone()
        self.rollout_sums.zero_()
        return {"Port/cornering/"+name: value for name, value in cornering_statistics(totals).items()}


def replace_level_terms(terms, corner, gravity, command, cfg, level):
    """Keep the inherited roll penalties centered on the bank reference."""
    from wheelleg.rewards.terrain import deadband_square

    error_y = gravity[:, 1]*corner.lean.cos()+gravity[:, 2]*corner.lean.sin()
    speed = command[:, 0].square()
    scale = cfg.orientation_x_A*torch.exp(-speed/cfg.orientation_x_sigma)+cfg.orientation_x_bias
    values = dict(
        level_roll=deadband_square(torch.rad2deg(corner.roll_error), level["roll_deadband_deg"],
                                   level["roll_scale_deg"], level["clamp"]),
        flat_orientation_x=(cfg.orientation_x_square_sigma*error_y).square(),
        flat_orientation_x_v=(scale*error_y).square(),
        flat_orientation_x_exp=torch.exp(-error_y.square()/cfg.orientation_x_exp_sigma),
    )
    for name, value in values.items():
        mask = corner.eligible if corner.bank else corner.active
        terms[name] = torch.where(mask, value, terms[name])
