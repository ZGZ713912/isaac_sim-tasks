"""Early lowering, low stance and signed travel on the flat plant."""
from __future__ import annotations

from bisect import bisect_right
import math

import torch

from .diagnostics import grouped_sum


LOW_STANCE_TASK = "low_stance"
LOW_STANCE_REWARDS = ("low_stance_height_error", "low_stance_support_deficit")
MODES = ("lower", "hold", "forward", "reverse")
LOWER, HOLD, FORWARD, REVERSE = range(len(MODES))


def validate_low_stance(spec, settings):
    levels = settings["levels"]
    updates = [row["start_update"] for row in levels]
    heights = [row["height_m"] for row in levels]
    standing = spec["basic_motion"]["standing_height_m"]
    reset_lengths = [settings["standing_reset_leg_lengths_m"]]+[row["reset_leg_lengths_m"] for row in levels]
    level_floor = max(phase["height_range_m"][0] for phase in spec["phases"])
    if (not levels or updates[0] != 0
            or any(type(update) is not int for update in updates)
            or any(a >= b for a, b in zip(updates, updates[1:]))
            or not updates[-1] < settings["drive_start_update"] < spec["total_updates"]
            or not standing > heights[0] >= heights[-1] >= level_floor
            or any(a <= b for a, b in zip(heights, heights[1:]))
            or any(len(pair) != 2 or not all(0. < length < height for length in pair)
                   for height, pair in zip((standing, *heights), reset_lengths, strict=True))):
        raise ValueError("Low stance requires descending, reachable stages before signed travel")
    scales = ("lower_start_s", "lower_rate_m_s", "drive_stand_seconds", "drive_acceleration_m_s2",
              "height_error_scale_m", "settled_height_error_m", "minimum_wheel_load_n")
    speeds = settings["drive_speeds_m_s"]
    if (not all(0. < settings[name] < math.inf for name in scales)
            or not speeds or not all(0. < speed <= .5 for speed in speeds)):
        raise ValueError("Low stance requires finite ramp, support and low-speed settings")
    weights = settings["reward_weights"]
    if set(weights) != set(LOW_STANCE_REWARDS) or not all(-math.inf < w < 0. for w in weights.values()):
        raise ValueError("Low stance requires separate finite height and support costs")


class LowStanceCourse:
    """Commands and reset poses depend on PPO progress, lane and episode time."""

    def __init__(self, schedule, settings):
        self.settings = settings
        levels = settings["levels"]
        self.starts = tuple(level["start_update"] for level in levels)
        self.heights_m = tuple(level["height_m"] for level in levels)
        self.standing_height_m = schedule.basic["standing_height_m"]
        self.lanes = schedule.mask(LOW_STANCE_TASK)
        self.ids = self.lanes.nonzero().flatten()
        self.rank = schedule.lane_rank
        self.level = torch.zeros_like(schedule.role)
        self.mode = torch.zeros_like(schedule.role)
        self.reset_pose = torch.zeros_like(schedule.role)
        self.goal_height = torch.zeros_like(schedule.height)
        self.drive_velocity = torch.zeros_like(schedule.height)
        self.reset_heights = schedule.height.new_tensor((*self.heights_m, self.standing_height_m))
        self.reset_leg_lengths = schedule.height.new_tensor(
            [level["reset_leg_lengths_m"] for level in levels]+[settings["standing_reset_leg_lengths_m"]])
        self.drive_speeds = schedule.height.new_tensor(settings["drive_speeds_m_s"])

    def level_for_update(self, update):
        return bisect_right(self.starts, update)-1

    def reset(self, ids, update, applied_height):
        ids = ids[self.lanes[ids]]
        rank = self.rank[ids]
        stage = self.level_for_update(update)
        cohort = (rank//len(MODES)) % 8
        # Six of eight cohorts use the newest height; retain earlier depths.
        level = torch.where(cohort == 0, 0, torch.where(cohort == 1, max(stage-1, 0), stage))
        mode = rank % len(MODES)
        if update < self.settings["drive_start_update"]:
            mode = mode % (HOLD+1)
        self.level[ids] = level
        self.mode[ids] = mode
        self.reset_pose[ids] = torch.where(mode == LOWER, len(self.heights_m), level)
        self.goal_height[ids] = self.reset_heights[level]
        applied_height[ids] = self.reset_heights[self.reset_pose[ids]]
        speed = self.drive_speeds[(rank//(8*len(MODES))) % len(self.drive_speeds)]
        self.drive_velocity[ids] = torch.where(mode == FORWARD, speed, torch.where(mode == REVERSE, -speed, 0.))

    def targets(self, age):
        stand = (self.mode == LOWER) & (age < self.settings["lower_start_s"])
        height = torch.where(stand, self.standing_height_m, self.goal_height)
        elapsed = (age-self.settings["drive_stand_seconds"]).clamp_min(0.)
        speed = torch.minimum(self.drive_velocity.abs(), elapsed*self.settings["drive_acceleration_m_s2"])
        return height, speed*self.drive_velocity.sign()

    def tracked_height(self, height, height_cmd):
        return (self.lanes & ((height_cmd-self.goal_height).abs() <= .002)
                & ((height-height_cmd).abs() <= self.settings["settled_height_error_m"]))


class LowStanceObjectives:
    """Independent height and load objectives with feedback-period force averaging."""

    def __init__(self, course, feedback_steps):
        self.course = course
        self.feedback_steps = feedback_steps
        self.force_sum = course.goal_height.new_zeros((len(course.lanes), 2))
        self.sums = course.goal_height.new_zeros((len(MODES)*len(course.heights_m), 8))

    def begin_interval(self):
        self.force_sum.zero_()

    def observe_support(self, force_z, enabled):
        self.force_sum.add_(torch.where(enabled[:, None], force_z.clamp_min(0.), 0.))

    def reward_terms(self, terms, ready, height, height_cmd):
        settings = self.course.settings
        eligible = ready & self.course.lanes & (height_cmd < self.course.standing_height_m-1.e-4)
        height_error = (height-height_cmd)/settings["height_error_scale_m"]
        weak_load = self.force_sum.amin(-1)/self.feedback_steps
        deficit = (1.-weak_load/settings["minimum_wheel_load_n"]).clamp_min(0.)
        for name in ("track_height_exp_tight", "track_height_square"):
            terms[name] = torch.where(eligible, 0., terms[name])
        terms["low_stance_height_error"] = torch.where(eligible, (1.+height_error.square()).sqrt()-1., 0.)
        terms["low_stance_support_deficit"] = torch.where(eligible, deficit.square(), 0.)

    def record(self, valid, height, height_cmd, vx, vx_cmd, roll, drift):
        course = self.course
        ids = course.ids
        settled_height = (height_cmd[ids]-course.goal_height[ids]).abs() <= .002
        settled_speed = (vx_cmd[ids]-course.drive_velocity[ids]).abs() <= .005
        sampled = valid[ids] & settled_height & settled_speed
        error = (height[ids]-height_cmd[ids]).abs()
        weak_load = self.force_sum[ids].amin(-1)/self.feedback_steps
        rows = torch.stack((sampled.float(), height[ids], error, (error <= .01).float(),
            (vx[ids]-vx_cmd[ids]).abs(), roll[ids].abs(), drift[ids], weak_load), dim=-1)
        groups = course.level[ids]*len(MODES)+course.mode[ids]
        self.sums.add_(grouped_sum(groups, torch.where(sampled[:, None], rows, 0.), len(self.sums)))

    def take_metrics(self):
        names = ("height_mean_m", "height_mae_m", "within_1cm_fraction", "vx_mae_m_s",
                 "roll_abs_mean_deg", "position_drift_mean_m", "weaker_wheel_load_mean_n")
        totals = self.sums.cpu().tolist()
        self.sums.zero_()
        metrics = {}
        for level, height in enumerate(self.course.heights_m):
            for mode, name in enumerate(MODES):
                count, *values = totals[level*len(MODES)+mode]
                prefix = f"LowStance/{100*height:g}cm/{name}/"
                metrics[prefix+"settled_policy_samples"] = count
                if count:
                    metrics.update({prefix+metric: value/count for metric, value in zip(names, values, strict=True)})
        return metrics
