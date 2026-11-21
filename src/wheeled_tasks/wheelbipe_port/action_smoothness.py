"""Training-only eligibility and observation pairs for steady action smoothness."""
from __future__ import annotations

import math

import torch


FLAT_TRANSLATION_TASKS = ("stand", "forward", "reverse")
RECOVERY_TASKS = (*FLAT_TRANSLATION_TASKS, "height", "turn", "dash", "spin")
RECOVERY_BUCKETS = ("low_stance", "slow_reverse", "arc", "height", "other")
FRAME_SIZE = 35
HISTORY_LENGTH = 5
WHEEL_ACTIONS = slice(4, 6)


def validate_settings(settings, policy_hz):
    positive = ("settle_s", "standstill_max_command_m_s", "temporal_max_command_m_s",
                "max_command_yaw_rad_s", "standstill_max_speed_m_s", "max_body_vertical_m_s",
                "max_body_yaw_rad_s", "max_tilt_deg", "min_wheel_force_n",
                "pitch_rate_amplitude_rad_s", "leg_common_amplitude_rad_s")
    cruise_keys = ("min_command_m_s", "min_actual_speed_m_s", "max_lateral_command_m_s",
                   "velocity_filter_tau_s", "max_acceleration_m_s2", "max_velocity_residual_m_s",
                   "tracking_error_floor_m_s", "tracking_error_fraction")
    cruise = settings["cruise"]
    weights = ("spatial_weight", "temporal_weight")
    if (any(not math.isfinite(settings[k]) or settings[k] <= 0 for k in positive)
            or any(not math.isfinite(cruise[k]) or cruise[k] <= 0 for k in cruise_keys)):
        raise ValueError("CAPS eligibility and perturbation scales must be positive and finite")
    if any(not math.isfinite(settings[k]) or settings[k] < 0 for k in weights):
        raise ValueError("CAPS loss weights must be finite and nonnegative")
    lower, upper = settings["perturbation_band_hz"]
    tolerance = settings["command_tolerance"]
    sample_count = settings["max_samples_per_batch"]
    if (not 0 < lower < upper < policy_hz/2
            or settings["temporal_max_command_m_s"] > settings["standstill_max_command_m_s"]
            or cruise["min_actual_speed_m_s"] <= settings["standstill_max_speed_m_s"]
            or cruise["min_command_m_s"] <= settings["temporal_max_command_m_s"]
            or not 0 < settings["max_tilt_deg"] < 90
            or len(tolerance) != 4 or any(not math.isfinite(v) or v <= 0 for v in tolerance)
            or type(sample_count) is not int or sample_count < 1):
        raise ValueError("Invalid CAPS band, command thresholds, or sample budget")
    if (recovery := settings.get("recovery")) is not None:
        values = (recovery["support_memory_s"], recovery["low_stance_height_m"],
                  recovery["slow_reverse_max_m_s"], recovery["min_arc_yaw_rad_s"],
                  recovery["height_motion_max_rate_m_s"], recovery["tracking_error_floor_m_s"],
                  recovery["tracking_error_fraction"])
        if (any(not math.isfinite(value) or value <= 0. for value in values)
                or sample_count < len(RECOVERY_BUCKETS)):
            raise ValueError("Invalid command-conditioned CAPS coverage")


class SteadyMotionGate:
    """Identify settled standstill and straight travel at the policy clock."""

    def __init__(self, settings, flat_lanes, policy_dt):
        self.settings = settings
        self.flat_lanes = flat_lanes
        self.policy_dt = policy_dt
        self.settle_steps = math.ceil(settings["settle_s"]/policy_dt-1.e-9)
        self.upright_limit = math.cos(math.radians(settings["max_tilt_deg"]))
        self.velocity_blend = -math.expm1(-policy_dt/settings["cruise"]["velocity_filter_tau_s"])
        self.anchor = torch.zeros((len(flat_lanes), 4), device=flat_lanes.device)
        self.tolerance = self.anchor.new_tensor(settings["command_tolerance"])
        self.velocity_stage = torch.zeros_like(self.anchor[:, :2])
        self.filtered_velocity = torch.zeros_like(self.velocity_stage)
        self.velocity_ready = torch.zeros_like(flat_lanes)
        self.mode = torch.zeros_like(flat_lanes, dtype=torch.long)
        self.quiet_steps = torch.zeros_like(self.mode)

    def reset(self, dones):
        self.velocity_ready.masked_fill_(dones, False)
        self.mode.masked_fill_(dones, 0)
        self.quiet_steps.masked_fill_(dones, 0)

    def sample(self, command, height, planar_velocity, vertical_velocity, yaw_rate, gravity_z, wheel_force_z):
        """Return spatial, temporal, and cruising-spatial eligibility per lane."""
        s, c = self.settings, self.settings["cruise"]
        reference = torch.cat((command, height[:, None]), dim=1)
        command_xy = command[:, :2]
        commanded_speed = command_xy.norm(dim=1)
        grounded = (self.flat_lanes
                    & (command[:, 2].abs() <= s["max_command_yaw_rad_s"])
                    & (vertical_velocity.abs() <= s["max_body_vertical_m_s"])
                    & (yaw_rate.abs() <= s["max_body_yaw_rad_s"])
                    & (-gravity_z >= self.upright_limit)
                    & (wheel_force_z >= s["min_wheel_force_n"]).all(dim=1)
                    & torch.isfinite(height))
        stationary = (grounded
                      & (commanded_speed <= s["standstill_max_command_m_s"])
                      & (planar_velocity.norm(dim=1) <= s["standstill_max_speed_m_s"]))

        # Two low-pass stages attenuate the 10–12 Hz component before
        # differentiating speed for eligibility. The actor observes its usual history.
        ready = self.velocity_ready[:, None]
        previous = self.filtered_velocity
        self.velocity_stage.copy_(torch.where(ready,
            torch.lerp(self.velocity_stage, planar_velocity, self.velocity_blend), planar_velocity))
        filtered = torch.where(ready,
            torch.lerp(previous, self.velocity_stage, self.velocity_blend), planar_velocity)
        accel = (filtered-previous).norm(dim=1)/self.policy_dt
        forward_command = command[:, 0]
        forward_speed = filtered[:, 0]*forward_command.sign()
        max_error = c["tracking_error_floor_m_s"]+c["tracking_error_fraction"]*forward_command.abs()
        cruising = (grounded
                    & (forward_command.abs() >= c["min_command_m_s"])
                    & (command[:, 1].abs() <= c["max_lateral_command_m_s"])
                    & (forward_speed >= c["min_actual_speed_m_s"])
                    & (planar_velocity[:, 0]*forward_command > 0.)
                    & ((filtered-command_xy).norm(dim=1) <= max_error)
                    & ((planar_velocity-filtered).norm(dim=1) <= c["max_velocity_residual_m_s"])
                    & ((accel <= c["max_acceleration_m_s2"]) | ~self.velocity_ready))
        self.filtered_velocity.copy_(filtered)
        self.velocity_ready.fill_(True)

        mode = torch.where(cruising, 2, stationary.long())
        same = ((mode != 0) & (mode == self.mode)
                & ((reference-self.anchor).abs() <= self.tolerance).all(dim=1))
        self.anchor.copy_(torch.where(same[:, None], self.anchor, reference))
        self.quiet_steps.copy_(torch.where(same, self.quiet_steps+1, 0))
        self.mode.copy_(mode)
        settled = self.quiet_steps >= self.settle_steps
        temporal = settled & (mode == 1) & (commanded_speed <= s["temporal_max_command_m_s"])
        return torch.stack((settled, temporal, settled & (mode == 2)), dim=1)


class ObservationPerturbation:
    """Probe pitch gyro and same-side hip/knee velocity in the five-frame ABI."""

    def __init__(self, settings, policy_dt, device):
        self.history_time_s = -torch.arange(HISTORY_LENGTH, device=device)*policy_dt
        self.band_hz = settings["perturbation_band_hz"]
        self.scales = torch.zeros((3, FRAME_SIZE), device=device)
        # V14 actor scaling is 0.5 for gyro and 0.1 for joint velocity.
        self.scales[0, 5] = .5*settings["pitch_rate_amplitude_rad_s"]
        self.scales[1, [16, 18]] = .1*settings["leg_common_amplitude_rad_s"]
        self.scales[2, [17, 19]] = .1*settings["leg_common_amplitude_rad_s"]

    def __call__(self, obs):
        lower, upper = self.band_hz
        frequency = lower+(upper-lower)*torch.rand((len(obs), 1, 1), device=obs.device)
        phase = 2*math.pi*torch.rand((len(obs), 1, 3), device=obs.device)
        wave = torch.sin(phase+2*math.pi*frequency*self.history_time_s[None, :, None])
        return obs+(wave@self.scales).flatten(1)


class GroundedRecoveryGate:
    """Sample settled, tracked commands without smoothing acceleration or braking."""

    def __init__(self, settings, lanes, height_lanes, policy_dt):
        self.settings = settings
        self.lanes = lanes
        self.height_lanes = height_lanes
        self.anchor = torch.zeros((len(lanes), 4), device=lanes.device)
        self.tolerance = self.anchor.new_tensor(settings["command_tolerance"])
        self.previous_height = torch.zeros(len(lanes), device=lanes.device)
        self.height_step_limit = settings["recovery"]["height_motion_max_rate_m_s"]*policy_dt
        self.settle_steps = math.ceil(settings["settle_s"]/policy_dt)
        self.support_steps = math.ceil(settings["recovery"]["support_memory_s"]/policy_dt)
        self.support_ticks_left = torch.zeros_like(lanes, dtype=torch.int32)
        self.temporal_upright = math.cos(math.radians(settings["max_tilt_deg"]))
        self.filtered_twist = torch.zeros_like(self.anchor[:, :3])
        self.twist_ready = torch.zeros_like(lanes)
        self.twist_blend = -math.expm1(-policy_dt/settings["cruise"]["velocity_filter_tau_s"])
        self.tracking_ticks = torch.zeros_like(self.support_ticks_left)

    def reset(self, dones):
        self.support_ticks_left.masked_fill_(dones, 0)
        self.twist_ready.masked_fill_(dones, False)
        self.tracking_ticks.masked_fill_(dones, 0)

    def sample(self, command, height, planar_velocity, vertical_velocity, yaw_rate, gravity_z, wheel_force_z):
        s = self.settings
        r = s["recovery"]
        reference = torch.cat((command, height[:, None]), dim=1)
        inside = (reference-self.anchor).abs() <= self.tolerance
        gentle_height = self.height_lanes & ((height-self.previous_height).abs() <= self.height_step_limit)
        stable = self.twist_ready & inside[:, :3].all(-1) & (inside[:, 3] | gentle_height)
        self.previous_height.copy_(height)
        self.anchor.copy_(torch.where(stable[:, None], self.anchor, reference))
        supported = (wheel_force_z >= s["min_wheel_force_n"]).all(-1)
        self.support_ticks_left.copy_(torch.where(supported, self.support_steps, (self.support_ticks_left-1).clamp_min(0)))
        speed = command[:, :2].norm(dim=-1)
        at_rest = speed <= s["temporal_max_command_m_s"]
        twist = torch.cat((planar_velocity, yaw_rate[:, None]), dim=-1)
        finite = torch.isfinite(twist).all(-1)
        filtered = torch.where(self.twist_ready[:, None], torch.lerp(self.filtered_twist, twist, self.twist_blend), twist)
        self.filtered_twist.copy_(filtered)
        self.twist_ready.copy_(finite)
        velocity = filtered[:, :2]
        speed_error = (velocity-command[:, :2]).norm(dim=-1)
        tolerance = torch.minimum((r["tracking_error_fraction"]*speed).clamp_min(r["tracking_error_floor_m_s"]),
                                  .5*speed)
        tracked_xy = torch.where(at_rest, velocity.norm(dim=-1) <= s["standstill_max_speed_m_s"],
                                 speed_error <= tolerance)
        yaw_target = command[:, 2].abs()
        yaw_tolerance = (r["tracking_error_fraction"]*yaw_target).clamp_min(s["max_body_yaw_rad_s"])
        yaw_tolerance = torch.where(yaw_target > s["max_command_yaw_rad_s"],
                                    torch.minimum(yaw_tolerance, .5*yaw_target), yaw_tolerance)
        tracked = (self.lanes & finite & tracked_xy & ((filtered[:, 2]-command[:, 2]).abs() <= yaw_tolerance)
                   & (self.support_ticks_left > 0) & (-gravity_z >= .5) & torch.isfinite(reference).all(-1))
        count = torch.where(stable, self.tracking_ticks+1, 1).clamp_max(self.settle_steps+1)
        self.tracking_ticks.copy_(torch.where(tracked, count, 0))
        spatial = self.tracking_ticks > self.settle_steps
        temporal = (spatial & at_rest & (command[:, 2].abs() <= self.tolerance[2]) & ~self.height_lanes
                    & supported & (-gravity_z >= self.temporal_upright)
                    & (planar_velocity.norm(dim=-1) <= s["standstill_max_speed_m_s"])
                    & (vertical_velocity.abs() <= s["max_body_vertical_m_s"])
                    & (yaw_rate.abs() <= s["max_body_yaw_rad_s"]))
        cruising = spatial & ~at_rest
        turning = command[:, 2].abs() >= r["min_arc_yaw_rad_s"]
        heights = spatial & self.height_lanes
        steady = spatial & ~heights
        low = steady & ~turning & (speed <= s["temporal_max_command_m_s"]) & (height <= r["low_stance_height_m"])
        reverse = steady & ~turning & (command[:, 0] < -s["temporal_max_command_m_s"]) & (
            command[:, 0] >= -r["slow_reverse_max_m_s"])
        arc = steady & turning & (command[:, 0].abs() >= s["cruise"]["min_command_m_s"])
        remaining = steady & ~(low | reverse | arc)
        return torch.stack((spatial, temporal, cruising, low, reverse, arc, heights, remaining), dim=-1)


def temporal_indices(mask, dones):
    """Return current-row indices whose predecessor is quiet and in the same episode."""
    pairs = mask[1:] & mask[:-1] & ~dones[:-1].reshape_as(mask[:-1]).bool()
    return pairs.flatten().nonzero().flatten()+mask.shape[1]
