"""Actuator high-speed torque envelopes, action/motor delays, and wheel-ground dynamics."""
from __future__ import annotations

import math
import torch

from .plant_config import (
    COUPLED_SCHEMAS,
    MAX_ACTUATION_TICKS,
    MAX_POLICY_ACTION_TICKS,
    MAX_WHEEL_GROUND_DELAY_TICKS,
    V28_COUPLED_SCHEMA,
    V29_COUPLED_SCHEMA,
    _validate_leg_high_speed_envelope,
)
from .randomization import sample

class LegHighSpeedEnvelope:
    """Empirical DM8009 motoring torque-speed envelope (post-lag); braking retains full cap."""

    def __init__(self, spec, count, device, amplitude):
        cfg = spec["leg_high_speed_envelope"]
        self.cfg = cfg
        self.peak_torque_nm = float(cfg["peak_torque_nm"])
        self.braking_retains_full_cap = bool(cfg.get("braking_retains_full_cap", True))
        self.apply_stage = cfg.get("apply_stage", "post_lag")
        self.w_min = float(cfg.get("zero_torque_speed_min_rad_s", 15.0))
        t0_row = cfg["zero_load_torque_nm"]
        kv_row = cfg["slope_nm_per_rad_s"]
        # Shared per-env motor characteristic across all 4 identical DM8009 axes.
        self.zero_load_torque_nm = sample((count, 1), t0_row["nominal"], *t0_row["range"], amplitude, device)
        self.slope_nm_per_rad_s = sample((count, 1), kv_row["nominal"], *kv_row["range"], amplitude, device)
        # Keep zero-torque speed >= w_min for every sampled environment.
        max_slope = (self.zero_load_torque_nm / self.w_min).clamp_min(0.)
        self.slope_nm_per_rad_s = torch.minimum(self.slope_nm_per_rad_s, max_slope)

    def apply(self, torque, velocity):
        """Limit motoring torque (torque * velocity > 0) to clamp(T0 - kv * |w|, 0, T_peak)."""
        cap = (self.zero_load_torque_nm - self.slope_nm_per_rad_s * velocity.abs()).clamp(0., self.peak_torque_nm)
        motoring = (torque * velocity) > 0.
        limited = torque.sign() * torch.minimum(torque.abs(), cap)
        if self.braking_retains_full_cap:
            return torch.where(motoring, limited, torque.clamp(-self.peak_torque_nm, self.peak_torque_nm))
        return limited

    def summary(self):
        stats = lambda x: [float(x.min()), float(x.mean()), float(x.max())]
        w0 = self.zero_load_torque_nm / self.slope_nm_per_rad_s.clamp_min(1.e-6)
        return dict(
            model=self.cfg["model"],
            apply_stage=self.apply_stage,
            peak_torque_nm=self.peak_torque_nm,
            braking_retains_full_cap=self.braking_retains_full_cap,
            zero_load_torque_nm=stats(self.zero_load_torque_nm),
            slope_nm_per_rad_s=stats(self.slope_nm_per_rad_s),
            zero_torque_speed_rad_s=stats(w0),
        )



class PolicyActionDelay:
    """Discrete 200 Hz queueing delay between policy submission and PD target consumption."""

    def __init__(self, spec, count, device, physics_dt, amplitude):
        if abs(physics_dt - spec["physics_dt_s"]) > 1.e-9:
            raise ValueError("PolicyActionDelay requires aligned 200 Hz feedback clock")
        params = spec["leg_feedback"]["real_parameters"]
        row = params["policy_action_delay_ms"]
        self.delay_ms = sample((count, 1), row["nominal"], *row["range"], amplitude, device)
        self.delay_ticks = torch.round(self.delay_ms * 1.e-3 / physics_dt).long().clamp(0, MAX_POLICY_ACTION_TICKS).squeeze(-1)
        self.fraction = None
        if spec.get("schema") == V29_COUPLED_SCHEMA:
            ticks = self.delay_ms * 1.e-3 / physics_dt
            self.delay_ticks = ticks.floor().long().squeeze(-1).clamp_max(MAX_POLICY_ACTION_TICKS-1)
            self.fraction = ticks - self.delay_ticks[:, None]
        self.replaces_policy_frame_age = bool(params.get("policy_action_delay_replaces_frame_age", False))
        self.history_leg = torch.zeros(MAX_POLICY_ACTION_TICKS + 1, count, 4, device=device)
        self.history_wheel = torch.zeros(MAX_POLICY_ACTION_TICKS + 1, count, 2, device=device)
        self.pending = torch.ones(count, dtype=torch.bool, device=device)
        self._env_ids = torch.arange(count, device=device, dtype=torch.long)

    def reset(self, env_ids):
        self.pending[env_ids] = True
        self.history_leg[:, env_ids] = 0.
        self.history_wheel[:, env_ids] = 0.

    def apply(self, leg_actions, wheel_actions):
        replay = getattr(self, "apply_replay", None)
        return self._apply(leg_actions, wheel_actions) if replay is None else replay(leg_actions, wheel_actions)

    def _apply(self, leg_actions, wheel_actions):
        pending = self.pending[None, :, None]
        self.history_leg.copy_(torch.where(pending, leg_actions[None], self.history_leg))
        self.history_wheel.copy_(torch.where(pending, wheel_actions[None], self.history_wheel))
        self.pending.zero_()
        self.history_leg.copy_(torch.cat((leg_actions[None], self.history_leg[:-1])))
        self.history_wheel.copy_(torch.cat((wheel_actions[None], self.history_wheel[:-1])))
        legs = self.history_leg[self.delay_ticks, self._env_ids]
        wheels = self.history_wheel[self.delay_ticks, self._env_ids]
        if self.fraction is not None:
            older = self.delay_ticks + 1
            legs = torch.lerp(legs, self.history_leg[older, self._env_ids], self.fraction)
            wheels = torch.lerp(wheels, self.history_wheel[older, self._env_ids], self.fraction)
        return legs, wheels

    def summary(self):
        stats = lambda x: [float(x.min()), float(x.mean()), float(x.max())]
        return dict(
            delay_ms=stats(self.delay_ms),
            delay_ticks=stats(self.delay_ticks.float() if self.fraction is None
                              else self.delay_ticks + self.fraction[:, 0]),
            replaces_policy_frame_age=self.replaces_policy_frame_age,
        )


class DelayedMotor:
    """Exact first-order response to delayed, held inputs, averaged over one PD tick."""

    def __init__(self, ticks, tau_ms, dt):
        # The delayed command changes once inside the interval. Integrate the
        # older and newer constant inputs separately, including fractional ticks.
        self.index = ticks.floor().long().clamp_max(int(MAX_ACTUATION_TICKS)-1)
        self.env = torch.arange(len(ticks), device=ticks.device)[:, None]
        self.axis = torch.arange(ticks.shape[1], device=ticks.device)[None, :]
        self.f = ticks - self.index
        self.tau = tau_ms * .001 / dt
        self.old_decay = torch.exp(-self.f / self.tau)
        self.new_decay = torch.exp(-(1. - self.f) / self.tau)
        self.state = torch.zeros_like(ticks)

    def mean(self, history):
        older = history[self.index+1, self.env, self.axis]
        newer = history[self.index, self.env, self.axis]
        mid = older + self.old_decay * (self.state - older)
        end = newer + self.new_decay * (mid - newer)
        # Integral of y = u - tau * dy/dt.
        result = torch.lerp(newer, older, self.f) + self.tau * (self.state - end)
        self.state.copy_(end)
        return result


class WheelGroundDynamics:
    """Loaded ground wheel actuation lag and backlash/stiction deadband on L/R wheel torque."""

    def __init__(self, spec, count, device, physics_dt, amplitude):
        if abs(physics_dt - spec["physics_dt_s"]) > 1.e-9:
            raise ValueError("WheelGroundDynamics requires aligned 200 Hz feedback clock")
        cfg = spec["wheel_ground_dynamics"]
        d_row = cfg["extra_actuation_delay_ms"]
        b_row = cfg["torque_deadband_nm"]
        self.shared_bus_delay = bool(cfg.get("shared_bus_delay", False))
        self.per_wheel_delay_jitter_ms = float(cfg.get("per_wheel_delay_jitter_ms", 0.0))

        def draw_wheel_timing(row):
            if not self.shared_bus_delay:
                return sample((count, 2), row["nominal"], *row["range"], amplitude, device)
            bus = sample((count, 1), row["nominal"], *row["range"], amplitude, device)
            if self.per_wheel_delay_jitter_ms > 0.0:
                jitter = (
                    amplitude * self.per_wheel_delay_jitter_ms
                    * torch.empty((count, 2), device=device).uniform_(-1.0, 1.0)
                )
                return (bus + jitter).clamp(float(row["range"][0]), float(row["range"][1]))
            return bus.expand(count, 2).clone()

        self.delay_ms = draw_wheel_timing(d_row)
        self.deadband_nm = sample((count, 2), b_row["nominal"], *b_row["range"], amplitude, device)
        self.delay_ticks = (self.delay_ms * 1.e-3 / physics_dt).clamp(0., float(MAX_WHEEL_GROUND_DELAY_TICKS))
        self.history = torch.zeros(MAX_WHEEL_GROUND_DELAY_TICKS + 2, count, 2, device=device)
        self._env_ids = torch.arange(count, device=device, dtype=torch.long)[:, None]
        self._axis_ids = torch.arange(2, device=device, dtype=torch.long)[None, :]

        self.motor = None
        if spec.get("schema") == V29_COUPLED_SCHEMA:
            self.tau_ms = sample((count, 2), cfg["torque_time_constant_ms"]["nominal"],
                                 *cfg["torque_time_constant_ms"]["range"], amplitude, device)
            self.age_ms = draw_wheel_timing(cfg["feedback_age_ms"])
            self.age_ticks = self.age_ms * .001 / physics_dt
            self.motor = DelayedMotor(self.delay_ticks, self.tau_ms, physics_dt)
            self.previous = torch.zeros_like(self.delay_ms)
            self.pending = torch.ones(count, device=device, dtype=torch.bool)

    def feedback(self, velocity, *, commit):
        if self.motor is None:
            return velocity
        measured = torch.where(self.pending[:, None], velocity,
                               torch.lerp(velocity, self.previous, self.age_ticks))
        if commit:
            self.previous.copy_(velocity)
            self.pending.zero_()
        return measured

    def reset(self, env_ids):
        self.history[:, env_ids] = 0.
        if self.motor is not None:
            self.motor.state[env_ids] = 0.
            self.pending[env_ids] = True

    def apply(self, torque):
        self.history = torch.cat((torque[None], self.history[:-1]))
        if self.motor is not None:
            applied = self.motor.mean(self.history)
            return applied.sign() * (applied.abs() - self.deadband_nm).clamp_min(0.)
        idx0 = self.delay_ticks.floor().long().clamp(0, MAX_WHEEL_GROUND_DELAY_TICKS)
        weight = self.delay_ticks - idx0.to(self.delay_ticks.dtype)
        first = self.history[idx0, self._env_ids, self._axis_ids]
        second = self.history[idx0 + 1, self._env_ids, self._axis_ids]
        delayed = (1. - weight) * first + weight * second
        return delayed.sign() * (delayed.abs() - self.deadband_nm).clamp_min(0.)

    def summary(self):
        stats = lambda x: [float(x.min()), float(x.mean()), float(x.max())]
        result = dict(
            extra_actuation_delay_ms=stats(self.delay_ms),
            extra_delay_ticks=stats(self.delay_ticks),
            torque_deadband_nm=stats(self.deadband_nm),
            **(dict(torque_time_constant_ms=stats(self.tau_ms), feedback_age_ms=stats(self.age_ms))
               if self.motor is not None else {}),
        )
        if self.shared_bus_delay:
            result["shared_bus_delay"] = True
            result["per_wheel_delay_jitter_ms"] = self.per_wheel_delay_jitter_ms
        return result


