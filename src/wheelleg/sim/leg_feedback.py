"""200 Hz DM leg feedback timing, filtering, quantization, and torque-lag integration."""
from __future__ import annotations

import math
import torch

from .actuator_dynamics import DelayedMotor
from .plant_config import MAX_ACTUATION_TICKS, MAX_FEEDBACK_TICKS, V29_COUPLED_SCHEMA
from .randomization import quantize_uniform, sample

class LegFeedbackTiming:
    """Per-environment DM feedback and actuation timing on four leg axes.

    Call update() once per 200 Hz feedback tick before the PD, actuate() on the PD
    output, and observe() at the policy boundary. All tensors are N x 4 in
    hip, knee, hip, knee order.
    """

    def __init__(self, spec, count, device, physics_dt, amplitude):
        if abs(physics_dt-spec["physics_dt_s"]) > 1e-9:
            raise ValueError("real2sim v3 timing is calibrated for 200 Hz physics only")
        p = spec["leg_feedback"]["real_parameters"]
        m = spec["leg_feedback"]["sim_mapping"]
        draw = lambda row: sample((count, 1), row["nominal"], *row["range"], amplitude, device)
        self.per_side_delay = bool(p.get("per_side_delay", False))
        draw_delay = (
            (lambda row: sample((count, 2), row["nominal"], *row["range"], amplitude, device).repeat_interleave(2, dim=1))
            if self.per_side_delay else draw
        )
        self.tau_ms = draw(p["velocity_filter_tau_ms"])
        self.age_ms = draw_delay(p["feedback_age_ms"])
        segmented = spec.get("schema") == V29_COUPLED_SCHEMA
        if segmented:
            row = p["actuation_delay_ms"]
            # Shared bus jitter per side, four distinct unloaded nominal axes.
            draw_ms = sample((count, 2), 0., *row["range"], 1., device).repeat_interleave(2, dim=1)
            nominal = torch.as_tensor(row["nominal"], device=device)
            self.act_ms = nominal + amplitude * (draw_ms - nominal)
        else:
            self.act_ms = draw_delay(p["actuation_delay_ms"])
        tau = (self.tau_ms+m["filter_tau_offset_ms"]).clamp_min(.5)*1e-3
        self.alpha = 1.-torch.exp(-physics_dt/tau)
        self.feedback_ticks = ((self.age_ms+m["zoh_equivalent_ms"])*1e-3/physics_dt).clamp(0., MAX_FEEDBACK_TICKS)
        self.observation_ticks = (self.age_ms*1e-3/physics_dt).clamp(0., 1.)
        self.actuation_ticks = (self.act_ms*1e-3/physics_dt).clamp(0., MAX_ACTUATION_TICKS)
        self.quantum = float(p["velocity_quantum_rad_s"])
        self.position_quantum = self.velocity_limit = None
        if (encoder := spec.get("dm_feedback")) is not None:
            self.position_quantum = 2.*encoder["position_range_rad"]/((1 << encoder["position_bits"])-1)
            self.velocity_limit = float(encoder["velocity_range_rad_s"])
            self.quantum = 2.*self.velocity_limit/((1 << encoder["velocity_bits"])-1)
        self.torque_tc_cfg = p.get("torque_time_constant_ms")
        self.torque_tc_ms = None
        self.torque_decay = None
        if isinstance(self.torque_tc_cfg, dict):
            nom = self.torque_tc_cfg["nominal"]
            if isinstance(nom, (int, float)):
                nom = [float(nom)] * 4
            lo, hi = self.torque_tc_cfg["range"]
            self.torque_tc_ms = sample((count, 4), nom, [lo] * 4, [hi] * 4, amplitude, device)
            tau_s = self.torque_tc_ms * 1.e-3
            decay = torch.where(tau_s > 0., torch.exp(-physics_dt / tau_s.clamp_min(1.e-9)), torch.zeros_like(tau_s))
            if bool((decay > 0.).any()):
                self.torque_decay = decay
        elif self.torque_tc_cfg is not None:
            self.torque_tc_ms = list(self.torque_tc_cfg)
            tau_s = torch.tensor(self.torque_tc_ms, device=device, dtype=torch.float32).unsqueeze(0) * 1.e-3
            decay = torch.where(tau_s > 0., torch.exp(-physics_dt / tau_s.clamp_min(1.e-9)), torch.zeros_like(tau_s))
            if bool((decay > 0.).any()):
                self.torque_decay = decay
        self.motor = DelayedMotor(self.actuation_ticks, self.torque_tc_ms, physics_dt) if segmented else None
        self.filtered = torch.zeros(count, 4, device=device)
        self.relative_ms = draw(p["velocity_relative_delay_ms"]) if "velocity_relative_delay_ms" in p else None
        self.relative_ticks = None if self.relative_ms is None else self.relative_ms * (.001 / physics_dt)
        self.history_q = torch.zeros(3, count, 4, device=device)  # index 0 newest
        self.history_v = torch.zeros_like(self.history_q)
        self.history_torque = torch.zeros(int(MAX_ACTUATION_TICKS) + 1, count, 4, device=device)
        self.filtered_torque = torch.zeros(count, 4, device=device)
        self.pending = torch.ones(count, dtype=torch.bool, device=device)

    def reset(self, env_ids):
        # State is re-seeded lazily from the first post-reset sample, after
        # every subclass has finished writing its reset pose.
        self.pending[env_ids] = True
        self.history_torque[:, env_ids] = 0.
        self.filtered_torque[env_ids] = 0.
        if self.motor is not None:
            self.motor.state[env_ids] = 0.

    def quantize(self, value):
        if self.velocity_limit is not None:
            limit = self.velocity_limit
            return torch.round((value.clamp(-limit, limit)+limit)/self.quantum)*self.quantum-limit
        return quantize_uniform(value, self.quantum)

    def quantize_position(self, value):
        if self.position_quantum is None:
            return value
        return quantize_uniform(value, self.position_quantum)

    @staticmethod
    def interpolate(history, ticks):
        max_idx = float(history.shape[0] - 2)
        index = ticks.floor().clamp(0., max_idx)
        weight = ticks - index
        if ticks.shape[-1] == 1:
            idx0 = index.reshape(-1).long()
            batch = torch.arange(history.shape[1], device=history.device, dtype=torch.long)
            first = history[idx0, batch]
            second = history[idx0 + 1, batch]
        else:
            idx0 = index.long()
            batch = torch.arange(history.shape[1], device=history.device, dtype=torch.long)[:, None]
            axis = torch.arange(history.shape[2], device=history.device, dtype=torch.long)[None, :]
            first = history[idx0, batch, axis]
            second = history[idx0 + 1, batch, axis]
        return (1. - weight) * first + weight * second

    def _seed(self, q, dq):
        pending = self.pending[:, None]
        self.filtered.copy_(torch.where(pending, dq, self.filtered))
        self.history_q.copy_(torch.where(pending[None], q[None], self.history_q))
        self.history_v.copy_(torch.where(pending[None], dq[None], self.history_v))
        self.history_torque.masked_fill_(pending[None], 0.)
        self.filtered_torque.masked_fill_(pending, 0.)
        self.pending.zero_()

    def update(self, q, dq):
        """True leg state -> (q_meas, dq_meas) used by the PD."""
        replay = getattr(self, "update_replay", None)
        return self._update(q, dq) if replay is None else replay(q, dq)

    def _update(self, q, dq):
        q = self.quantize_position(q)
        self._seed(q, dq)
        updated = self.filtered + self.alpha*(dq-self.filtered)
        measured = updated if self.relative_ticks is None else torch.lerp(
            updated, self.filtered, self.relative_ticks)
        self.filtered.copy_(updated)
        self.history_q.copy_(torch.cat((q[None], self.history_q[:-1])))
        self.history_v.copy_(torch.cat((measured[None], self.history_v[:-1])))
        return (self.interpolate(self.history_q, self.feedback_ticks),
                self.quantize(self.interpolate(self.history_v, self.feedback_ticks)))

    def observe(self, dq):
        """Policy-boundary DM velocity from the current true state, uncommitted."""
        peek = self.filtered+self.alpha*(dq-self.filtered)
        if self.relative_ticks is not None:
            peek = torch.lerp(peek, self.filtered, self.relative_ticks)
        w = self.observation_ticks
        value = self.quantize((1.-w)*peek+w*self.history_v[0])
        return torch.where(self.pending[:, None], self.quantize(dq), value)

    def observe_position(self, q):
        """Unwrapped encoder position at the policy boundary with feedback age only."""
        current = self.quantize_position(q)
        sample = self.quantize_position(torch.lerp(current, self.history_q[0], self.observation_ticks))
        return torch.where(self.pending[:, None], current, sample)

    def actuate(self, torque):
        replay = getattr(self, "actuate_replay", None)
        return self._actuate(torque) if replay is None else replay(torque)

    def _actuate(self, torque):
        self.history_torque.copy_(torch.cat((torque[None], self.history_torque[:-1])))
        if self.motor is not None:
            return self.motor.mean(self.history_torque)
        applied = self.interpolate(self.history_torque, self.actuation_ticks)
        if self.torque_decay is not None:
            updated = self.torque_decay*self.filtered_torque + (1.-self.torque_decay)*applied
            self.filtered_torque.copy_(updated)
            return updated
        return applied

    def summary(self):
        stats = lambda x: [float(x.min()), float(x.mean()), float(x.max())]
        result = dict(velocity_filter_tau_ms=stats(self.tau_ms), feedback_age_ms=stats(self.age_ms),
                      actuation_delay_ms=stats(self.act_ms), feedback_delay_ticks=stats(self.feedback_ticks),
                      actuation_delay_ticks=stats(self.actuation_ticks), velocity_quantum_rad_s=self.quantum)
        if self.relative_ms is not None:
            result["velocity_relative_delay_ms"] = stats(self.relative_ms)
        if self.per_side_delay:
            result["per_side_delay"] = True
        if isinstance(self.torque_tc_ms, torch.Tensor):
            result["torque_time_constant_ms"] = stats(self.torque_tc_ms)
        elif self.torque_tc_ms is not None:
            result["torque_time_constant_ms"] = list(self.torque_tc_ms)
        if self.position_quantum is not None:
            result.update(position_quantum_rad=self.position_quantum, velocity_full_scale_rad_s=self.velocity_limit)
        return result
