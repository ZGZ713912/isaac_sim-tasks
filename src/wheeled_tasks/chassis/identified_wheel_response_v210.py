"""v2.1.0 wheel response with measured positive/negative loss curves.

The v2.0.2 component is intentionally left untouched because its source hash
is part of several frozen evidence contracts.  This module is a narrow
extension for the v2.1.x model family: it accepts the same v1 model schema,
but uses optional ``moving_friction_positive_nm`` and
``moving_friction_negative_nm`` arrays when present.  Legacy files continue to
use the original single curve plus constant direction bias.
"""
from __future__ import annotations

import math

import torch

from .identified_wheel_response import (
    IdentifiedWheelResponse as _BaseWheelResponse,
    WHEEL_IDS,
    WHEEL_NAMES,
    load_wheel_response,
    validate_wheel_model as _validate_base_model,
)


def validate_wheel_model(model):
    _validate_base_model(model)
    modes = set()
    for name in WHEEL_NAMES:
        row = model["axes"][name]
        positive = row.get("moving_friction_positive_nm")
        negative = row.get("moving_friction_negative_nm")
        directional = positive is not None or negative is not None
        modes.add(directional)
        if directional:
            knots = row["friction_speed_knots_rad_s"]
            if positive is None or negative is None or row["direction_bias_nm"] != 0.:
                raise ValueError("v2.1.0 directional friction requires both curves and zero direction bias")
            if len(positive) != len(knots) or len(negative) != len(knots):
                raise ValueError("v2.1.0 directional friction curves must match the speed knots")
            if any(not math.isfinite(v) or v <= 0. for v in [*positive, *negative]):
                raise ValueError("v2.1.0 directional friction curves must be positive and finite")
            if row["static_breakaway_nominal_nm"] < min([*positive, *negative]):
                raise ValueError("v2.1.0 static breakaway must cover both directional curves")
    if len(modes) > 1:
        raise ValueError("v2.1.0 wheel axes must use one friction representation")
    return model


class IdentifiedWheelResponseV210(_BaseWheelResponse):
    """Use direction-dependent moving loss while retaining the v1 runtime ABI."""

    def __init__(self, count, device, dt, config=None, *, root=None, dtype=None):
        super().__init__(count, device, dt, config, root=root, dtype=dtype)
        if not self.enabled:
            return
        validate_wheel_model(self.model)
        self.directional_losses = [
            (torch.tensor(row["moving_friction_positive_nm"], device=self.device, dtype=self.dtype),
             torch.tensor(row["moving_friction_negative_nm"], device=self.device, dtype=self.dtype))
            if "moving_friction_positive_nm" in row else None
            for row in self.rows
        ]
        self.directional = any(loss is not None for loss in self.directional_losses)
        if self.directional:
            self.floor = torch.tensor([
                min(row["moving_friction_positive_nm"] + row["moving_friction_negative_nm"])
                for row in self.rows
            ], device=self.device, dtype=self.dtype)

    def native_parameters(self):
        if not self.enabled:
            return {}
        fields = {key: {} for key in ("armature", "frictionloss", "dynamic_friction", "damping")}
        for row, name in zip(self.rows, WHEEL_NAMES):
            fields["armature"][name] = row["additional_armature_kg_m2"]
            fields["frictionloss"][name] = row["static_breakaway_nominal_nm"]
            if "moving_friction_positive_nm" in row:
                fields["dynamic_friction"][name] = min(
                    row["moving_friction_positive_nm"] + row["moving_friction_negative_nm"])
            else:
                fields["dynamic_friction"][name] = min(row["moving_friction_nm"]) - abs(row["direction_bias_nm"])
            fields["damping"][name] = 0.
        return fields

    @property
    def native_effort_limit(self):
        if not self.enabled:
            return 0.
        maxima = []
        for row in self.rows:
            if "moving_friction_positive_nm" in row:
                maxima.extend([max(row["moving_friction_positive_nm"]), max(row["moving_friction_negative_nm"])])
            else:
                maxima.append(max(row["moving_friction_nm"]) + abs(row["direction_bias_nm"]))
        return self.model["software_torque_cap_nm"] + max(maxima)

    def apply_torque(self, effort, actual_velocity):
        """Advance one physics tick and apply the directional residual loss."""
        if not self.enabled:
            return effort
        self._check(effort, actual_velocity)
        with torch.no_grad():
            result = effort.clone()
            limit = self.model["software_torque_cap_nm"]
            self.history[self.head] = effort[:, WHEEL_IDS].clamp(-limit, limit)
            delayed = torch.empty_like(self.passive_effort)
            for k in range(2):
                a = self.history[(self.head - self.whole_delay[k]) % len(self.history), :, k]
                b = self.history[(self.head - self.whole_delay[k] - 1) % len(self.history), :, k]
                delayed[:, k] = a * (1. - self.fractional_delay[k]) + b * self.fractional_delay[k]
            self.head = (self.head + 1) % len(self.history)
            w = actual_velocity[:, WHEEL_IDS]
            direction = (w < 0).long()
            capacity = (self.slope.gather(1, direction.T).T * (
                self.zero_speed.gather(1, direction.T).T - w.abs())).clamp(0., limit)
            self.drive_bound.copy_(torch.where(w * delayed > 0, capacity, limit))
            result[:, WHEEL_IDS] = delayed.clamp(min=-self.drive_bound, max=self.drive_bound)

            magnitude = torch.empty_like(w)
            for k in range(2):
                x = self.knots[k]
                speed = w[:, k].abs().clamp(x[0], x[-1])
                index = (torch.searchsorted(x, speed.contiguous(), right=True) - 1).clamp(0, len(x) - 2)
                alpha = (speed - x[index]) / (x[index + 1] - x[index])
                positive, negative = self.directional_losses[k] if self.directional else (None, None)
                if positive is None:
                    y = self.losses[k]
                    magnitude[:, k] = y[index] + alpha * (y[index + 1] - y[index])
                else:
                    p = positive[index] + alpha * (positive[index + 1] - positive[index])
                    n = negative[index] + alpha * (negative[index + 1] - negative[index])
                    magnitude[:, k] = torch.where(w[:, k] >= 0., p, n)
            if self.directional:
                residual = (magnitude - self.floor).clamp_min(0.)
            else:
                residual = (magnitude + w.sign() * self.bias - self.floor).clamp_min(0.)
            residual = torch.minimum(residual, self.inertia * w.abs() / self.dt)
            self.passive_effort.copy_(-w.sign() * residual)
        return result


__all__ = ["IdentifiedWheelResponseV210", "validate_wheel_model", "load_wheel_response", "WHEEL_NAMES"]
