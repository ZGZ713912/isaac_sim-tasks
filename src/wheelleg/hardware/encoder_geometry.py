"""Wheel centers and folding direction from four motor encoders alone.

Inputs use the calibrated model angles, in policy order: left hip/auxiliary,
right hip/auxiliary. No body pose, passive encoder or simulator FK is read.
"""

import torch
from torch import nn


class EncoderLegGeometry(nn.Module):
    def __init__(self, table, relative_margin_rad=0.001, *, expected_spec_sha256):
        super().__init__()
        if (
            not isinstance(expected_spec_sha256, str)
            or len(expected_spec_sha256) != 64
            or any(c not in "0123456789abcdef" for c in expected_spec_sha256)
            or table.get("model_spec_sha256") != expected_spec_sha256
        ):
            raise ValueError("Encoder geometry must match the authenticated CAD model")
        nominal = table["nominal_motor_positions"]
        nominal = torch.tensor(nominal, dtype=torch.float32)
        if nominal.shape != (4,) or not torch.isfinite(nominal).all():
            raise ValueError("Rolling geometry needs four finite nominal motor positions")
        self.register_buffer("nominal", nominal)
        for index, name in enumerate(("left", "right")):
            source = table["sides"][name]
            for key in (
                "delta_rad",
                "wheel_center_b_m",
                "hip_origin_b_m",
                "hip_axis_b",
                "hip_reference_rad",
                "wheel_axis_b",
                "wheel_radius_m",
                "passive_inner_deg",
            ):
                value = torch.tensor(source[key], dtype=torch.float32)
                if not torch.isfinite(value).all():
                    raise ValueError("Nonfinite rolling geometry")
                self.register_buffer(f"side{index}_{key}", value)
            knots = getattr(self, f"side{index}_delta_rad")
            if knots.ndim != 1 or len(knots) < 2 or not bool((knots[1:] > knots[:-1]).all()):
                raise ValueError("Rolling geometry needs increasing relative-angle knots")

        if not 0.0 <= relative_margin_rad <= 0.001:
            raise ValueError("Encoder geometry margin must be within0..1mrad")
        self.relative_margin_rad = relative_margin_rad

    def forward(self, positions, velocities):
        if positions.shape != velocities.shape or positions.ndim != 2 or positions.shape[1] != 4:
            raise ValueError("Need four aligned hip/auxiliary motor angles and velocities")
        centers, rates, knees, knee_rates, lengths, length_rates, validity = [], [], [], [], [], [], []
        for side in range(2):
            i = 2 * side
            get = lambda key: getattr(self, f"side{side}_{key}")
            knots = get("delta_rad")
            difference = positions[:, i + 1] - positions[:, i]
            delta = torch.atan2(difference.sin(), difference.cos())
            valid = (
                torch.isfinite(positions[:, i : i + 2]).all(-1)
                & torch.isfinite(velocities[:, i : i + 2]).all(-1)
                & (delta >= knots[0] - self.relative_margin_rad)
                & (delta <= knots[-1] + self.relative_margin_rad)
            )
            upper = torch.searchsorted(knots, delta.contiguous()).clamp(1, len(knots) - 1)
            lower = upper - 1
            width = knots[upper] - knots[lower]
            blend = ((delta - knots[lower]) / width).clamp(0.0, 1.0)
            points = get("wheel_center_b_m")
            point = points[lower] + blend[:, None] * (points[upper] - points[lower])
            derivative = (points[upper] - points[lower]) / width[:, None]
            axis, origin = get("hip_axis_b"), get("hip_origin_b_m")
            angle = positions[:, i] - get("hip_reference_rad")
            cosine, sine = angle.cos()[:, None], angle.sin()[:, None]

            def rotate(value):
                return (
                    cosine * value
                    + sine * torch.linalg.cross(axis.expand_as(value), value)
                    + (1.0 - cosine) * axis * (axis * value).sum(-1, keepdim=True)
                )

            relative = rotate(point - origin)
            delta_rate = velocities[:, i + 1] - velocities[:, i]
            velocity = (
                torch.linalg.cross(axis.expand_as(relative), relative) * velocities[:, i : i + 1]
                + rotate(derivative) * delta_rate[:, None]
            )
            beta = get("passive_inner_deg")
            knee = beta[lower] + blend * (beta[upper] - beta[lower])
            knee_rate = (beta[upper] - beta[lower]) / width * delta_rate
            length = relative.norm(dim=-1)
            centers.append(relative + origin)
            rates.append(velocity)
            knees.append(knee)
            knee_rates.append(knee_rate)
            lengths.append(length)
            length_rates.append((relative * velocity).sum(-1) / length.clamp_min(1e-9))
            validity.append(valid)
        # Invalid readings remain explicitly marked; a caller must not treat
        # clamped interpolation outside the closed-chain branch as valid FK.
        return dict(
            wheel_body_m=torch.stack(centers, 1),
            wheel_body_velocity_m_s=torch.stack(rates, 1),
            knee_deg=torch.stack(knees, 1),
            knee_rate_deg_s=torch.stack(knee_rates, 1),
            leg_length_m=torch.stack(lengths, 1),
            leg_length_rate_m_s=torch.stack(length_rates, 1),
            valid=torch.stack(validity, 1),
        )
