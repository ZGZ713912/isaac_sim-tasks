"""Jump-only, correlated loaded drivetrain uncertainty. No attitude feedback."""

import torch


def validate_transfer(cfg):
    bounds = cfg["extension_rate_rad_s"]
    if (len(bounds) != 2 or not 0 < bounds[0] < bounds[1] <= 20
            or not 0 < cfg["full_load_bw"] <= 2
            or not 0 < cfg["peak_fraction"] <= .16
            or not 0 < cfg["rear_fraction"] < 1
            or not 0 < cfg["start_s"] < cfg["end_s"] <= .55):
        raise ValueError("Invalid jump pitch transfer envelope")


def sample_transfer(cfg, amplitude, seed):
    # Separate generator keeps V29's observation noise and reset streams paired.
    generator = torch.Generator(device=amplitude.device).manual_seed(int(seed) + 30017)
    draw = torch.rand((2, len(amplitude)), generator=generator, device=amplitude.device)
    sign = torch.where(draw[0] < cfg["rear_fraction"], 1., -1.)
    return sign * draw[1] * cfg["peak_fraction"] * amplitude.flatten()


def transfer_effort(cfg, effort, velocity, force_z, weight, elapsed, fraction, strength, bound):
    """LH, LK, RH, RK. Interpolate between opposed gain errors under load.

    V29 has already applied static strength and the segmented actuator lag.
    Limit the combined gain within the same strength envelope, without
    restoring effort lost to clipping. Wheel forces are from the previous tick.
    """
    lo, hi = cfg["extension_rate_rad_s"]
    speed = (-velocity[:, 0] + velocity[:, 1] + velocity[:, 2] - velocity[:, 3]) * .25
    phase = 2. * ((speed - lo) / (hi - lo)).clamp(0., 1.) - 1.
    # Bilateral support only. A lifted wheel must never drive the other leg.
    load = (2. * force_z.amin(1) / (weight * cfg["full_load_bw"])).clamp(0., 1.)
    active = (elapsed >= cfg["start_s"]) & (elapsed < cfg["end_s"])
    bias = fraction * load * phase * active
    shift = torch.stack((-bias, bias, -bias, bias), dim=1)
    gain = ((1. + shift) * strength).clamp(1. - bound, 1. + bound) / strength
    return torch.where(shift == 0., effort, (effort * gain).clamp(-40., 40.))
