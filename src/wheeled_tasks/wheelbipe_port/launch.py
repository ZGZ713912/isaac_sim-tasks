"""Measured launch quality, positive pitch means nose up. No control writes."""
import math

import torch


def pitch_momentum(mass, inertia, position, velocity, angular_velocity, rotation, lateral):
    """Whole-body angular momentum about the instantaneous COM in N m s.

    PhysX inertias are about the body COM, in each link actor frame. Columns
    of rotation are link actor axes in world coordinates. Do not rotate by
    the principal-axis transform a second time.
    """
    m = mass[..., None]
    frac = m / m.sum(1, keepdim=True)
    arm = position - (position * frac).sum(1, keepdim=True)
    relative = velocity - (velocity * frac).sum(1, keepdim=True)
    orbital = torch.linalg.cross(arm, m * relative)
    omega = rotation.transpose(-1, -2) @ angular_velocity[..., None]
    spin = (rotation @ (inertia @ omega)).squeeze(-1)
    return -((orbital + spin).sum(1) * lateral).sum(-1)


def validate_launch(cfg):
    for key in ("pitch_deg", "rate_rad_s", "momentum_nms", "forecast_s", "forecast_deg",
                "touch_deg", "flight_deg", "early_push_s", "fresh_support_s", "height_bonus"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0.:
            raise ValueError("Invalid launch parameter " + key)
    if not 0. < cfg["exploration_fraction"] < 1. or cfg["touch_deg"] > cfg["flight_deg"]:
        raise ValueError("Invalid launch limits")


def sample_launch(course, seq, observer, age, first_air, air, gravity, physics, supported,
                  support_valid=None):
    """Keep the release sample separate from subsequent internal leg motion."""
    v, cfg = seq.values, course.cfg["launch"]
    if physics.pitch_momentum is None or physics.pitch_rate is None:
        raise ValueError("V29 requires measured pitch rate and angular momentum")
    pitch = torch.rad2deg(torch.atan2(-gravity[:, 0], -gravity[:, 2]))
    rate = -physics.pitch_rate
    momentum = physics.pitch_momentum
    valid_support = supported if support_valid is None else support_valid
    v["last_support"] = torch.where(valid_support, age, v["last_support"])
    first = first_air & course.lane
    for key, signal in (("release_pitch", pitch), ("release_rate", rate), ("release_momentum", momentum)):
        v[key] = torch.where(first, signal, v[key])
    forecast = pitch + torch.rad2deg(rate * cfg["forecast_s"])
    # Smooth tails preserve a gradient on difficult domains. Tilt and spin
    # are separate so opposing errors cannot cancel in the prediction.
    loss = ((pitch / cfg["pitch_deg"]).square() + (rate / cfg["rate_rad_s"]).square()
            + (momentum / cfg["momentum_nms"]).square() + (forecast / cfg["forecast_deg"]).square())
    quality = (1. + loss).reciprocal()
    fresh = (v["last_support"] > 0.) & (age - v["last_support"] <= cfg["fresh_support_s"])
    if course.guards is not None and course.air_course is None:
        g = course.guards
        imp_ok = (v["push_impulse_left"] >= g["min_side_impulse_ns"]) & (
            v["push_impulse_right"] >= g["min_side_impulse_ns"])
        delay_ok = (v["push_start_elapsed"] > 0.) & (v["push_start_elapsed"] <= g["max_push_start_s"])
        fresh = fresh & imp_ok & delay_ok
    v["supported_launch"] = torch.where(first, fresh, v["supported_launch"])
    v["launch_quality"] = torch.where(first, quality * fresh, v["launch_quality"])
    # A single good frame at release cannot hide a rapid pitch excursion.
    pending = course.lane & air & ~observer.flown & ~first
    v["launch_quality"] = torch.where(pending, torch.minimum(v["launch_quality"], quality),
                                      v["launch_quality"])
    tracking = course.lane & ~observer.landed & (observer.flown | air)
    peak = torch.where(first, pitch.abs(), torch.maximum(v["flight_pitch"], pitch.abs()))
    v["flight_pitch"] = torch.where(tracking, peak, v["flight_pitch"])
    v["touch_pitch"] = torch.where(tracking, pitch, v["touch_pitch"])


def launch_valid(v, cfg):
    return (v["supported_launch"] & (v["release_momentum"].abs() <= cfg["momentum_nms"])
            & (v["release_pitch"].abs() <= cfg["pitch_deg"])
            & (v["release_rate"].abs() <= cfg["rate_rad_s"])
            & (v["flight_pitch"] <= cfg["flight_deg"]) & (v["touch_pitch"].abs() <= cfg["touch_deg"]))


def height_payment(course, seq, first_apex, holding, delta, wheel_clearance, physics):
    """Score one simultaneous apex, not separate maxima or post-impact motion."""
    v = seq.values
    rise = (physics.com_height - v["release_com_height"]).clamp_min(0.)
    clear = wheel_clearance.amin(-1).clamp_min(0.)
    progress = torch.minimum(rise / course.rise_target, clear / course.clear_target).clamp_max(1.)
    tuck = (delta / course.target).clamp(0., 1.)
    eligible = first_apex & holding & (rise >= seq.spec["minimum_flight_com_rise_m"])
    v["height_credit"] = torch.where(first_apex,
        eligible * progress * tuck * v["launch_quality"] * course.crouch_scale(v), v["height_credit"])
    v["height_reached"] |= eligible & (progress >= 1.) & (tuck >= 1.)


def earned_push(seq, physics, elapsed, loaded, power, max_push_start=None):
    """One contiguous upward stroke. Never import speed from outside support."""
    v, dt = seq.values, seq.dt
    guards = seq.course.guards
    force = physics.wheel_force_z
    vz = physics.com_vz.clamp_min(0.)
    dv = vz - v["previous_vz"]
    dv = torch.where(v["velocity_known"], dv, 0.)
    v["previous_vz"] = vz
    v["velocity_known"].fill_(True)
    # Count only observed acceleration backed by the net wheel impulse.
    # Deceleration reduces the accumulated speed even when the legs stay loaded.
    limit = (force.sum(-1) / seq.mass - 9.81).clamp_min(0.) * dt
    change = torch.minimum(dv, limit)
    v["stroke_speed"] = loaded * (v["stroke_speed"] + change).clamp_min(0.)
    # Work done later while coasting must not unlock a passive acceleration.
    v["stroke_work"] = loaded * (v["stroke_work"] + (change > 0.) * power * dt)
    v["push_streak"] = loaded * (v["push_streak"] + dt)
    for i, side in enumerate(("push_impulse_left", "push_impulse_right")):
        v[side] = loaded * (v[side] + force[:, i] * dt)
    start = elapsed - v["push_streak"] + dt
    limit_start = guards["max_push_start_s"] if max_push_start is None else max_push_start
    valid = (loaded & (start <= limit_start + 1.e-7)
             & (v["push_streak"] >= guards["min_push_duration_s"] - 1.e-7)
             & (v["push_impulse_left"] >= guards["min_side_impulse_ns"])
             & (v["push_impulse_right"] >= guards["min_side_impulse_ns"]))
    # A spring can supplement the motors. Positive work alone cannot earn speed.
    fraction = seq.course.air_course["motor_work_fraction"]
    cap = (2. * v["stroke_work"] / (fraction * seq.mass)).sqrt()
    earned = valid * torch.minimum(v["stroke_speed"], cap)
    v["earned_speed"] = torch.maximum(v["earned_speed"], earned)
    confirmed = valid & (earned > 0.)
    v["last_earned"] = torch.where(confirmed, earned, v["last_earned"])
    return confirmed, earned
