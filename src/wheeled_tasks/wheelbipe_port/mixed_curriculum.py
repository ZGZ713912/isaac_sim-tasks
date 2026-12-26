"""Disjoint task quotas and jump reward math, independent of the simulator.

The jump objectives follow the repository's JumpMotion experiment: crouch,
ballistic push, wheel placement in flight, and verified landing. Commands use
only request parameters and time. Contact-driven state belongs solely to the
reward observer and is never returned in the actor's seven control slots.
"""
from __future__ import annotations

import math

import torch

TASKS = ("stand", "forward", "reverse", "height", "turn", "dash", "spin", "jump", "airborne")
PLATFORM_TASKS = TASKS + ("platform",)
TERRAIN_TASKS = PLATFORM_TASKS + ("slope", "step_down", "bump", "balls")
TERRAIN_BASE_TASKS = TASKS + ("slope", "step_down", "bump")
TERRAIN_WITHOUT_PLATFORM_TASKS = TERRAIN_BASE_TASKS + ("balls",)
STEP_UP_TASKS = PLATFORM_TASKS + ("slope", "step_down", "bump")
STEP_DOWN_TASKS = TASKS + ("step_down",)
REWARD_NAMES = ("jump_height", "jump_push_velocity", "jump_air_placement", "jump_impact", "jump_events")
PLATFORM_REWARD_NAMES = ("platform_clearance", "platform_events", "platform_impact")
# Platform episode modes: locked lanes run a flat moving jump far from their box.
FLAT, OVER, DRIVE_OFF = 0, 1, 2


def tasks_for(spec):
    """Contracts without an explicit list keep the historical nine-task order."""
    names = tuple(spec.get("tasks", TASKS))
    if names not in (TASKS, PLATFORM_TASKS, TERRAIN_TASKS, TERRAIN_WITHOUT_PLATFORM_TASKS, TERRAIN_BASE_TASKS, STEP_UP_TASKS, STEP_DOWN_TASKS, STEP_DOWN_TASKS + ("bump",)):
        raise ValueError("Unsupported mixed task list")
    return names


def reward_names(spec):
    sequence = ("jump_release_energy", "jump_clearance") if spec["jump"].get("reward_version", 1) >= 5 else ()
    if "supported_push_tracking" in spec["jump"]:
        sequence += ("jump_push_tracking",)
    if "active_sequence" in spec["jump"]:
        sequence += ("jump_high_clearance", "jump_milestones", "jump_recovery", "jump_landing_stability", "jump_intent_cost")
        if "crouch_course" in spec["jump"]["active_sequence"]:
            sequence += ("jump_crouch_stability",)
        if "push_course" in spec["jump"]["active_sequence"]:
            sequence += ("jump_push_force",)
    if "wheel_power" in spec:
        sequence += ("wheel_power_excess",)
    oscillation = tuple(spec.get("oscillation", {}).get("reward_weights", {}))
    body_ringing = tuple(spec.get("body_ringing", {}).get("reward_weights", {}))
    roll_damping = tuple(spec.get("roll_damping", {}).get("reward_weights", {}))
    wheel_stillness = tuple(spec.get("wheel_stillness", {}).get("reward_weights", {}))
    cornering = tuple(spec.get("cornering", {}).get("reward_weights", {}))
    stability = tuple(spec.get("stability_rewards", {}).get("reward_weights", {}))
    platform = PLATFORM_REWARD_NAMES if "platform" in tasks_for(spec) else ()
    if "step_up" in spec.get("platform", {}):
        from .step_up import STEP_UP_REWARD_NAMES
        platform = STEP_UP_REWARD_NAMES
    return (REWARD_NAMES+sequence+platform
        +tuple(spec.get("terrain_reward_weights", {}))+tuple(spec.get("motion_reward_weights", {}))
        +oscillation+body_ringing+roll_damping+wheel_stillness+cornering+stability)


def _validate_extensions(spec):
    arc = spec.get("arc_commands")
    if arc is not None:
        if (not 0. < arc["probability"] <= 1. or not 0. < arc["min_yaw_rad_s"]
                or not 0. < arc["max_centripetal_m_s2"] or not 0. <= arc["min_speed_m_s"]):
            raise ValueError("Invalid arc command sampling")
    moving = spec["jump"].get("moving_jump", {})
    if "speed_range_m_s" in moving:
        low, high = moving["speed_range_m_s"]
        if not 0. < low <= high or not 0. < moving["fraction"] <= 1.:
            raise ValueError("Invalid moving-jump speed range or fraction")
    if "platform" in tasks_for(spec):
        p = spec["platform"]
        if "step_up" in p:
            from .step_up import validate_step_up
            validate_step_up(p, spec["jump"], min(phase["height_range_m"][1] for phase in spec["phases"]))
            return
        heights = p["lane_heights_m"]
        unlock = p["unlock"]
        if (not heights or min(heights) <= 0. or max(heights) > .3 or p["length_m"] <= .5
                or p["width_m"] <= .6 or not 0. <= p["over_fraction"] <= 1.
                or not 0. < p["speed_range_m_s"][0] <= p["speed_range_m_s"][1]
                or unlock["start_update"] > unlock["full_update"]
                or unlock["start_height_m"] > unlock["final_height_m"]
                or p["episode_seconds"] <= spec["jump"]["outcome_seconds"]
                or not 0. < p["request_deadline_s"] < spec["jump"]["outcome_seconds"]):
            raise ValueError("Invalid platform curriculum")
        r = p["step_reference"]
        j = spec["jump"]
        if (not j["release_height_m"] <= r["max_release_m"] <= .438 or r["max_stance_m"] > r["max_release_m"]
                or min(r["armor_below_root_m"], r["stance_margin_m"], r["crouch_margin_m"], r["push_stroke_m"],
                       r["raise_seconds"], r["min_crouch_seconds"]) <= 0. or r["hold_seconds"] < 0.
                or r["stance_margin_m"] < r["crouch_margin_m"] or r["apex_min_m"] <= j["release_height_m"]):
            raise ValueError("Invalid step-jump reference")


def validate(spec):
    fractions = spec["task_fractions"]
    tasks = tasks_for(spec)
    if set(fractions) != set(tasks) or any(not math.isfinite(v) or v <= 0 for v in fractions.values()):
        raise ValueError("Every mixed task requires a positive finite quota")
    if abs(sum(fractions.values())-1.) > 1e-9:
        raise ValueError("Mixed task quotas must sum to one")
    j = spec["jump"]
    if (j["external_takeoff_assistance"] is not False or j["motor_owner"] != "six_axis_rl"
            or not 0 < j["crouch_height_m"] < j["standing_height_m"] < j["release_height_m"]
            or j["landing_clearance_m"] >= j["clearance_m"]):
        raise ValueError("Invalid jump ownership, heights or clearance hysteresis")
    if not 0 < j["dense_scale"] <= 1 or j["event_bonuses"]["success"] > 2:
        raise ValueError("Jump payments exceed the declared foundation reward scale")
    if j.get("reward_version", 1) >= 3:
        positive = ("tuck_target_delta_m", "tuck_sigma_m", "tuck_hold_seconds",
                    "landing_extension_delta_m", "landing_extension_sigma_m",
                    "minimum_bilateral_tuck_delta_m", "landing_buffer_duration_s",
                    "landing_buffer_start_contact_s", "landing_buffer_min_down_vz_m_s",
                    "landing_buffer_height_sigma_m", "landing_buffer_velocity_sigma_m_s")
        if any(not math.isfinite(float(j.get(name, 0.))) or float(j.get(name, 0.)) <= 0.
               for name in positive):
            raise ValueError("v3 relative tuck and extension scales must be positive")
        if j["landing_extension_delta_m"] >= j["tuck_target_delta_m"]:
            raise ValueError("Landing extension must leave less tuck than the flight target")
        if j["landing_buffer_target_height_m"] <= 0. or j["landing_buffer_min_height_margin_m"] < 0.:
            raise ValueError("v3 landing buffer height and margin are invalid")
        for name in ("air_alignment_scale", "air_tuck_scale", "air_extension_scale"):
            if not math.isfinite(float(j.get(name, 0.))) or float(j.get(name, 0.)) < 0.:
                raise ValueError("v3 air reward scales must be finite and nonnegative")
    if j.get("reward_version",1) >= 4:
        if (not math.isfinite(j["apex_tuck_hold_seconds"]) or j["apex_tuck_hold_seconds"] < 0.
                or not 0. <= j["per_leg_progress_weight"] <= 1.):
            raise ValueError("Invalid v4 apex hold or per-leg progress weight")
    if j.get("reward_version", 1) >= 5:
        from .jump_objectives import validate_objective
        validate_objective(j)
    if "wheel_power" in spec:
        from .wheel_power import validate_power
        validate_power(spec["wheel_power"])
    _validate_extensions(spec)
    if "step_down" in tasks:
        from .terrain_curriculum import validate_terrain
        validate_terrain(spec)
    if "motion" in spec:
        from .motion import validate_motion
        validate_motion(spec)
    if "oscillation" in spec:
        from .oscillation import validate_oscillation
        validate_oscillation(spec["oscillation"])
    if "body_ringing" in spec:
        from .body_ringing import validate_body_ringing
        validate_body_ringing(spec["body_ringing"], 1. / spec["feedback_pd_hz"])
    if "roll_damping" in spec:
        from .roll_damping import validate_roll_damping
        validate_roll_damping(spec["roll_damping"], 1. / spec["feedback_pd_hz"])
    if "wheel_stillness" in spec:
        from .wheel_stillness import validate_wheel_stillness
        validate_wheel_stillness(spec["wheel_stillness"])
    if "fast_forward_jump" in spec:
        fast = spec["fast_forward_jump"]
        low, high = fast["speed_start_m_s"], fast["speed_final_m_s"]
        start, end = fast["ramp"]
        if not (0 <= start < end <= spec["total_updates"]
                and 0. < fast["fraction"] < 1.
                and 0. < low <= fast["focus_speed_m_s"] <= high
                and high <= spec["jump"]["moving_jump"]["maximum_vx_m_s"]
                and high <= max(row["vx_max_m_s"] for row in spec["phases"])
                and 0. < fast["focus_fraction"] + fast["ceiling_fraction"] <= 1.
                and 0. <= fast["focus_fraction"] <= 1. and 0. <= fast["ceiling_fraction"] <= 1.
                and 0. < fast["runup_s"][0] <= fast["runup_s"][1] < spec["jump"]["outcome_seconds"]-1.5
                and all(0. < fast[key] for key in ("release_tolerance_m_s", "touch_tolerance_m_s", "tracking_width_m_s"))):
            raise ValueError("Invalid fast forward jump curriculum")
    if "high_jump" in spec:
        high = spec["high_jump"]
        if not (0 <= high["ramp"][0] < high["ramp"][1] <= spec["total_updates"]
                and 0. < high["fraction"] < 1. and 0. < high["extra_bonus"] <= 5.
                and high["apex_m"][0] < high["apex_m"][1]
                and all(0. < r < c < h for r,c,h in zip(high["rise_m"], high["clearance_m"], high["apex_m"]))):
            raise ValueError("Invalid high jump curriculum")
    if "cornering" in spec:
        from .cornering import validate_cornering
        validate_cornering(spec)
    if "gimbal_scan" in spec:
        from .spin_course import validate_gimbal_scan
        validate_gimbal_scan(spec["gimbal_scan"], spec["total_updates"])
    if (spin_cfg := spec.get("spin_curriculum")) is not None:
        ramp = spin_cfg.get("ramp")
        if (not isinstance(ramp, (list, tuple)) or len(ramp) != 2
                or any(type(v) is not int for v in ramp) or not 0 <= ramp[0] < ramp[1]):
            raise ValueError("Invalid spin_curriculum ramp")
        if (not math.isfinite(float(spin_cfg.get("max_rad_s", 0.))) or float(spin_cfg["max_rad_s"]) <= 0.
                or not 0. < float(spin_cfg.get("min_fraction", 0.)) <= 1.
                or not math.isfinite(float(spin_cfg.get("ang_vel_z_square_clamp", 0.)))
                or float(spin_cfg["ang_vel_z_square_clamp"]) <= 0.):
            raise ValueError("Invalid spin_curriculum bounds")
        if "start_rad_s" in spin_cfg and not 0. < spin_cfg["start_rad_s"] <= spin_cfg["max_rad_s"]:
            raise ValueError("Invalid spin_curriculum start_rad_s")
    if (mhw := spec.get("moving_height_wave")) is not None:
        mtasks = mhw.get("motion_tasks")
        if (not isinstance(mtasks, (list, tuple)) or not mtasks
                or any(t not in tasks or t in ("height", "jump", "airborne") for t in mtasks)):
            raise ValueError("Invalid moving_height_wave motion_tasks")
        freq = mhw.get("freq_hz_range")
        if (not 0. <= float(mhw.get("motion_fraction", -1.)) <= 1.
                or not 0. <= float(mhw.get("spin_fraction", -1.)) <= 1.
                or not isinstance(freq, (list, tuple)) or len(freq) != 2
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in freq)
                or not 0. < freq[0] <= freq[1] <= 2.):
            raise ValueError("Invalid moving_height_wave bounds")
    if (pre_range := j.get("pre_jump_height_range_m")) is not None:
        if "crouch_profile" in j:
            h_min = min(row["height_range_m"][0] for row in spec["phases"])
            h_max = max(row["height_range_m"][1] for row in spec["phases"])
            bounds_ok = h_min - 1.e-6 <= pre_range[0] < pre_range[1] <= h_max + 1.e-6
        else:
            bounds_ok = j["crouch_height_m"] <= pre_range[0] < pre_range[1] < j["release_height_m"]
        if (not isinstance(pre_range, (list, tuple)) or len(pre_range) != 2
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pre_range)
                or not bounds_ok):
            raise ValueError("Invalid pre_jump_height_range_m bounds")
        start_u = j.get("pre_jump_height_start_update", 0)
        if type(start_u) is not int or start_u < 0:
            raise ValueError("Invalid pre_jump_height_start_update")
        if (full_u := j.get("pre_jump_height_full_update")) is not None:
            if type(full_u) is not int or full_u < start_u:
                raise ValueError("Invalid pre_jump_height_full_update")
        if (hs := j.get("pre_jump_height_sampling")) is not None:
            hb = hs.get("high_band_m") if isinstance(hs, dict) else None
            presets = hs.get("presets_m") if isinstance(hs, dict) else None
            hf = float(hs.get("high_band_fraction", -1.)) if isinstance(hs, dict) else -1.
            pf = float(hs.get("preset_fraction", -1.)) if isinstance(hs, dict) else -1.
            if (not isinstance(hb, (list, tuple)) or len(hb) != 2
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in hb)
                    or not pre_range[0] <= hb[0] < hb[1] <= pre_range[1]
                    or not isinstance(presets, (list, tuple)) or not presets
                    or not all(isinstance(v, (int, float)) and math.isfinite(v)
                               and pre_range[0] <= v <= pre_range[1] for v in presets)
                    or not 0. <= hf <= 1. or not 0. <= pf <= 1. or hf + pf > 1.):
                raise ValueError("Invalid pre_jump_height_sampling")
    if (cp := j.get("crouch_profile")) is not None:
        if (not isinstance(cp, dict)
                or not math.isfinite(float(cp.get("extra_seconds_per_m", -1.)))
                or float(cp["extra_seconds_per_m"]) < 0.
                or not isinstance(cp.get("hold_below_crouch", True), bool)):
            raise ValueError("Invalid crouch_profile")
    if (push_h := j.get("push_height_target_m")) is not None:
        h_max = max(row["height_range_m"][1] for row in spec["phases"])
        if (not isinstance(push_h, (int, float)) or isinstance(push_h, bool)
                or not math.isfinite(float(push_h))
                or not float(j["release_height_m"]) <= float(push_h) <= h_max + 1.e-6):
            raise ValueError("Invalid jump.push_height_target_m")
    if (mc := j.get("mastery_curriculum")) is not None:
        validate_mastery_curriculum(mc)
    if (je := spec.get("jump_exploration")) is not None:
        from .jump_exploration import validate_jump_exploration
        validate_jump_exploration(je)
    if "pre_jump_reset_to_height" in j and not isinstance(j["pre_jump_reset_to_height"], bool):
        raise ValueError("Invalid pre_jump_reset_to_height")
    if (x_off := j.get("air_alignment_x_offset_m")) is not None:
        if not isinstance(x_off, (int, float)) or not math.isfinite(x_off) or abs(float(x_off)) > .15:
            raise ValueError("Invalid air_alignment_x_offset_m")
    if (pjh := j.get("post_jump_handover")) is not None:
        if not isinstance(pjh, dict) or not 0. <= float(pjh.get("fraction", -1.)) <= 1.:
            raise ValueError("Invalid post_jump_handover.fraction")
        for key in ("request_duration_range_s", "vx_range_m_s", "wz_range_rad_s", "height_range_m"):
            rng = pjh.get(key)
            if (not isinstance(rng, (list, tuple)) or len(rng) != 2
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in rng)
                    or rng[0] > rng[1]):
                raise ValueError(f"Invalid post_jump_handover.{key}")
        if pjh["request_duration_range_s"][0] <= j["crouch_seconds"]:
            raise ValueError("post_jump_handover duration must exceed crouch_seconds")
    if "stability_rewards" in spec:
        from .stability_rewards import validate_stability_rewards
        validate_stability_rewards(spec["stability_rewards"])
    if "roll_gain_regularization" in spec:
        from .roll_gain_regularization import validate_roll_gain_regularization
        validate_roll_gain_regularization(spec["roll_gain_regularization"], valid_tasks=tasks)
    if "pitch_wheel_gain_regularization" in spec:
        from .roll_gain_regularization import validate_pitch_wheel_gain_regularization
        validate_pitch_wheel_gain_regularization(spec["pitch_wheel_gain_regularization"], valid_tasks=tasks)
    if (lcr := spec.get("low_crouch_standup_reset")) is not None:
        if not isinstance(lcr, dict):
            raise ValueError("Invalid low_crouch_standup_reset")
        lcr_tasks = lcr.get("tasks")
        if (not isinstance(lcr_tasks, (list, tuple)) or not lcr_tasks
                or any(t not in tasks for t in lcr_tasks)):
            raise ValueError("Invalid low_crouch_standup_reset.tasks")
        frac = lcr.get("fraction", -1.)
        if not isinstance(frac, (int, float)) or isinstance(frac, bool) or not 0. < float(frac) <= 1.:
            raise ValueError("Invalid low_crouch_standup_reset.fraction")
        def _pair(name, lo_lim, hi_lim):
            rng = lcr.get(name)
            if (not isinstance(rng, (list, tuple)) or len(rng) != 2
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                               and math.isfinite(v) for v in rng)
                    or not lo_lim <= float(rng[0]) <= float(rng[1]) <= hi_lim):
                raise ValueError(f"Invalid low_crouch_standup_reset.{name}")
        _pair("leg_length_range_m", 0.1618, 0.3776)
        _pair("leg_angle_range_rad", -1.5, 1.5)
        _pair("pitch_range_deg", -30., 30.)
        if (not isinstance(lcr.get("zero_initial_velocity", True), bool)
                or not isinstance(lcr.get("immediate_position_hold", True), bool)):
            raise ValueError("Invalid low_crouch_standup_reset boolean flags")
        if "height_preset_fraction" in lcr or "height_presets_m" in lcr:
            hpf = lcr.get("height_preset_fraction", 0.)
            hp = lcr.get("height_presets_m", ())
            if (not isinstance(hpf, (int, float)) or isinstance(hpf, bool) or not 0. <= float(hpf) <= 1.
                    or not isinstance(hp, (list, tuple)) or (hpf > 0. and not hp)
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                               and math.isfinite(v) and 0.2 <= float(v) <= 0.45 for v in hp)):
                raise ValueError("Invalid low_crouch_standup_reset height presets")
    return spec


def quota_counts(count, spec):
    validate(spec)
    tasks = tasks_for(spec)
    if count < spec["sampling"]["minimum_envs"]:
        raise ValueError("Mixed task population is too small to cover every quota")
    exact = [count*spec["task_fractions"][name] for name in tasks]
    result = [math.floor(x) for x in exact]
    order = sorted(range(len(tasks)), key=lambda i: (-(exact[i]-result[i]), i))
    for i in order[:count-sum(result)]:
        result[i] += 1
    if min(result) < 1:
        raise ValueError("Every task requires at least one environment")
    return dict(zip(tasks, result))


def jump_timing(apex, j):
    """Release velocity, push duration and request-to-apex time of the time-only reference."""
    release_v = (2*9.81*(apex-j["release_height_m"])).sqrt()
    push = 2*(j["release_height_m"]-j["crouch_height_m"])/release_v
    return release_v, push, j["crouch_seconds"]+push+release_v/9.81


def step_profile(rise, spec):
    """Time-only step-jump reference for a declared rise (tensor, m).

    The front/rear armor sits 0.143 m below the root, 0.29 m ahead of the
    axle, so it reaches the face first. Raise the stance until it clears the
    rise, crouch only as far as it stays clear, push from near-full extension
    and require the apex that lets tucked wheels pass over the edge.
    """
    j, s = spec["jump"], spec["platform"]["step_reference"]
    standing = j["standing_height_m"]
    armor = rise+s["armor_below_root_m"]
    stance = (armor+s["stance_margin_m"]).clamp(min=standing, max=s["max_stance_m"])
    crouch = (armor+s["crouch_margin_m"]).clamp(min=j["crouch_height_m"])
    crouch = torch.minimum(crouch, stance)
    release = torch.maximum(torch.full_like(rise, j["release_height_m"]),
        (crouch+s["push_stroke_m"]).clamp(max=s["max_release_m"]))
    apex = torch.maximum(torch.maximum(torch.full_like(rise, s["apex_min_m"]), release+.02),
        rise+s["apex_above_rise_m"])
    raised = stance > standing+1e-6
    raise_s = torch.where(raised, s["raise_seconds"], 0.)
    hold_s = torch.where(raised, s["hold_seconds"], 0.)
    crouch_s = (j["crouch_seconds"]*(stance-crouch)/(standing-j["crouch_height_m"])).clamp(
        min=s["min_crouch_seconds"], max=j["crouch_seconds"])
    release_v = (2*9.81*(apex-release)).sqrt()
    push = 2*(release-crouch)/release_v
    return dict(stance=stance, crouch=crouch, release=release, apex=apex, raise_s=raise_s,
                hold_s=hold_s, crouch_s=crouch_s, release_v=release_v,
                to_apex=raise_s+hold_s+crouch_s+push+release_v/9.81)


def validate_mastery_curriculum(mc):
    if not isinstance(mc, dict):
        raise ValueError("jump.mastery_curriculum must be a dict")
    for key in ("tau_episodes", "min_episodes"):
        if not math.isfinite(float(mc.get(key, 0.))) or float(mc[key]) <= 0.:
            raise ValueError("Invalid mastery_curriculum." + key)
    for key in ("min_update", "hold_updates", "stage1_ramp_updates", "stage2_ramp_updates"):
        val = mc.get(key)
        if type(val) is not int or val < (0 if key == "min_update" else 1):
            raise ValueError("Invalid mastery_curriculum." + key)
    for key in ("stage1_flown_min", "stage2_tuck_min", "stage2_basic_success_min", "stage2_min_stage1_progress"):
        val = float(mc.get(key, -1.))
        if not math.isfinite(val) or not 0. <= val <= 1.:
            raise ValueError("Invalid mastery_curriculum." + key)
    vz_min = float(mc.get("stage1_release_vz_min", -1.))
    if not math.isfinite(vz_min) or not 0. <= vz_min <= 4.0:
        raise ValueError("Invalid mastery_curriculum.stage1_release_vz_min")
    fb = mc.get("stage2_fallback_updates")
    if fb is not None and (type(fb) is not int or fb < 1):
        raise ValueError("Invalid mastery_curriculum.stage2_fallback_updates")
    return mc


class JumpMasteryState:
    """Episode-count-weighted mastery gate for progressive active-jump curriculum."""

    def __init__(self, cfg, *, evaluation=False):
        self.cfg = validate_mastery_curriculum(cfg)
        self.evaluation = bool(evaluation)
        self.completed_total = 0.0
        self.flown_ema = 0.0
        self.release_vz_ema = 0.0
        self.tuck_held_ema = 0.0
        self.basic_success_ema = 0.0
        self.stage = 2 if self.evaluation else 0
        self.stage1_streak = 0
        self.stage2_streak = 0
        self.stage1_unlock_update = 0 if self.evaluation else None
        self.stage2_unlock_update = 0 if self.evaluation else None
        self.stage1_progress = 1.0 if self.evaluation else 0.0
        self.stage2_progress = 1.0 if self.evaluation else 0.0
        self._prev = dict(completed=0.0, flown=0.0, release_vz=0.0, tuck_held=0.0, succeeded=0.0)

    def observe_totals(self, update: int, totals_jump: dict | None):
        if self.evaluation or not totals_jump:
            return
        cur = {
            k: float(totals_jump[k].item() if isinstance(totals_jump[k], torch.Tensor) else totals_jump[k])
            for k in ("completed", "flown", "release_vz", "tuck_held", "succeeded")
            if k in totals_jump
        }
        if "completed" not in cur:
            return
        d_comp = max(0.0, cur["completed"] - self._prev["completed"])
        d_flown = max(0.0, cur.get("flown", 0.0) - self._prev["flown"])
        d_vz = max(0.0, cur.get("release_vz", 0.0) - self._prev["release_vz"])
        d_tuck = max(0.0, cur.get("tuck_held", 0.0) - self._prev["tuck_held"])
        d_succ = max(0.0, cur.get("succeeded", 0.0) - self._prev["succeeded"])
        for k, val in cur.items():
            self._prev[k] = val

        tau = float(self.cfg["tau_episodes"])
        if d_comp > 0.0:
            self.completed_total += d_comp
            w = 1.0 - math.exp(-d_comp / tau)
            self.flown_ema = (1.0 - w) * self.flown_ema + w * (d_flown / d_comp)
            self.tuck_held_ema = (1.0 - w) * self.tuck_held_ema + w * (d_tuck / d_comp)
            self.basic_success_ema = (1.0 - w) * self.basic_success_ema + w * (d_succ / d_comp)
        if d_flown > 0.0:
            wf = 1.0 - math.exp(-d_flown / max(0.5 * tau, 1.0))
            self.release_vz_ema = (1.0 - wf) * self.release_vz_ema + wf * (d_vz / d_flown)

        hold = int(self.cfg["hold_updates"])
        if self.stage == 0:
            ready1 = (
                update >= int(self.cfg["min_update"])
                and self.completed_total >= float(self.cfg["min_episodes"])
                and self.flown_ema >= float(self.cfg["stage1_flown_min"])
                and self.release_vz_ema >= float(self.cfg["stage1_release_vz_min"])
            )
            self.stage1_streak = (self.stage1_streak + 1) if ready1 else max(0, self.stage1_streak - 1)
            if self.stage1_streak >= hold:
                self.stage = 1
                self.stage1_unlock_update = int(update)
        if self.stage >= 1 and self.stage1_unlock_update is not None:
            self.stage1_progress = min(
                max((update - self.stage1_unlock_update) / float(self.cfg["stage1_ramp_updates"]), 0.0), 1.0)
        if self.stage == 1:
            ready2 = (
                self.stage1_progress >= float(self.cfg["stage2_min_stage1_progress"])
                and self.tuck_held_ema >= float(self.cfg["stage2_tuck_min"])
                and self.basic_success_ema >= float(self.cfg["stage2_basic_success_min"])
            )
            fb = self.cfg.get("stage2_fallback_updates")
            if (not ready2 and fb is not None and self.stage1_unlock_update is not None
                    and (update - self.stage1_unlock_update) >= int(fb)
                    and self.flown_ema >= 0.85 and self.tuck_held_ema >= 0.35):
                ready2 = True
            self.stage2_streak = (self.stage2_streak + 1) if ready2 else max(0, self.stage2_streak - 1)
            if self.stage2_streak >= hold:
                self.stage = 2
                self.stage2_unlock_update = int(update)
        if self.stage >= 2 and self.stage2_unlock_update is not None:
            self.stage2_progress = min(
                max((update - self.stage2_unlock_update) / float(self.cfg["stage2_ramp_updates"]), 0.0), 1.0)

    def stage_row_index(self, num_stages: int) -> int:
        if num_stages <= 1 or self.stage == 0:
            return 0
        if self.stage == 1:
            return 1 if self.stage1_progress < 0.5 else min(2, num_stages - 1)
        return min(3, num_stages - 1) if self.stage2_progress < 0.5 else (num_stages - 1)

    def strict_push(self) -> float:
        return 0.5 * self.stage1_progress + 0.5 * min(self.stage2_progress / 0.7, 1.0)

    def fast_jump_progress(self) -> float:
        if self.stage < 2 or self.stage2_progress < 0.25:
            return 0.0
        return min(max((self.stage2_progress - 0.25) / 0.75, 0.0), 1.0)

    def high_jump_progress(self) -> float:
        if self.stage < 2 or self.stage2_progress < 0.35:
            return 0.0
        return min(max((self.stage2_progress - 0.35) / 0.65, 0.0), 1.0)

    def state_dict(self) -> dict:
        return dict(
            completed_total=self.completed_total, flown_ema=self.flown_ema,
            release_vz_ema=self.release_vz_ema, tuck_held_ema=self.tuck_held_ema,
            basic_success_ema=self.basic_success_ema, stage=self.stage,
            stage1_streak=self.stage1_streak, stage2_streak=self.stage2_streak,
            stage1_unlock_update=self.stage1_unlock_update, stage2_unlock_update=self.stage2_unlock_update,
            stage1_progress=self.stage1_progress, stage2_progress=self.stage2_progress,
            prev=dict(self._prev),
        )

    def load_state_dict(self, state: dict):
        if self.evaluation:
            return
        for key in ("completed_total", "flown_ema", "release_vz_ema", "tuck_held_ema",
                    "basic_success_ema", "stage1_progress", "stage2_progress"):
            setattr(self, key, float(state[key]))
        for key in ("stage", "stage1_streak", "stage2_streak"):
            setattr(self, key, int(state[key]))
        self.stage1_unlock_update = None if state["stage1_unlock_update"] is None else int(state["stage1_unlock_update"])
        self.stage2_unlock_update = None if state["stage2_unlock_update"] is None else int(state["stage2_unlock_update"])
        self._prev = {k: float(v) for k, v in state["prev"].items()}

    def metrics(self) -> dict:
        return {
            "JumpCurriculum/stage": float(self.stage),
            "JumpCurriculum/stage1_progress": float(self.stage1_progress),
            "JumpCurriculum/stage2_progress": float(self.stage2_progress),
            "JumpCurriculum/flown_ema": float(self.flown_ema),
            "JumpCurriculum/release_vz_ema_m_s": float(self.release_vz_ema),
            "JumpCurriculum/tuck_held_ema": float(self.tuck_held_ema),
            "JumpCurriculum/basic_success_ema": float(self.basic_success_ema),
            "JumpCurriculum/stage1_streak": float(self.stage1_streak),
            "JumpCurriculum/stage2_streak": float(self.stage2_streak),
        }


class TaskSchedule:
    """One fixed task per lane; resets cannot overwrite another task's quota."""
    def __init__(self, count, device, seed, spec):
        self.spec, self.device = validate(spec), device
        self.tasks = tasks_for(spec)
        self.generator = torch.Generator(device=device).manual_seed(int(seed)+54173)
        counts = quota_counts(count, spec)
        roles = torch.cat([torch.full((counts[n],), i, device=device, dtype=torch.long)
                           for i, n in enumerate(self.tasks)])
        self.role = roles[torch.randperm(count, device=device, generator=self.generator)]
        # V9 lanes are immutable. Reuse read-only masks instead of launching
        # repeated GPU comparisons in every physics observer. Legacy profiles
        # retain their original allocation/query behavior and command streams.
        self._task_masks = ({name:self.role == i for i,name in enumerate(self.tasks)}
                            if "step_down" in self.tasks else None)
        self.task_counts = (torch.tensor(list(counts.values()),device=device,dtype=torch.float32)
                            if self._task_masks is not None else None)
        self.commands = torch.zeros(count, 3, device=device)
        self.height = torch.full((count,), spec["jump"]["standing_height_m"], device=device)
        self.pre_jump_height = torch.full((count,), spec["jump"]["standing_height_m"], device=device)
        self.next_sample = torch.zeros(count, device=device)
        if "correction_fraction" in spec.get("arc_commands", {}):
            self.arc_yaw = torch.zeros_like(self.height)
            self.arc_entry = torch.zeros_like(self.height)
            self.arc_exit = torch.zeros_like(self.height)
        self.spin_course = None
        if "spin_course" in spec:
            from .spin_course import SpinCourse
            self.spin_course = SpinCourse(self)
        self.delay = torch.zeros_like(self.height)
        self.apex = torch.zeros_like(self.height)
        if "fast_forward_jump" in spec:
            self.fast_jump_vx = torch.zeros_like(self.height)
        if "high_jump" in spec:
            self.high_jump = torch.zeros_like(self.apex, dtype=torch.bool)
            self.high_progress = torch.zeros_like(self.apex)
        self.drop = torch.zeros_like(self.height)
        self.wave_phase = torch.zeros_like(self.height)
        self.wave_active = torch.zeros(count, device=device, dtype=torch.bool)
        self.wave_freq_hz = torch.full((count,), float(spec["sampling"]["height_wave_hz"]), device=device)
        self.handover_active = torch.zeros(count, device=device, dtype=torch.bool)
        self.handover_duration = torch.full((count,), float(spec["jump"]["outcome_seconds"]), device=device)
        self.post_jump_commands = torch.zeros(count, 3, device=device)
        self.post_jump_height = torch.full((count,), spec["jump"]["standing_height_m"], device=device)
        self.standup_active = None
        self.standup_leg_length = None
        self.standup_leg_angle = None
        self.standup_pitch_rad = None
        self.standup_immediate = None
        if "low_crouch_standup_reset" in spec:
            self.standup_active = torch.zeros(count, device=device, dtype=torch.bool)
            self.standup_leg_length = torch.zeros(count, device=device)
            self.standup_leg_angle = torch.zeros(count, device=device)
            self.standup_pitch_rad = torch.zeros(count, device=device)
            self.standup_immediate = torch.zeros(count, device=device, dtype=torch.bool)
        self.update = 0
        self.mastery = (
            JumpMasteryState(spec["jump"]["mastery_curriculum"], evaluation=bool(spec.get("evaluation")))
            if "mastery_curriculum" in spec["jump"] else None
        )
        self.has_platform = "platform" in self.tasks
        self.step_up = "step_up" in spec.get("platform", {})
        if self.has_platform:
            # Lane geometry is fixed at scene construction: one static box per
            # platform lane, its height cycled from the contract list by rank.
            p = spec["platform"]
            lane = self.mask("platform")
            self.platform_rank = torch.where(lane, lane.long().cumsum(0)-1, -1)
            heights = torch.tensor(p["lane_heights_m"], device=device)
            self.rise = torch.where(lane, heights[self.platform_rank.clamp_min(0) % len(heights)], 0.)
            self.mode = torch.full((count,), FLAT, device=device, dtype=torch.long)
            self.platform_speed = torch.zeros_like(self.height)
            self.trigger_distance = torch.full_like(self.height, 1e9)
            self.odometry = torch.zeros_like(self.height)
            self.start_x = torch.zeros_like(self.height)
            if self.step_up:
                self.step_up_practice = torch.zeros_like(self.mode)
                self.practice_leg_reach = torch.zeros_like(self.height)
                self.practice_wheel_gap = torch.zeros_like(self.height)
            self.height_limit = 0.
            # Per-lane time-only reference; flat-jump constants except on
            # step-up episodes (see step_profile).
            j = spec["jump"]
            self.ref_stance = torch.full_like(self.height, j["standing_height_m"])
            self.ref_crouch = torch.full_like(self.height, j["crouch_height_m"])
            self.ref_release = torch.full_like(self.height, j["release_height_m"])
            self.ref_raise_s = torch.zeros_like(self.height)
            self.ref_hold_s = torch.zeros_like(self.height)
            self.ref_crouch_s = torch.full_like(self.height, j["crouch_seconds"])
        self.terrain = None
        if "step_down" in self.tasks:
            from .terrain_curriculum import TerrainSchedule
            self.terrain = TerrainSchedule(self)
        self.reset(torch.arange(count, device=device), 0)

    def mask(self, name):
        if name not in self.tasks:
            return torch.zeros_like(self.role, dtype=torch.bool)
        if self._task_masks is not None:
            return self._task_masks[name]
        return self.role == self.tasks.index(name)

    def requesters(self):
        """Select the jump requests while preserving cached task memberships."""
        selected = self.mask("jump")
        if self.has_platform and not self.step_up:
            selected = selected | self.mask("platform")
        if self.terrain is not None:
            from .terrain_curriculum import JUMP
            selected = selected | (self.mask("slope") & (self.terrain.mode == JUMP))
        return selected

    def random(self, count):
        return torch.rand(count, device=self.device, generator=self.generator)

    def moving_ramp(self):
        moving = self.spec["jump"].get("moving_jump")
        if not moving:
            return 1.
        if self.mastery is not None:
            return self.mastery.stage2_progress
        return min(max((self.update-moving["start_update"])/
            (moving["full_update"]-moving["start_update"]), 0.), 1.)

    def platform_height_limit(self, update):
        u = self.spec["platform"]["unlock"]
        if update < u["start_update"]:
            return 0.
        progress = min(max((update-u["start_update"])/max(u["full_update"]-u["start_update"], 1), 0.), 1.)
        return u["start_height_m"]+progress*(u["final_height_m"]-u["start_height_m"])

    def crouch_timing(self):
        """External-command-only crouch target height and duration per lane."""
        j = self.spec["jump"]
        profile = j.get("crouch_profile")
        if profile is None:
            return j["crouch_height_m"], j["crouch_seconds"]
        start_h = self.pre_jump_height
        crouch_h = torch.full_like(start_h, j["crouch_height_m"])
        if profile.get("hold_below_crouch", True):
            crouch_h = torch.minimum(start_h, crouch_h)
        extra = (start_h - j["standing_height_m"]).clamp_min(0.) * float(profile["extra_seconds_per_m"])
        crouch_s = torch.full_like(start_h, j["crouch_seconds"]) + extra
        return crouch_h, crouch_s

    def reset(self, ids, update):
        j = self.spec["jump"]
        self.update = update
        progress = (self.mastery.stage1_progress if self.mastery is not None
                    else min(max(update/j["difficulty_full_update"], 0.), 1.))
        def sample(key):
            low, high = [a+(b-a)*progress for a, b in zip(j[key+"_start_m"], j[key+"_final_m"])]
            return low+(high-low)*self.random(len(ids))
        self.apex[ids] = sample("apex")
        if high := self.spec.get("high_jump"):
            start, end = high["ramp"]
            low, top = high["apex_m"]
            if self.spec.get("evaluation"):
                chosen = self.apex[ids] >= top-1.e-6
                fraction = 1.
            elif self.mastery is not None:
                active_high = self.mastery.stage >= 2 and self.mastery.stage2_progress >= 0.35
                fraction = self.mastery.high_jump_progress()
                chosen = (self.random(len(ids)) < high["fraction"]) & active_high
            else:
                fraction = min(1., max(0., (update-start)/(end-start)))
                chosen = (self.random(len(ids)) < high["fraction"]) & (update >= start)
            selected = chosen & self.mask("jump")[ids]
            self.high_jump[ids] = selected
            self.high_progress[ids] = fraction
            self.apex[ids] = torch.where(selected, low+(top-low)*fraction, self.apex[ids])
        self.drop[ids] = sample("air_clearance")
        low, high = j["request_delay_s"]
        self.delay[ids] = low+(high-low)*self.random(len(ids))
        self.wave_phase[ids] = 2*math.pi*self.random(len(ids))
        self.next_sample[ids] = 0.
        if self.spin_course is not None:
            self.spin_course.reset(ids)
        self.pre_jump_height[ids] = j["standing_height_m"]
        if (pre_range := j.get("pre_jump_height_range_m")) is not None:
            if self.mastery is not None:
                pre_enabled = self.mastery.stage >= 1
                frac = self.mastery.stage1_progress
            else:
                start_u = j.get("pre_jump_height_start_update", 0)
                pre_enabled = update >= start_u
                if (full_u := j.get("pre_jump_height_full_update")) is not None and full_u > start_u:
                    frac = min(max((update - start_u) / (full_u - start_u), 0.), 1.)
                else:
                    frac = 1.
            if pre_enabled:
                jump_ids = ids[self.mask("jump")[ids]]
                if len(jump_ids):
                    p_lo, p_hi = pre_range
                    stand = j["standing_height_m"]
                    p_lo = stand + (p_lo - stand) * frac
                    p_hi = stand + (p_hi - stand) * frac
                    sampled = p_lo + (p_hi - p_lo) * self.random(len(jump_ids))
                    if (hs := j.get("pre_jump_height_sampling")) is not None and not self.spec.get("evaluation"):
                        draw = self.random(len(jump_ids))
                        hb_lo, hb_hi = hs["high_band_m"]
                        eff_lo, eff_hi = max(p_lo, hb_lo), min(p_hi, hb_hi)
                        if eff_hi > eff_lo:
                            high_sample = eff_lo + (eff_hi - eff_lo) * self.random(len(jump_ids))
                            sampled = torch.where(draw < float(hs["high_band_fraction"]), high_sample, sampled)
                        presets = torch.tensor(
                            [min(max(float(v), p_lo), p_hi) for v in hs["presets_m"]],
                            device=self.device, dtype=sampled.dtype)
                        pick_idx = (self.random(len(jump_ids)) * len(presets)).long().clamp_max(len(presets) - 1)
                        sampled = torch.where(draw >= 1. - float(hs["preset_fraction"]), presets[pick_idx], sampled)
                    self.pre_jump_height[jump_ids] = sampled
        self.wave_active[ids] = False
        self.wave_freq_hz[ids] = float(self.spec["sampling"]["height_wave_hz"])
        self.handover_active[ids] = False
        self.handover_duration[ids] = float(j["outcome_seconds"])
        self.post_jump_commands[ids] = 0.
        self.post_jump_height[ids] = j["standing_height_m"]
        if ((pjh := j.get("post_jump_handover")) is not None and not self.spec.get("evaluation")
                and (self.mastery is None or self.mastery.stage >= 1)):
            jump_ids = ids[self.mask("jump")[ids]]
            if len(jump_ids):
                phase = next(row for row in reversed(self.spec["phases"]) if row["start_update"] <= update)
                active_ho = self.random(len(jump_ids)) < float(pjh["fraction"])
                self.handover_active[jump_ids] = active_ho
                d_lo, d_hi = pjh["request_duration_range_s"]
                if "crouch_profile" in j:
                    _, crouch_s = self.crouch_timing()
                    extra_crouch = (crouch_s[jump_ids] - j["crouch_seconds"]).clamp_min(0.)
                    self.handover_duration[jump_ids] = d_lo + (d_hi - d_lo) * self.random(len(jump_ids)) + extra_crouch
                else:
                    self.handover_duration[jump_ids] = d_lo + (d_hi - d_lo) * self.random(len(jump_ids))
                vx_lo = max(float(pjh["vx_range_m_s"][0]), -float(phase["vx_max_m_s"]))
                vx_hi = min(float(pjh["vx_range_m_s"][1]), float(phase["vx_max_m_s"]))
                wz_lo = max(float(pjh["wz_range_rad_s"][0]), -float(phase["yaw_max_rad_s"]))
                wz_hi = min(float(pjh["wz_range_rad_s"][1]), float(phase["yaw_max_rad_s"]))
                h_lo = max(float(pjh["height_range_m"][0]), float(phase["height_range_m"][0]))
                h_hi = min(float(pjh["height_range_m"][1]), float(phase["height_range_m"][1]))
                self.post_jump_commands[jump_ids, 0] = vx_lo + (vx_hi - vx_lo) * self.random(len(jump_ids))
                self.post_jump_commands[jump_ids, 2] = wz_lo + (wz_hi - wz_lo) * self.random(len(jump_ids))
                self.post_jump_height[jump_ids] = h_lo + (h_hi - h_lo) * self.random(len(jump_ids))
        if "fast_forward_jump" in self.spec:
            self._reset_fast_jump(ids, update)
        if (mhw := self.spec.get("moving_height_wave")) is not None:
            motion_mask = torch.zeros(len(ids), device=self.device, dtype=torch.bool)
            for tname in mhw["motion_tasks"]:
                motion_mask |= self.mask(tname)[ids]
            spin_mask = self.mask("spin")[ids]
            u = self.random(len(ids))
            active_wave = (motion_mask & (u < mhw["motion_fraction"])) | (spin_mask & (u < mhw["spin_fraction"]))
            self.wave_active[ids] = active_wave
            f_lo, f_hi = mhw["freq_hz_range"]
            freq = f_lo+(f_hi-f_lo)*self.random(len(ids))
            self.wave_freq_hz[ids] = torch.where(active_wave, freq, float(self.spec["sampling"]["height_wave_hz"]))
        if self.has_platform:
            self._reset_platform(ids[self.mask("platform")[ids]], update)
        if self.terrain is not None:
            self.terrain.reset(ids, update)
        if self.standup_active is not None:
            lcr = self.spec["low_crouch_standup_reset"]
            self.standup_active[ids] = False
            self.standup_immediate[ids] = False
            if not self.spec.get("evaluation"):
                lane_mask = torch.zeros(len(ids), device=self.device, dtype=torch.bool)
                for tname in lcr["tasks"]:
                    lane_mask |= self.mask(tname)[ids]
                chosen = lane_mask & (self.random(len(ids)) < float(lcr["fraction"]))
                selected = ids[chosen]
                if len(selected):
                    l_lo, l_hi = lcr["leg_length_range_m"]
                    a_lo, a_hi = lcr["leg_angle_range_rad"]
                    p_lo, p_hi = lcr["pitch_range_deg"]
                    self.standup_active[selected] = True
                    self.standup_leg_length[selected] = l_lo + (l_hi - l_lo) * self.random(len(selected))
                    self.standup_leg_angle[selected] = a_lo + (a_hi - a_lo) * self.random(len(selected))
                    self.standup_pitch_rad[selected] = (
                        (p_lo + (p_hi - p_lo) * self.random(len(selected))) * (math.pi / 180.)
                    )
                    self.standup_immediate[selected] = bool(lcr.get("immediate_position_hold", True))
        evaluation = self.spec.get("evaluation")
        if evaluation:
            selected = ids[self.mask(evaluation["target"])[ids]]
            cell = evaluation["cell"]
            self.height[selected] = cell["height"]
            self.pre_jump_height[selected] = cell["height"]
            self.wave_active[selected] = False
            if self.standup_active is not None and cell.get("standup_leg_length_m") is not None:
                self.standup_active[selected] = True
                self.standup_leg_length[selected] = float(cell["standup_leg_length_m"])
                self.standup_leg_angle[selected] = float(cell.get("standup_leg_angle_rad", 0.0))
                self.standup_pitch_rad[selected] = math.radians(float(cell.get("standup_pitch_deg", 0.0)))
                self.standup_immediate[selected] = bool(
                    self.spec["low_crouch_standup_reset"].get("immediate_position_hold", True)
                )
            if self.terrain is not None:
                if "yaw_deg" in cell and cell["task"] != "bump":
                    self.terrain.yaw[selected] = math.radians(cell["yaw_deg"])
                if "rpm" in cell:
                    self.terrain.sign[selected] = 1. if cell["rpm"] >= 0 else -1.
                if cell.get("mode") == "jump":
                    from .terrain_curriculum import JUMP
                    self.terrain.mode[selected] = JUMP
                    a,b = self.spec["slope"]["jump"]["request_delay_s"]
                    self.delay[selected] = a+(b-a)*self.random(len(selected))
                    self.terrain.speed[selected] = cell["speed"]

    def _reset_fast_jump(self, ids, update):
        cfg = self.spec["fast_forward_jump"]
        self.fast_jump_vx[ids] = 0.
        lanes = ids[self.mask("jump")[ids]]
        if not len(lanes):
            return
        evaluation = self.spec.get("evaluation")
        if evaluation:
            command = evaluation["cell"].get("command")
            if evaluation["target"] != "jump" or command is None or not evaluation["cell"].get("fast_forward"):
                return
            self.fast_jump_vx[lanes] = command[0]
        else:
            if self.mastery is not None:
                if self.mastery.stage < 2 or self.mastery.stage2_progress < 0.25:
                    return
                progress = self.mastery.fast_jump_progress()
            else:
                start, end = cfg["ramp"]
                if update < start:
                    return
                progress = min(1., (update-start)/(end-start))
            low, high = cfg["speed_start_m_s"], cfg["speed_final_m_s"]
            ceiling = low+(high-low)*progress
            lanes = lanes[self.random(len(lanes)) < cfg["fraction"]]
            draw = self.random(len(lanes))
            speed = low+(ceiling-low)*self.random(len(lanes))
            speed = torch.where(draw < cfg["focus_fraction"],
                                min(ceiling, cfg["focus_speed_m_s"]), speed)
            speed = torch.where(draw >= 1.-cfg["ceiling_fraction"], ceiling, speed)
            self.fast_jump_vx[lanes] = speed
        lo, hi = cfg["runup_s"]
        self.delay[lanes] = lo+(hi-lo)*self.random(len(lanes))
        # Keep the speed command throughout the jump and recovery interval.
        self.handover_active[lanes] = False

    def _reset_platform(self, ids, update):
        """Episode mode, speed, reference, run-up and start pose; terrain never drives the request."""
        if not len(ids):
            return
        p, j = self.spec["platform"], self.spec["jump"]
        n = len(ids)
        self.height_limit = self.platform_height_limit(update)
        unlocked = self.rise[ids] <= self.height_limit+1e-6
        if self.step_up:
            from .step_up import FULL_ASCENT, GROUND_RECOVERY, HIP_RECOVERY, KNEE_RECOVERY

            lo, hi = p["speed_range_m_s"]
            self.platform_speed[ids] = lo+(hi-lo)*self.random(n)
            lo, hi = p["start_distance_m"]
            draw = self.random(n)
            practice = p["recovery_practice"]
            progress = min(update/self.spec["total_updates"], 1.)
            early_near, late_near = p["near_start_fraction"]
            use_near = self.random(n) < early_near+(late_near-early_near)*progress
            near_lo, near_hi = p["near_start_distance_m"]
            distance = torch.where(use_near, near_lo+(near_hi-near_lo)*draw, lo+(hi-lo)*draw)
            fraction = practice["start_fraction"]+(practice["final_fraction"]-practice["start_fraction"])*progress
            rehearse = (update >= practice["enable_update"]) & (self.random(n) < fraction)
            start_deck, end_deck = practice["deck_ramp_updates"]
            deck_progress = min(max((update-start_deck)/max(end_deck-start_deck, 1), 0.), 1.)
            deck = self.random(n) < deck_progress*(1.-practice["ground_final_fraction"])
            ground = rehearse & ~deck
            flex = self.random(n) < practice["knee_practice_fraction"]
            suffix = torch.where(ground, GROUND_RECOVERY, torch.where(flex, KNEE_RECOVERY, HIP_RECOVERY))
            self.step_up_practice[ids] = torch.where(rehearse, suffix, FULL_ASCENT)
            lo, hi = practice["chassis_past_edge_m"]
            depth_draw = self.random(n)
            hip_lo, hip_hi = practice["hip_chassis_past_edge_m"]
            past_edge = torch.where(flex, lo+(hi-lo)*depth_draw, hip_lo+(hip_hi-hip_lo)*depth_draw)
            from_edge = torch.where(unlocked, -distance, -p["flat_offset_m"])
            offset = torch.where(rehearse & deck, past_edge, from_edge)
            self.start_x[ids] = p["near_edge_x_m"]+torch.where(ground, -p["flat_offset_m"], offset)
            lo, hi = practice["wheel_above_belly_m"]
            self.practice_wheel_gap[ids] = lo+(hi-lo)*self.random(n)
            swept_lo,swept_hi = practice["swept_leg_reach_m"]
            folded_lo,folded_hi = practice["folded_leg_reach_m"]
            reach_draw = self.random(n)
            self.practice_leg_reach[ids] = torch.where(flex | ground, swept_lo+(swept_hi-swept_lo)*reach_draw,
                                                       folded_lo+(folded_hi-folded_lo)*reach_draw)
            self.mode[ids] = torch.where(unlocked | rehearse, OVER, FLAT)
            return
        over = self.random(n) < p["over_fraction"]
        mode = torch.where(unlocked, torch.where(over, OVER, DRIVE_OFF), FLAT)
        low, high = p["speed_range_m_s"]
        speed = low+(high-low)*self.random(n)
        a, b = p["runup_seconds"]
        runup = speed*(a+(b-a)*self.random(n))
        jitter = speed*p["timing_jitter_s"]*(2*self.random(n)-1)
        lo, hi = p["drive_off_start_m"]
        before_far = lo+(hi-lo)*self.random(n)
        step = step_profile(self.rise[ids], self.spec)
        is_over = mode == OVER
        near, wheel = p["near_edge_x_m"], p["wheel_center_offset_x_m"]
        # At the reference apex the wheel centre is half a radius before the
        # near face; the raised stance has already carried the armor over it.
        over_x = near-.5*j["wheel_radius_m"]-wheel-speed*step["to_apex"]-runup+jitter
        self.start_x[ids] = torch.where(is_over, over_x,
            torch.where(mode == DRIVE_OFF, near+p["length_m"]-wheel-before_far, near-p["flat_offset_m"]))
        # Step-up: odometry run-up. Locked lanes keep the time-based flat-jump
        # request already sampled in reset(); drive-off never requests.
        self.trigger_distance[ids] = torch.where(is_over, runup, 1e9)
        self.delay[ids] = torch.where(mode == FLAT, self.delay[ids], 1e3)
        self.mode[ids] = mode
        self.platform_speed[ids] = speed
        self.apex[ids] = torch.where(is_over, step["apex"], self.apex[ids])
        for name in ("stance", "crouch", "release", "raise_s", "hold_s", "crouch_s"):
            flat = {"stance": j["standing_height_m"], "crouch": j["crouch_height_m"],
                    "release": j["release_height_m"], "raise_s": 0., "hold_s": 0.,
                    "crouch_s": j["crouch_seconds"]}[name]
            getattr(self, "ref_"+name)[ids] = torch.where(is_over, step[name], flat)
        self.odometry[ids] = 0.

    def advance_platform_requests(self, age, distance):
        """Explicit step-up request from wheel odometry along the commanded run-up.

        A lane that has not covered its run-up by the deadline is requested
        anyway, so standing still never avoids the step-up outcome.
        """
        if not self.has_platform or self.step_up:
            return
        over = self.mask("platform") & (self.mode == OVER)
        self.odometry += torch.where(over, distance, 0.)
        fire = over & (self.delay > 999.) & ((self.odometry >= self.trigger_distance)
            | (age >= self.spec["platform"]["request_deadline_s"]))
        self.delay = torch.where(fire, age, self.delay)

    def support_height(self, xy):
        """Ground height under env-local points (..., 2); reward/acceptance only."""
        if not self.has_platform:
            if self.terrain is not None:
                return self.terrain.support_height(xy)
            return torch.zeros(xy.shape[:-1], device=xy.device)
        p = self.spec["platform"]
        near = p["near_edge_x_m"]
        inside = ((xy[..., 0] >= near) & (xy[..., 0] <= near+p["length_m"])
                  & (xy[..., 1].abs() <= .5*p["width_m"]))
        rise = self.rise.reshape(-1, *([1]*(xy.dim()-2)))
        lane = self.mask("platform").reshape_as(rise)
        value = torch.where(inside & lane, rise, 0.)
        if self.terrain is not None:
            value = value+self.terrain.support_height(xy)
        return value

    def update_commands(self, age, phase):
        due = age >= self.next_sample
        if self.terrain is not None:
            due &= ~self.terrain.terrain_lane
        ids = due.nonzero().flatten()
        if len(ids):
            index = self.tasks.index
            r = self.role[ids]
            n, vmax, yawmax = len(ids), phase["vx_max_m_s"], phase["yaw_max_rad_s"]
            speed = .1+(max(vmax, .1)-.1)*self.random(n)
            low = self.random(n) < self.spec["sampling"]["low_speed_probability"]
            lo, hi = self.spec["sampling"]["low_speed_range_m_s"]
            speed = torch.where(low, lo+(min(hi, vmax)-lo)*self.random(n), speed)
            cmd = torch.zeros(n, 3, device=self.device)
            cmd[:, 0] = torch.where(r == index("forward"), speed, 0.)
            cmd[:, 0] = torch.where(r == index("reverse"), -speed, cmd[:, 0])
            # Alternate signs by lane and sample generation, preserving both
            # directions even when a task contains only one or two lanes.
            generation = torch.floor(age[ids]/self.spec["sampling"]["command_hold_seconds"]).long()
            sign = torch.where((ids+generation) % 2 == 0, 1., -1.)
            turn = r == index("turn")
            travel_sign = torch.where((ids//2+generation//2) % 2 == 0, 1., -1.)
            cmd[:, 0] = torch.where(turn, travel_sign*.2, cmd[:, 0])
            cmd[:, 2] = torch.where(turn, sign*(.25+max(yawmax-.25, 0.)*self.random(n)), 0.)
            dash = r == index("dash")
            dash_sign = torch.where((ids+generation//2) % 2 == 0, 1., -1.)
            sprint = generation % 2 == 0
            cmd[:, 0] = torch.where(dash & sprint, dash_sign*vmax*(.75+.25*self.random(n)), cmd[:, 0])
            spin = r == index("spin")
            spin_cfg = self.spec.get("spin_curriculum")
            if spin_cfg is not None:
                completed = phase.get("completed_update", phase["start_update"])
                ramp = spin_cfg["ramp"]
                progress = min(max((completed-ramp[0])/max(ramp[1]-ramp[0], 1), 0.), 1.)
                # Keep the early balance course. Once the ramp starts, V31 anchors
                # interpolation to a fixed speed independent of ordinary yaw phases.
                start = spin_cfg.get("start_rad_s", yawmax) if completed >= ramp[0] else yawmax
                spinmax = max(start, start+(spin_cfg["max_rad_s"]-start)*progress)
                low_frac = spin_cfg["min_fraction"]
                cmd[:, 2] = torch.where(spin, sign*spinmax*(low_frac+(1.-low_frac)*self.random(n)), cmd[:, 2])
            else:
                # Retain the original late-course spin range, including 100 rpm.
                spin_starts = self.spec["special_mode_starts"]
                spinmax = 4.5*math.pi if phase.get("completed_update", 0) >= spin_starts["spin_mid"] else yawmax
                if phase["start_update"] >= spin_starts["spin_low"]:
                    spinmax = max(spinmax, 3.25*math.pi)
                cmd[:, 2] = torch.where(spin, sign*spinmax*(.5+.5*self.random(n)), cmd[:, 2])
            arc = self.spec.get("arc_commands")
            if arc:
                # Arcs: the same speed samples plus a yaw rate whose centripetal
                # acceleration stays below the configured wheel-slip margin.
                lanes = (r == index("forward")) | (r == index("reverse")) | dash
                vx = cmd[:, 0].abs()
                cap = arc["max_centripetal_m_s2"]
                limit = torch.minimum(torch.full_like(vx, yawmax), cap/vx.clamp_min(1e-3))
                turn_draw = self.random(n)
                pick = (lanes & (turn_draw < arc["probability"]) & (vx >= arc["min_speed_m_s"])
                        & (limit > arc["min_yaw_rad_s"]))
                yaw_sign = torch.where(self.random(n) < .5, 1., -1.)
                yaw_draw = self.random(n)
                yaw_low = arc["min_yaw_rad_s"]
                yaw = yaw_sign*(yaw_low+(limit-yaw_low).clamp_min(0.)*yaw_draw)
                fast = arc.get("fast")
                if fast is not None and vmax >= fast["minimum_phase_vx_m_s"]:
                    p = arc["probability"]*fast["conditional_probability"]
                    fraction = fast["speed_fraction_min"]
                    fast_vx = vmax*(fraction+(1.-fraction)*(turn_draw/p).clamp_max(1.))
                    fast_limit = torch.minimum(torch.full_like(vx, yawmax), cap/fast_vx)
                    fast_pick = pick & ~low & (turn_draw < p) & (fast_limit > yaw_low)
                    lateral = fast["lateral_fraction_min"]
                    fast_yaw = yaw_sign*(yaw_low+(fast_limit-yaw_low)*(lateral+(1.-lateral)*yaw_draw))
                    cmd[:, 0] = torch.where(fast_pick, cmd[:, 0].sign()*fast_vx, cmd[:, 0])
                    yaw = torch.where(fast_pick, fast_yaw, yaw)
                if "correction_fraction" in arc:
                    correction = self.random(n) < arc["correction_fraction"]
                    if "brief_tap_fraction" in arc:
                        tap = correction & (self.random(n) < arc["brief_tap_fraction"])
                        trim = correction & ~tap
                    else:
                        tap = torch.zeros_like(correction)
                        trim = correction
                    small = .35*(.25+.75*self.random(n))
                    small = torch.minimum(small, arc["correction_max_m_s2"]/cmd[:, 0].abs().clamp_min(.1))
                    yaw = torch.where(trim, yaw.sign()*small, yaw)
                    self.arc_yaw[ids] = torch.where(pick, yaw, 0.)
                    self.arc_entry[ids] = age[ids]+arc["entry_s"]
                    length = .12+.38*self.random(n)
                    if "brief_tap_fraction" in arc:
                        t_lo, t_hi = arc["brief_tap_duration_s"]
                        tap_len = t_lo+(t_hi-t_lo)*self.random(n)
                        length = torch.where(tap, tap_len, length)
                    self.arc_exit[ids] = torch.where(correction, self.arc_entry[ids]+length, age[ids]+arc["exit_s"])
                cmd[:, 2] = torch.where(pick, yaw, cmd[:, 2])
            self.commands[ids] = cmd
            hlow, hhigh = phase["height_range_m"]
            self.height[ids] = hlow+(hhigh-hlow)*self.random(n)
            if (self.standup_active is not None and not self.spec.get("evaluation")
                    and (lcr := self.spec.get("low_crouch_standup_reset")) is not None):
                hpf = float(lcr.get("height_preset_fraction", 0.))
                presets = lcr.get("height_presets_m", ())
                if hpf > 0. and presets:
                    st_mask = self.standup_active[ids] & (generation == 0)
                    if st_mask.any():
                        pick_preset = st_mask & (self.random(n) < hpf)
                        vals = torch.tensor(
                            [min(max(float(v), hlow), hhigh) for v in presets],
                            device=self.device, dtype=self.height.dtype)
                        pidx = (self.random(n) * len(vals)).long().clamp_max(len(vals) - 1)
                        self.height[ids] = torch.where(pick_preset, vals[pidx], self.height[ids])
            jump_only = r == index("jump")
            airborne_only = r == index("airborne")
            self.height[ids[jump_only]] = self.pre_jump_height[ids[jump_only]]
            self.height[ids[airborne_only]] = self.spec["jump"]["standing_height_m"]
            moving = self.spec["jump"].get("moving_jump")
            if moving:
                ramp = self.moving_ramp()
                rank = (self.mask("jump").long().cumsum(0)-1)[ids]
                direction = torch.where((rank//2+generation) % 2 == 0, 1., -1.)
                if "speed_range_m_s" in moving:
                    fraction = moving["fraction"]
                    travel = (torch.floor((rank+1)*fraction) > torch.floor(rank*fraction)) & (r == index("jump"))
                    a, b = moving["speed_range_m_s"]
                    jump_speed = (a+(b-a)*self.random(n))*ramp
                else:
                    travel = (rank % 2 == 0) & (r == index("jump"))
                    jump_speed = moving["maximum_vx_m_s"]*ramp
                self.commands[ids, 0] = torch.where(travel, direction*jump_speed, self.commands[ids, 0])
            hold = torch.where(r == index("stand"),
                self.spec["sampling"]["standing_command_hold_seconds"], self.spec["sampling"]["command_hold_seconds"])
            if self.has_platform:
                plat = r == index("platform")
                platform_speed = self.platform_speed[ids]
                if not self.step_up:
                    platform_speed = torch.where(self.mode[ids] == FLAT, platform_speed*self.moving_ramp(), platform_speed)
                self.commands[ids] = torch.where(plat[:, None], 0., self.commands[ids])
                self.commands[ids, 0] = torch.where(plat, platform_speed, self.commands[ids, 0])
                self.height[ids[plat]] = self.spec["jump"]["standing_height_m"]
                hold = torch.where(plat, 1e3, hold)
            if "fast_forward_jump" in self.spec:
                fast = self.fast_jump_vx[ids] > 0.
                self.commands[ids, 0] = torch.where(fast, self.fast_jump_vx[ids], self.commands[ids, 0])
                hold = torch.where(fast, 1e3, hold)
            self.next_sample[ids] = age[ids]+hold
            if self.spin_course is not None:
                self.spin_course.sample(ids[spin], age, spinmax, phase["height_range_m"])
                self.wave_active[ids] &= self.arc_yaw[ids] == 0.
        if hasattr(self, "arc_yaw"):
            inside = (age >= self.arc_entry) & (age < self.arc_exit)
            self.commands[:, 2] = torch.where(self.arc_yaw != 0., self.arc_yaw*inside, self.commands[:, 2])
        if self.spin_course is not None:
            self.spin_course.step(age)
        if self.terrain is not None:
            self.terrain.update_commands(age)
        evaluation = self.spec.get("evaluation")
        if evaluation:
            selected = self.mask(evaluation["target"])
            cell = evaluation["cell"]
            if cell.get("command") is not None:
                self.commands[selected] = self.commands.new_tensor(cell["command"])
            elif cell["task"] == "jump":
                self.commands[selected] = 0.
            self.height[selected] = cell["height"]
            if cell.get("mode") == "height":
                self.height[selected] = .32+.06*torch.sin(age[selected]*math.pi)
            if cell["task"] == "balls" and cell.get("mode","").startswith("spin"):
                spin = (age[selected] >= evaluation["start_s"]) & (age[selected] < evaluation["end_s"])
                self.commands[selected] = 0.
                self.commands[selected,2] = self.terrain.sign[selected]*float(cell["mode"][4:])*math.pi/30.*spin
            if cell.get("mode") == "brake":
                self.commands[selected] = 0.
                self.commands[selected,0] = torch.where(age[selected] < 2.5,.6,0.)
            if cell.get("kind") == "arc":
                turning = (age[selected] >= cell["entry_s"]) & (age[selected] < cell["exit_s"])
                self.commands[selected, 2] = torch.where(turning, self.commands[selected, 2], 0.)
        if self.step_up:
            from .step_up import FULL_ASCENT, GROUND_RECOVERY

            # Recovery resets skip the run-up and rehearse with the same
            # forward request that would already be active at the step.
            platform = self.mask("platform")
            step = self.spec["platform"]["step_up"]
            ramp = ((age-step["stand_before_drive_s"])/step["forward_ramp_s"]).clamp(0., 1.)
            ramp.masked_fill_(self.step_up_practice != FULL_ASCENT, 1.)
            ground = self.step_up_practice == GROUND_RECOVERY
            ramp.masked_fill_(ground, 0.)
            self.commands[:, 0] = torch.where(platform, self.platform_speed*ramp, self.commands[:, 0])
            self.height.masked_fill_(platform, step["high_stance_height_m"])
            self.height.masked_fill_(ground, self.spec["jump"]["standing_height_m"])
        hlow, hhigh = phase["height_range_m"]
        wave = (hlow+hhigh)/2+(hhigh-hlow)/2*torch.sin(
            2*math.pi*self.wave_freq_hz*age+self.wave_phase)
        cmds = self.commands
        heights = torch.where(self.mask("height") | self.wave_active, wave, self.height)
        handed_over = self.handover_active & ((age - self.delay) >= self.handover_duration)
        cmds = torch.where(handed_over[:, None], self.post_jump_commands, cmds)
        heights = torch.where(handed_over, self.post_jump_height, heights)
        return cmds, heights

    def reference(self, age):
        if self.has_platform and not self.step_up:
            return self._staged_reference(age)
        j = self.spec["jump"]
        jumper = self.requesters()
        t = age-self.delay
        crouch_h, crouch_s = self.crouch_timing()
        release_v = (2*9.81*(self.apex-j["release_height_m"])).sqrt()
        duration = 2*(j["release_height_m"]-crouch_h)/release_v
        push_time = (t-crouch_s).clamp_min(0.)
        crouch = jumper & (t >= 0) & (t < crouch_s)
        push = jumper & (t >= crouch_s) & (push_time <= duration)
        v2 = j.get("reward_version", 1) >= 2
        flight_seconds = 2*release_v/9.81 if v2 else 1.
        handed_over = self.handover_active & (t >= self.handover_duration)
        flight = jumper & (push_time > duration) & (push_time < duration+flight_seconds) & ~handed_over
        active = ((jumper & (t >= 0) & ~handed_over) | self.mask("airborne")) & (age < j["outcome_seconds"])
        p = (t/crouch_s).clamp(0., 1.)
        standing = torch.full_like(age, j["standing_height_m"])
        start_h = self.pre_jump_height
        h = torch.where(crouch, start_h+(crouch_h-start_h)*(3*p.square()-2*p.pow(3)), standing)
        acceleration = release_v/duration
        if (push_h := j.get("push_height_target_m")) is not None:
            h = torch.where(push, float(push_h), h)
        else:
            h = torch.where(push, crouch_h+.5*acceleration*push_time.square(), h)
        if v2:
            h = torch.where(flight, j["release_height_m"], h)
        v = torch.where(push, acceleration*push_time, 0.)
        return dict(height=h, velocity=v, push=push, flight=flight, active=active,
                    crouch=crouch, after_push=jumper & (push_time > duration),
                    release_velocity=release_v, requested=jumper & (t >= 0) & ~handed_over)

    def _staged_reference(self, age):
        """Per-lane raise -> hold -> crouch -> push -> flight; flat lanes have no raise/hold.

        With flat constants this equals the historical reference. ``crouch``
        marks every pre-push preparation stage so tracking pays the raise too.
        """
        j = self.spec["jump"]
        jumper = self.requesters()
        t = age-self.delay
        stance, low, release = self.ref_stance, self.ref_crouch, self.ref_release
        release_v = (2*9.81*(self.apex-release)).sqrt()
        duration = 2*(release-low)/release_v
        hold_end = self.ref_raise_s+self.ref_hold_s
        push_start = hold_end+self.ref_crouch_s
        push_time = (t-push_start).clamp_min(0.)
        prepare = jumper & (t >= 0) & (t < push_start)
        push = jumper & (t >= push_start) & (push_time <= duration)
        flight = jumper & (push_time > duration) & (push_time < duration+2*release_v/9.81)
        active = ((jumper & (t >= 0)) | self.mask("airborne")) & (age < j["outcome_seconds"])
        smooth = lambda x: 3*x.square()-2*x.pow(3)
        rise = smooth((t/self.ref_raise_s.clamp_min(1e-6)).clamp(0., 1.))
        down = smooth(((t-hold_end)/self.ref_crouch_s).clamp(0., 1.))
        standing = j["standing_height_m"]
        h = torch.where(t < hold_end, standing+(stance-standing)*rise, stance+(low-stance)*down)
        h = torch.where(prepare, h, torch.full_like(age, standing))
        acceleration = release_v/duration
        h = torch.where(push, low+.5*acceleration*push_time.square(), h)
        h = torch.where(flight, release, h)
        v = torch.where(push, acceleration*push_time, 0.)
        return dict(height=h, velocity=v, push=push, flight=flight, active=active,
                    crouch=prepare, after_push=jumper & (push_time > duration),
                    release_velocity=release_v, requested=jumper & (t >= 0))

    def context(self, base, age):
        """No sensor or observer parameter is accepted at this boundary."""
        result = base.clone()
        handed_over = self.handover_active & ((age - self.delay) >= self.handover_duration)
        jump = self.requesters() & (age >= self.delay) & ~handed_over
        air = self.mask("airborne")
        selected = jump | air
        result.masked_fill_(selected[:, None], 0.)
        result[:, 4] = torch.where(selected, 1., result[:, 4])
        result[:, 5] = torch.where(jump, self.apex, result[:, 5])
        elapsed = torch.where(jump, age-self.delay, age).clamp(0., 6.)
        result[:, 6] = torch.where(selected, elapsed, result[:, 6])
        if self.has_platform and not self.step_up:
            # Step-jump request: the operator-declared rise rides in the
            # reserved "stair" slot; flat requests keep it at zero.
            step = jump & self.mask("platform") & (self.mode == OVER)
            result[:, 1] = torch.where(step, self.rise, result[:, 1])
        return result


class JumpObserver:
    """Physical events affect payment only, never command references or timing."""
    def __init__(self, schedule, dt, mass):
        self.schedule, self.dt = schedule, dt
        self.j = schedule.spec["jump"]
        self.weight = mass*9.81
        z = schedule.height
        for name in ("air_time", "stable_time", "peak_height", "force_peak", "interval_force_peak"):
            setattr(self, name, torch.zeros_like(z))
        # v3 air shaping is relative to the two wheel-to-chassis leg-length
        # proxies at physical flight onset. This makes the target reachable for
        # the current mechanism and prevents one wheel from earning a bilateral
        # tuck payment by itself.
        self.release_leg_length = torch.zeros_like(z)
        self.release_leg_lengths = torch.zeros(z.shape[0], 2, device=z.device, dtype=z.dtype)
        self.max_bilateral_tuck_delta = torch.zeros_like(z)
        self.apex_hold_time = torch.zeros_like(z)
        self.apex_seen = torch.zeros_like(z,dtype=torch.bool)
        self.extension_started = torch.zeros_like(z,dtype=torch.bool)
        self.last_air_alignment = torch.zeros_like(z)
        self.last_air_tuck = torch.zeros_like(z)
        self.last_air_extension = torch.zeros_like(z)
        self.landing_contact_time = torch.zeros_like(z)
        self.landing_buffer_time = torch.zeros_like(z)
        self.landing_buffer_h0 = torch.zeros_like(z)
        self.landing_buffer_v0 = torch.zeros_like(z)
        self.landing_buffer_acc = torch.zeros_like(z)
        self.landing_buffer_duration = torch.zeros_like(z)
        self.last_landing_buffer_height = torch.zeros_like(z)
        self.last_landing_buffer_velocity = torch.zeros_like(z)
        for name in ("tuck_seen", "landing_buffer_active", "landing_buffer_used", "flown", "landed", "succeeded", "failed", "liftoff_event", "landing_event", "success_event", "timeout_event"):
            setattr(self, name, torch.zeros_like(z, dtype=torch.bool))
        self.sequence = None
        if self.j.get("reward_version", 1) >= 5:
            from .jump_objectives import JumpSequence
            self.sequence = JumpSequence(schedule, dt, mass)

    def reset(self, ids):
        if self.sequence is not None:
            self.sequence.reset(ids)
        for value in vars(self).values():
            if isinstance(value, torch.Tensor) and value is not self.weight:
                value[ids] = 0

    def begin_interval(self):
        if self.sequence is not None:
            self.sequence.begin_interval()
        for name in ("liftoff_event", "landing_event", "success_event", "timeout_event", "interval_force_peak"):
            getattr(self, name).zero_()

    def observe(self, age, height, velocity, gravity, wheel_clearance, wheel_force, nonwheel_force,
                horizontal_speed_error=None, leg_lengths=None, on_top=None, physics=None):
        j, s = self.j, self.schedule
        # Platform requests share the jump physics; tuck/apex gates stay jump-lane only.
        jump, drop, jump_lane = s.requesters(), s.mask("airborne"), s.mask("jump")
        eligible = drop | (jump & (age >= s.delay))
        handover = s.handover_active & ((age - s.delay) >= s.handover_duration)
        eligible &= ~handover
        air = (wheel_clearance > j["clearance_m"]).all(-1) & (wheel_force <= j["force_threshold_n"]).all(-1)
        support = (wheel_clearance < j["landing_clearance_m"]).all(-1) & (wheel_force > j["force_threshold_n"]).all(-1)
        v4 = j.get("reward_version",1) >= 4
        first_air = eligible & air & (self.air_time <= 0.) & ~self.flown
        # A failed provisional flight must not donate a convenient release
        # baseline or a previously compressed leg to the next real takeoff.
        lost_candidate = eligible & ~air & ~self.flown
        touching = (wheel_clearance < j["landing_clearance_m"]).any(-1) & (wheel_force > j["force_threshold_n"]).any(-1)
        phase_vz = velocity[:, 2]
        if self.sequence is not None:
            phase_vz = self.sequence.measure(self, age, air, touching, first_air, lost_candidate,
                wheel_clearance, nonwheel_force, gravity, physics, height=height)
        if v4:
            for name in ("release_leg_length", "max_bilateral_tuck_delta"):
                value = getattr(self,name)
                value[lost_candidate] = 0.
            self.release_leg_lengths[lost_candidate] = 0.
        self.air_time = torch.where(eligible & air, self.air_time+self.dt, 0.)
        liftoff = (jump & ~self.flown & (self.air_time >= j["minimum_air_seconds"]-1e-7)
                   & (phase_vz > j["minimum_release_vz_m_s"]))
        if self.sequence is not None:
            # A reset/preparation rebound is not an actuated jump. Require a
            # measured supported push before the first accepted flight.
            liftoff &= self.sequence.values["push_duration"] > 0.
            if self.sequence.course is not None:
                # Count physical air before speed and recent-support rejection.
                values = self.sequence.values
                values["air_candidate"] |= jump_lane & first_air
                values["sustained_air"] |= jump_lane & (self.air_time >= j["minimum_air_seconds"]-1e-7)
                liftoff &= ~jump_lane | self.sequence.values["supported_launch"]
        self.liftoff_event |= liftoff
        new_flight = liftoff | (drop & (self.air_time >= j["minimum_air_seconds"]-1e-7))
        self.flown |= new_flight
        if v4:
            in_flight = eligible & self.flown & ~self.landed
            new_apex = in_flight & ~self.apex_seen & (phase_vz <= j["flight_ascent_vz_threshold_m_s"])
            self.apex_hold_time = torch.where(in_flight & self.apex_seen,
                self.apex_hold_time+self.dt,self.apex_hold_time)
            self.apex_seen |= new_apex
            ready = (self.apex_hold_time >= j["apex_tuck_hold_seconds"]-1e-7)
            if self.sequence is not None:
                ready = self.sequence.extension_ready(self, wheel_clearance, phase_vz)
            self.extension_started |= in_flight & self.apex_seen & ready
        # Mirror WheelBipe's landing pre-contact window: contact must persist
        # briefly before a reward-only quadratic reference is created. The
        # policy remains the sole controller; no state or force is written.
        contact_window = self.flown & ~self.landing_buffer_used
        self.landing_contact_time = torch.where(
            contact_window & touching,
            self.landing_contact_time + self.dt,
            torch.where(contact_window, torch.zeros_like(self.landing_contact_time),
                        self.landing_contact_time),
        )
        duration = max(float(j.get("landing_buffer_duration_s", .3)), self.dt)
        active_buffer = self.landing_buffer_active
        next_buffer_time = torch.where(
            active_buffer,
            torch.minimum(self.landing_buffer_time + self.dt,
                          torch.full_like(self.landing_buffer_time, duration)),
            self.landing_buffer_time,
        )
        buffer_done = active_buffer & (next_buffer_time >= duration-1e-7)
        self.landing_buffer_time = next_buffer_time
        self.landing_buffer_active &= ~buffer_done
        target_height = float(j.get("landing_buffer_target_height_m", .24))
        can_start_buffer = (
            contact_window & touching
            & ~self.landing_buffer_active
            & (self.landing_contact_time >= float(j.get("landing_buffer_start_contact_s", .02))-1e-7)
            & (velocity[:, 2] < -float(j.get("landing_buffer_min_down_vz_m_s", .2)))
            & (height > target_height+float(j.get("landing_buffer_min_height_margin_m", .02)))
        )
        end_vz = min(float(j.get("landing_buffer_end_vz_m_s", 0.)), 0.)
        buffer_duration = torch.full_like(self.landing_buffer_duration, duration)
        displacement = target_height-height
        ref_v0 = 2.*displacement/duration-end_vz
        acceleration = (end_vz-ref_v0)/duration
        self.landing_buffer_active |= can_start_buffer
        self.landing_buffer_used |= can_start_buffer
        self.landing_buffer_time = torch.where(can_start_buffer,
                                               torch.zeros_like(self.landing_buffer_time),
                                               self.landing_buffer_time)
        self.landing_buffer_h0 = torch.where(can_start_buffer, height, self.landing_buffer_h0)
        self.landing_buffer_v0 = torch.where(can_start_buffer, ref_v0, self.landing_buffer_v0)
        self.landing_buffer_acc = torch.where(can_start_buffer, acceleration, self.landing_buffer_acc)
        self.landing_buffer_duration = torch.where(can_start_buffer, buffer_duration,
                                                   self.landing_buffer_duration)
        if leg_lengths is not None:
            if leg_lengths.shape != (len(self.weight), 2):
                raise ValueError("leg_lengths must have shape (num_envs, 2)")
            # Capture the geometry at the first measured flight sample.  The
            # observer is the only owner of this state; the command reference
            # remains a function of the request clock.
            capture = (first_air if v4 else new_flight) & (self.release_leg_length <= 0.)
            self.release_leg_lengths = torch.where(capture[:, None], leg_lengths.detach(),
                                                   self.release_leg_lengths)
            self.release_leg_length = torch.where(capture, leg_lengths.detach().mean(-1),
                                                  self.release_leg_length)
            in_flight = self.flown & ~self.landed & eligible
            release = torch.where(self.release_leg_lengths > 0., self.release_leg_lengths,
                                  leg_lengths.detach())
            bilateral_delta = (release-leg_lengths.detach()).clamp_min(0.).amin(-1)
            measure_tuck = (eligible & air & ~self.landed) if v4 else in_flight
            self.max_bilateral_tuck_delta = torch.where(
                measure_tuck,
                torch.maximum(self.max_bilateral_tuck_delta, bilateral_delta),
                self.max_bilateral_tuck_delta,
            )
            minimum_tuck = float(j.get("minimum_bilateral_tuck_delta_m", 0.04))
            measured = self.max_bilateral_tuck_delta if v4 else bilateral_delta
            if self.sequence is not None:
                self.tuck_seen |= self.sequence.measure_legs(self, age, in_flight, air, leg_lengths, bilateral_delta)
            else:
                self.tuck_seen |= in_flight & (measured >= minimum_tuck)
        height_sample = eligible
        if self.sequence is not None and self.sequence.course is not None:
            height_sample = eligible & (~jump_lane | (self.flown & ~self.landed & air))
        self.peak_height = torch.where(height_sample, torch.maximum(self.peak_height, height), self.peak_height)
        landing = eligible & self.flown & ~self.landed & touching
        self.landing_event |= landing
        self.landed |= landing
        if self.sequence is not None:
            self.sequence.after_observe(self, new_flight, landing, leg_lengths, wheel_clearance, physics)
        self.force_peak = torch.maximum(self.force_peak, wheel_force.sum(-1)*eligible)
        self.interval_force_peak = torch.maximum(self.interval_force_peak, wheel_force.sum(-1)*eligible)
        speed_error = velocity[:, :2].norm(dim=-1) if horizontal_speed_error is None else horizontal_speed_error
        calm = ((gravity[:, 2] < -math.cos(math.radians(12))) & (speed_error < .15)
                & (velocity[:, 2].abs() < .15) & ((height-j["standing_height_m"]).abs() < .035)
                & (nonwheel_force <= 2.))
        stable = eligible & self.landed & support & calm
        self.stable_time = torch.where(stable, self.stable_time+self.dt, 0.)
        if self.sequence is not None and self.sequence.course is not None:
            if leg_lengths is None:
                raise ValueError("Active jump rewards require measured leg lengths")
            upright = (gravity[:, 2] < -math.cos(math.radians(20))) & (nonwheel_force <= 2.)
            self.sequence.course.observe(self, age, air, support, leg_lengths, bilateral_delta,
                                         speed_error, upright, gravity, physics, wheel_clearance)
        apex_ok = drop | (self.peak_height >= s.apex-.025)
        if "high_jump" in s.spec:
            # Both wheel bottoms at the same physical apex, never a union of peaks.
            apex_ok &= ~s.high_jump | (self.sequence.values["apex_clearance"] >= self.sequence.course.clear_target)
        if s.has_platform:
            # A step jump counts only once both wheels are supported on top;
            # the edge itself enforces the clearance instead of an apex gate.
            over = s.mask("platform") & (s.mode == OVER)
            on_top = torch.zeros_like(over) if on_top is None else on_top
            apex_ok = torch.where(over, on_top, apex_ok)
        tuck_required = bool(j.get("success_requires_tuck", False))
        # Airborne is a passive drop diagnostic and must not be forced through
        # the active-jump tuck gate.  If a caller omits leg geometry, retain
        # the historical observer behavior for v1-v3. V4 fails closed if jump
        # geometry is omitted; the native environment always supplies it.
        if leg_lengths is not None:
            tuck_required_mask = jump_lane if tuck_required else torch.zeros_like(jump_lane)
            tuck_ok = (~tuck_required_mask) | self.tuck_seen
        elif v4:
            tuck_ok = ~jump_lane if tuck_required else torch.ones_like(jump_lane)
        else:
            tuck_ok = torch.ones_like(self.succeeded)
        if self.sequence is not None:
            tuck_ok &= ~jump | self.sequence.success_ready()
            if self.sequence.course is not None:
                from .launch import launch_valid
                tuck_ok &= ~jump_lane | launch_valid(self.sequence.values, self.sequence.course.cfg["launch"])
        if "fast_forward_jump" in s.spec:
            measured = self.sequence.values
            fast = s.fast_jump_vx > 0.
            cfg = s.spec["fast_forward_jump"]
            speed_ok = ((measured["fast_release_vx"]-s.fast_jump_vx).abs() <= cfg["release_tolerance_m_s"])
            speed_ok &= ((measured["fast_touch_vx"]-s.fast_jump_vx).abs() <= cfg["touch_tolerance_m_s"])
            tuck_ok &= ~fast | speed_ok
        success = (eligible & ~self.succeeded & ~self.failed & apex_ok
                    & (self.stable_time >= j["landing_hold_seconds"]-1e-7) & tuck_ok)
        self.success_event |= success
        self.succeeded |= success
        timeout = eligible & ~self.succeeded & ~self.failed & (age >= j["outcome_seconds"])
        # Close the request once. The next ordinary command must not buy a late jump success.
        timeout |= handover & ~self.succeeded & ~self.failed
        self.timeout_event |= timeout
        self.failed |= timeout

    def reward_terms(self, age, height, vz, wheel_body, policy_dt):
        j, s = self.j, self.schedule
        ref = s.reference(age)
        active = ref["active"]
        flight = self.flown & ~self.landed & active
        height_phase = active & ~flight
        height_error = height-ref["height"]
        x_offset = float(j.get("air_alignment_x_offset_m", 0.))
        placement = torch.exp(-((wheel_body[:, :, 0]-x_offset)/.08).square()).mean(-1)
        legs = wheel_body[:, :, (0, 2)].norm(dim=-1)
        self.last_air_alignment.zero_()
        self.last_air_tuck.zero_()
        self.last_air_extension.zero_()
        self.last_landing_buffer_height.zero_()
        self.last_landing_buffer_velocity.zero_()
        landing_buffer_payment = torch.zeros_like(height)
        buffer_active = torch.zeros_like(active, dtype=torch.bool)
        buffer_height_ref = height
        if j.get("reward_version", 1) >= 3:
            # Record geometry once if this observer is being used standalone;
            # the native environment captures it during the physics observer.
            leg_mean = legs.mean(-1)
            first_flight = flight & (self.release_leg_length <= 0.)
            self.release_leg_lengths = torch.where(first_flight[:, None], legs.detach(),
                                                   self.release_leg_lengths)
            self.release_leg_length = torch.where(first_flight, leg_mean.detach(),
                                                  self.release_leg_length)
            release = torch.where(self.release_leg_lengths > 0., self.release_leg_lengths,
                                  leg_mean.detach()[:, None])
            bilateral_delta = (release-legs).clamp_min(0.).amin(-1)
            tuck_target = float(j.get("tuck_target_delta_m", .08))
            tuck_sigma = float(j.get("tuck_sigma_m", .04))
            progress = (bilateral_delta/tuck_target).clamp(0., 1.)
            target_shape = torch.exp(-((bilateral_delta-tuck_target)/tuck_sigma).square())
            tuck = .5*progress+.5*target_shape
            if self.sequence is not None:
                # More retraction must not lose the v4 Gaussian target payment.
                tuck = progress
            if j.get("reward_version",1) >= 4:
                # Early asymmetric progress must receive a gradient, while
                # the event gate continues to require both legs together.
                per_leg_delta = (release-legs).clamp_min(0.)
                per_leg = (.5*(per_leg_delta/tuck_target).clamp(0.,1.)
                    +.5*torch.exp(-((per_leg_delta-tuck_target)/tuck_sigma).square())).mean(-1)
                if self.sequence is not None:
                    per_leg = (per_leg_delta/tuck_target).clamp(0., 1.).mean(-1)
                weight = j["per_leg_progress_weight"]
                tuck = (1.-weight)*tuck+weight*per_leg
            extension_target = float(j.get("landing_extension_delta_m", .03))
            extension_sigma = float(j.get("landing_extension_sigma_m", .03))
            extension = torch.exp(-((bilateral_delta-extension_target)/extension_sigma).square())
            ascent = vz >= float(j.get("flight_ascent_vz_threshold_m_s", 0.))
            # Keep the tucked geometry through the apex and for a short
            # measured hold.  Only after that phase does the descent payment
            # prefer the smaller residual tuck used for landing.
            tuck_phase = ascent | (self.air_time < float(j.get("tuck_hold_seconds", .1)))
            if j.get("reward_version",1) >= 4:
                # Latched in the physical observer; continuous-air resets or
                # a noisy upward rebound cannot restart the tuck stage.
                tuck_phase = ~self.extension_started
            air_alignment_scale = float(j.get("air_alignment_scale", .25))
            air_tuck_scale = float(j.get("air_tuck_scale", 1.))
            air_extension_scale = float(j.get("air_extension_scale", .5))
            self.last_air_alignment = flight.float()*placement
            self.last_air_tuck = flight.float()*tuck_phase.float()*tuck
            self.last_air_extension = flight.float()*(~tuck_phase).float()*extension
            placement = (air_alignment_scale*placement
                         +air_tuck_scale*tuck_phase.float()*tuck
                         +air_extension_scale*(~tuck_phase).float()*extension)
            if self.sequence is not None and self.sequence.course is not None:
                course = self.sequence.course
                align, tuck, extend = course.air_shapes(self, legs, release, self.last_air_alignment)
                self.last_air_alignment = torch.where(course.lane, align, self.last_air_alignment)
                self.last_air_tuck = torch.where(course.lane, tuck, self.last_air_tuck)
                self.last_air_extension = torch.where(course.lane, extend, self.last_air_extension)
                shaped = air_alignment_scale*align + air_tuck_scale*tuck + air_extension_scale*extend
                placement = torch.where(course.lane, shaped, placement)
            buffer_active = self.landing_buffer_active & active
            buffer_duration = self.landing_buffer_duration.clamp_min(policy_dt)
            buffer_t = torch.minimum(self.landing_buffer_time.clamp_min(0.), buffer_duration)
            buffer_height_ref = (self.landing_buffer_h0
                                 +self.landing_buffer_v0*buffer_t
                                 +.5*self.landing_buffer_acc*buffer_t.square())
            buffer_velocity_ref = self.landing_buffer_v0+self.landing_buffer_acc*buffer_t
            height_sigma = float(j.get("landing_buffer_height_sigma_m", .01))
            velocity_sigma = float(j.get("landing_buffer_velocity_sigma_m_s", .25))
            self.last_landing_buffer_height = buffer_active.float()*torch.exp(
                -((height-buffer_height_ref)/height_sigma).square())
            self.last_landing_buffer_velocity = buffer_active.float()*torch.exp(
                -((vz-buffer_velocity_ref)/velocity_sigma).square())
            landing_buffer_payment = (
                float(j.get("landing_buffer_height_scale", 1.)) * self.last_landing_buffer_height
                +float(j.get("landing_buffer_velocity_scale", .5)) * self.last_landing_buffer_velocity
            )
        else:
            target_leg = torch.where(vz > 0, .18, .25)
            placement += torch.exp(-((legs-target_leg[:, None])/.06).square()).mean(-1)
        bonuses = j["event_bonuses"]
        events = (bonuses["liftoff"]*self.liftoff_event+bonuses["landing"]*self.landing_event
                  +bonuses["success"]*self.success_event+bonuses["timeout"]*self.timeout_event)
        if j.get("reward_version", 1) >= 2:
            # Center preparation tracking on an idle robot. Waiting at pre-jump
            # height must never earn the jump reward after a missed push.
            idle_error = s.pre_jump_height-ref["height"]
            tracking = (torch.exp(-(height_error/.035).square())
                        -torch.exp(-(idle_error/.035).square()))
            preparing = active & (ref["crouch"] | ref["push"])
            if self.sequence is not None:
                preparing = active & ref["crouch"]
                if self.sequence.course is not None:
                    # Do not ask an already extending chassis to track a descending reference.
                    preparing &= ~(self.sequence.course.lane & (self.sequence.values["push_duration"] > 0.))
            recovery = active & self.landed
            recovery_height_error = torch.where(buffer_active,
                                                height-buffer_height_ref,
                                                height_error)
            if self.sequence is not None and self.sequence.course is not None:
                # The buffer reference continues during a bounce. Airborne
                # tracking cannot substitute for loaded recovery.
                valid = ~self.sequence.course.lane | self.sequence.values["landing_supported"]
                # An early touchdown must not be rewarded for tracking the airborne height.
                ordinary = self.sequence.course.lane & ~buffer_active
                recovery_height_error = torch.where(ordinary, height - j["standing_height_m"], recovery_height_error)
                recovery = recovery & valid
                landing_buffer_payment = landing_buffer_payment * valid
            missed = active & ref["after_push"] & ~self.flown
            velocity_gain = (torch.exp(-((vz-ref["velocity"])/.5).square())
                             -torch.exp(-(ref["velocity"]/.5).square()))
            progress = (vz/ref["release_velocity"]).clamp(-1., 1.)
            terms = dict(
                jump_height=j["dense_scale"]*(4*preparing*tracking
                    +recovery*(2*torch.exp(-(recovery_height_error/.035).square())-1.)
                    +landing_buffer_payment
                    -j["missed_takeoff_cost_per_second"]*missed),
                jump_push_velocity=j["dense_scale"]*ref["push"]*(6*velocity_gain+4*progress),
                jump_air_placement=j["dense_scale"]*2*flight*placement,
                jump_impact=-j["dense_scale"]*((self.interval_force_peak/self.weight-j["impact_soft_bodyweights"])
                    .clamp_min(0.)/j["impact_scale_bodyweights"]).clamp_max(5.),
                jump_events=events/policy_dt)
            if self.sequence is not None:
                sequence = self.sequence
                terms["jump_push_velocity"] = sequence.values["interval_push_payment"]/policy_dt
                terms["jump_release_energy"] = sequence.values["interval_release_bonus"]/policy_dt
                terms["jump_clearance"] = sequence.values["interval_clearance_payment"]/policy_dt
                if sequence.push_tracking is not None:
                    terms["jump_push_tracking"] = sequence.values["interval_push_tracking"]/policy_dt
                terms["jump_impact"] = -j["dense_scale"]*((sequence.values["interval_landing_force"]/
                    self.weight-j["impact_soft_bodyweights"]).clamp_min(0.)/j["impact_scale_bodyweights"]).clamp_max(5.)
                if sequence.course is not None:
                    sequence.course.adjust(terms, self, policy_dt)
            return terms
        return dict(jump_height=j["dense_scale"]*height_phase*(4*torch.exp(-(height_error/.035).square())
                       -torch.log1p((height_error/.06).square())),
                    jump_push_velocity=j["dense_scale"]*ref["push"]*(6*torch.exp(-((vz-ref["velocity"])/.5).square())
                       -2*(ref["velocity"]-vz).clamp_min(0.)),
                    jump_air_placement=j["dense_scale"]*2*flight*placement,
                    jump_impact=-j["dense_scale"]*((self.interval_force_peak/self.weight-j["impact_soft_bodyweights"])
                       .clamp_min(0.)/j["impact_scale_bodyweights"]).clamp_max(5.),
                    jump_events=events/policy_dt)


class PlatformObserver:
    """Step-up / drive-off payments from true box geometry and contact.

    Reward and diagnostics only: nothing here reaches the actor, the command
    clock or the request trigger. Wheel arrays are (N, 2); positions env-local.
    """
    EVENTS = ("strike_event", "top_land_event", "drop_land_event", "drop_success_event", "drop_timeout_event")

    def __init__(self, schedule, dt, mass):
        self.schedule, self.dt = schedule, dt
        self.p, self.j = schedule.spec["platform"], schedule.spec["jump"]
        self.weight = mass*9.81
        z = schedule.height
        for name in ("drop_stable_time", "drop_clock", "interval_force_peak", "min_clearance"):
            setattr(self, name, torch.zeros_like(z))
        for name in ("seen_top", "top_landed", "struck", "dropped", "drop_landed", "drop_succeeded",
                     "drop_failed", *self.EVENTS):
            setattr(self, name, torch.zeros_like(z, dtype=torch.bool))
        self.min_clearance.fill_(1.)

    def reset(self, ids):
        for value in vars(self).values():
            if isinstance(value, torch.Tensor) and value is not self.weight:
                value[ids] = 0
        self.min_clearance[ids] = 1.

    def begin_interval(self):
        for name in (*self.EVENTS, "interval_force_peak"):
            getattr(self, name).zero_()

    def lanes(self):
        s = self.schedule
        return s.mask("platform") & (s.mode != FLAT)

    def observe(self, age, wheel_xy, wheel_bottom, support, wheel_force, wheel_force_x,
                height, velocity, gravity, speed_error, nonwheel_force):
        """wheel_bottom is height above the floor; support the box height under each wheel."""
        s, p, j = self.schedule, self.p, self.j
        lanes = self.lanes()
        over = lanes & (s.mode == OVER)
        rise = s.rise[:, None]
        clear = wheel_bottom-support
        threshold = j["force_threshold_n"]
        supported = (clear < j["landing_clearance_m"]) & (wheel_force > threshold)
        top = lanes & (support > 0.).all(-1) & supported.all(-1)
        floor = (support <= 0.).all(-1) & supported.all(-1)
        near, radius = p["near_edge_x_m"], j["wheel_radius_m"]
        # Wheel actually against the vertical face: within 5 mm of touching it,
        # below the top edge, and pushed back. Braking friction on the floor
        # further away is not a strike.
        face = ((wheel_xy[..., 0] > near-radius-.005) & (wheel_xy[..., 0] < near)
                & (wheel_bottom < rise-.01) & (wheel_force_x < -p["strike_force_n"])).any(-1)
        strike = over & ~self.struck & ~self.top_landed & face
        self.strike_event |= strike
        self.struck |= strike
        landed_top = over & ~self.top_landed & top
        self.top_land_event |= landed_top
        self.top_landed |= landed_top
        self.seen_top |= top
        near_face = (wheel_xy[..., 0] > near-.25) & (wheel_xy[..., 0] < near+.05)
        gap = torch.where(near_face, wheel_bottom-rise, 1.).amin(-1)
        self.min_clearance = torch.where(over & ~self.top_landed, torch.minimum(self.min_clearance, gap), self.min_clearance)
        # Leaving the box (both wheel centres off it) counts as the drop even if
        # a wheel slides down the far corner instead of flying clear.
        drop = lanes & self.seen_top & ~self.dropped & (support <= 0.).all(-1)
        self.dropped |= drop
        land = self.dropped & ~self.drop_landed & floor
        self.drop_land_event |= land
        self.drop_landed |= land
        self.drop_clock = torch.where(self.dropped, self.drop_clock+self.dt, self.drop_clock)
        calm = ((gravity[:, 2] < -math.cos(math.radians(12))) & (speed_error < .2)
                & (velocity[:, 2].abs() < .15) & ((height-j["standing_height_m"]).abs() < .035)
                & (nonwheel_force <= 2.))
        stable = self.drop_landed & floor & calm
        self.drop_stable_time = torch.where(stable, self.drop_stable_time+self.dt, 0.)
        success = (lanes & self.drop_landed & ~self.drop_succeeded & ~self.drop_failed
                   & (self.drop_stable_time >= j["landing_hold_seconds"]-1e-7))
        self.drop_success_event |= success
        self.drop_succeeded |= success
        timeout = (lanes & self.seen_top & ~self.drop_succeeded & ~self.drop_failed
                   & (age >= p["outcome_seconds"]))
        self.drop_timeout_event |= timeout
        self.drop_failed |= timeout
        window = self.dropped & (self.drop_clock < .5)
        self.interval_force_peak = torch.maximum(self.interval_force_peak, wheel_force.sum(-1)*window)

    def reward_terms(self, age, wheel_xy, wheel_bottom, policy_dt):
        s, p, j = self.schedule, self.p, self.j
        over = self.lanes() & (s.mode == OVER)
        ref = s.reference(age)
        near = p["near_edge_x_m"]
        before, after = p["clearance_zone_m"]
        zone = (wheel_xy[..., 0] > near-before) & (wheel_xy[..., 0] < near+after)
        score = ((wheel_bottom-s.rise[:, None])/p["clearance_scale_m"]).clamp(-1., 1.)
        weight = zone.float()
        clearance = (score*weight).sum(-1)/weight.sum(-1).clamp_min(1.)
        # Flight only: wheels on the floor during the push are expected.
        active = over & ref["after_push"] & ~self.top_landed & ~self.struck & zone.any(-1)
        b = p["event_bonuses"]
        events = (b["strike"]*self.strike_event+b["top_land"]*self.top_land_event
                  +b["drop_land"]*self.drop_land_event+b["drop_success"]*self.drop_success_event
                  +b["drop_timeout"]*self.drop_timeout_event)
        return dict(
            platform_clearance=j["dense_scale"]*p["clearance_weight"]*active*clearance,
            platform_events=events/policy_dt,
            platform_impact=-j["dense_scale"]*((self.interval_force_peak/self.weight-j["impact_soft_bodyweights"])
                .clamp_min(0.)/j["impact_scale_bodyweights"]).clamp_max(5.))


def rollout_metrics(roles, advantages, rewards, returns, tasks=TASKS, *, learning=None):
    """Inspect actual PPO tensors without changing normalization or gradients."""
    result = {}
    for name in tasks:
        mask = (roles == tasks.index(name)).expand(advantages.shape[:2])
        if learning is not None:
            mask = mask & learning
        count = mask.sum().clamp_min(1)
        for key, value in (("advantage", advantages), ("reward", rewards), ("return", returns)):
            squared = value.detach().float().squeeze(-1).square()
            result["MixedRollout/"+name+"/"+key+"_rms"] = (squared.masked_fill(~mask, 0.).sum()/count).sqrt()
        result["MixedRollout/"+name+"/samples"] = mask.sum()
    return result
