"""Task definitions, quota allocation, curriculum validation, and rollout metrics."""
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
        from wheelleg.curriculum.step_up import STEP_UP_REWARD_NAMES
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
            from wheelleg.curriculum.step_up import validate_step_up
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
        from wheelleg.rewards.jump_objectives import validate_objective
        validate_objective(j)
    if "wheel_power" in spec:
        from wheelleg.sim.wheel_power import validate_power
        validate_power(spec["wheel_power"])
    _validate_extensions(spec)
    if "step_down" in tasks:
        from wheelleg.curriculum.terrain import validate_terrain
        validate_terrain(spec)
    if "motion" in spec:
        from wheelleg.rewards.motion import validate_motion
        validate_motion(spec)
    if "oscillation" in spec:
        from wheelleg.rewards.oscillation import validate_oscillation
        validate_oscillation(spec["oscillation"])
    if "body_ringing" in spec:
        from wheelleg.rewards.body_ringing import validate_body_ringing
        validate_body_ringing(spec["body_ringing"], 1. / spec["feedback_pd_hz"])
    if "roll_damping" in spec:
        from wheelleg.rewards.roll_damping import validate_roll_damping
        validate_roll_damping(spec["roll_damping"], 1. / spec["feedback_pd_hz"])
    if "wheel_stillness" in spec:
        from wheelleg.rewards.wheel_stillness import validate_wheel_stillness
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
        from wheelleg.rewards.cornering import validate_cornering
        validate_cornering(spec)
    if "gimbal_scan" in spec:
        from wheelleg.curriculum.spin_course import validate_gimbal_scan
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
        from wheelleg.rl.jump_exploration import validate_jump_exploration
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
        from wheelleg.rewards.stability import validate_stability_rewards
        validate_stability_rewards(spec["stability_rewards"])
    if "roll_gain_regularization" in spec:
        from wheelleg.rewards.roll_gain_reg import validate_roll_gain_regularization
        validate_roll_gain_regularization(spec["roll_gain_regularization"], valid_tasks=tasks)
    if "pitch_wheel_gain_regularization" in spec:
        from wheelleg.rewards.roll_gain_reg import validate_pitch_wheel_gain_regularization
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
