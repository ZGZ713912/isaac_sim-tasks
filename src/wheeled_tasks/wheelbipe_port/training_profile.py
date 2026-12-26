"""Explicit, versioned training changes; the legacy profile is unchanged."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

PROFILE_PATH = Path(__file__).resolve().parents[3]/"contracts/wheelbipe_foundation_repair_v1.json"
STEP_UP_PROFILE = "foundation-jump-v15"
FULL_CURRICULUM_PROFILE = "foundation-jump-v20"
MOTION_JUMP_PROFILE = "foundation-jump-v23"
ZERO_HOLD_PROFILE = "foundation-jump-v24"
REAL2SIM_V25_PROFILE = "foundation-jump-v25"
REAL2SIM_V28_PROFILE = "foundation-jump-v28"
REAL2SIM_V29_PROFILE = "foundation-jump-v29"
REAL2SIM_V30_PROFILE = "foundation-jump-v30"
REAL2SIM_V31_PROFILE = "foundation-jump-v31"
REAL2SIM_V37_PROFILE = "foundation-jump-v37"
REAL2SIM_V36_PROFILE = "foundation-jump-v36"
REAL2SIM_V35_PROFILE = "foundation-jump-v35"
REAL2SIM_V34_PROFILE = "foundation-jump-v34"
REAL2SIM_V33_PROFILE = "foundation-jump-v33"
REAL2SIM_V32_PROFILE = "foundation-jump-v32"
FLAT_MOTION_PROFILES = (MOTION_JUMP_PROFILE, ZERO_HOLD_PROFILE, REAL2SIM_V25_PROFILE, REAL2SIM_V28_PROFILE, REAL2SIM_V29_PROFILE, REAL2SIM_V30_PROFILE, REAL2SIM_V31_PROFILE, REAL2SIM_V32_PROFILE, REAL2SIM_V33_PROFILE, REAL2SIM_V34_PROFILE, REAL2SIM_V35_PROFILE, REAL2SIM_V36_PROFILE, REAL2SIM_V37_PROFILE)
RIGID_PROFILES = (FULL_CURRICULUM_PROFILE, *FLAT_MOTION_PROFILES)
PROFILE_PATHS = {"foundation-v1": PROFILE_PATH,
                 "foundation-v2": PROFILE_PATH.with_name("wheelbipe_foundation_repair_v2.json"),
                 "foundation-jump-v1": PROFILE_PATH.with_name("wheelbipe_foundation_jump_v1.json"),
                 "foundation-jump-v2": PROFILE_PATH.with_name("wheelbipe_foundation_jump_v2.json"),
                 "foundation-jump-v3": PROFILE_PATH.with_name("wheelbipe_foundation_jump_v3.json"),
                 "foundation-jump-v4": PROFILE_PATH.with_name("wheelbipe_foundation_jump_v4.json"),
                 "foundation-jump-v5": PROFILE_PATH.with_name("wheelbipe_foundation_jump_v5.json"),
                 "foundation-jump-v6": PROFILE_PATH.with_name("wheelbipe_foundation_jump_v6.json"),
                 "foundation-jump-v7": PROFILE_PATH.with_name("wheelbipe_foundation_jump_v7.json"),
                 "foundation-jump-v8": PROFILE_PATH.with_name("wheelbipe_foundation_jump_v8.json"),
                 "foundation-jump-v9": PROFILE_PATH.with_name("wheelbipe_foundation_jump_v9.json"),
                 "foundation-jump-v10": PROFILE_PATH.with_name("wheelbipe_foundation_jump_v10.json"),
                 "foundation-jump-v11": PROFILE_PATH.with_name("wheelbipe_foundation_jump_v11.json"),
                 "foundation-jump-v12": PROFILE_PATH.with_name("wheelbipe_foundation_jump_v12.json"),
                 "foundation-jump-v13": PROFILE_PATH.with_name("wheelbipe_foundation_jump_v13.json"),
                 STEP_UP_PROFILE: PROFILE_PATH.with_name("wheelbipe_foundation_jump_v15.json"),
                 FULL_CURRICULUM_PROFILE: PROFILE_PATH.with_name("wheelbipe_full_curriculum_v20.json"),
                 MOTION_JUMP_PROFILE: PROFILE_PATH.with_name("wheelbipe_motion_jump_v23.json"),
                 ZERO_HOLD_PROFILE: PROFILE_PATH.with_name("wheelbipe_zero_hold_v24.json"),
                 REAL2SIM_V25_PROFILE: PROFILE_PATH.with_name("wheelbipe_coupled_real2sim_v25.json"),
                 REAL2SIM_V28_PROFILE: PROFILE_PATH.with_name("wheelbipe_coupled_real2sim_v28.json"),
                 REAL2SIM_V29_PROFILE: PROFILE_PATH.with_name("wheelbipe_coupled_real2sim_v29.json"),
                 REAL2SIM_V30_PROFILE: PROFILE_PATH.with_name("wheelbipe_coupled_real2sim_v30.json"),
                 REAL2SIM_V37_PROFILE: PROFILE_PATH.with_name("wheelbipe_coupled_real2sim_v37.json"),
                 REAL2SIM_V36_PROFILE: PROFILE_PATH.with_name("wheelbipe_coupled_real2sim_v36.json"),
                 REAL2SIM_V35_PROFILE: PROFILE_PATH.with_name("wheelbipe_coupled_real2sim_v35.json"),
                 REAL2SIM_V34_PROFILE: PROFILE_PATH.with_name("wheelbipe_coupled_real2sim_v34.json"),
                 REAL2SIM_V33_PROFILE: PROFILE_PATH.with_name("wheelbipe_coupled_real2sim_v33.json"),
                 REAL2SIM_V32_PROFILE: PROFILE_PATH.with_name("wheelbipe_coupled_real2sim_v32.json"),
                 REAL2SIM_V31_PROFILE: PROFILE_PATH.with_name("wheelbipe_coupled_real2sim_v31.json")}
SCALABLE = ("foundation-jump-v4", "foundation-jump-v5", "foundation-jump-v6", "foundation-jump-v7", "foundation-jump-v8", "foundation-jump-v9", "foundation-jump-v10", "foundation-jump-v11", "foundation-jump-v12", "foundation-jump-v13", STEP_UP_PROFILE, *FLAT_MOTION_PROFILES)
POLICY_HZ = 50
PHYSICS_CHOICES = (200, 400, 500, 1000, 2000)


def physics_frequency(spec, requested=None):
    """Select the native plant rate without changing the policy clock."""
    model_hz = spec.get("native_physics_hz")
    if model_hz is None and "real2sim" in spec:
        model_hz = spec.get("physics_and_feedback_pd_hz", 200)
    native_hz = (model_hz or 200) if requested is None else requested
    if native_hz not in PHYSICS_CHOICES or (model_hz is not None and native_hz != model_hz):
        raise ValueError(f"This profile requires --physics-hz {model_hz or PHYSICS_CHOICES}")
    return native_hz


def apply_simulation_clock(cfg, native_hz):
    cfg.sim.dt = 1./native_hz
    cfg.decimation = cfg.sim.render_interval = native_hz//POLICY_HZ


def solver_settings(spec, *, solver_type=None, position_iterations=None, velocity_iterations=None,
                    default_position_iterations=12, default_velocity_iterations=6):
    """Resolve explicit CLI choices over the frozen profile's solver defaults."""
    defaults = spec.get("physics_solver", {})
    kind = defaults.get("type", "tgs") if solver_type is None else solver_type
    position = (defaults.get("position_iterations", default_position_iterations)
                if position_iterations is None else position_iterations)
    velocity = (defaults.get("velocity_iterations", default_velocity_iterations)
                if velocity_iterations is None else velocity_iterations)
    if (kind not in ("tgs", "pgs") or type(position) is not int or type(velocity) is not int
            or not 1 <= position <= 255 or not 0 <= velocity <= 255):
        raise ValueError("PhysX solver requires tgs/pgs, 1..255 position and 0..255 velocity iterations")
    return dict(type=kind, position_iterations=position, velocity_iterations=velocity)


def specification(name="foundation-v1", course_updates=None, *, step_up_fraction=None, step_up_noise_std=None):
    if name != STEP_UP_PROFILE and (step_up_fraction is not None or step_up_noise_std is not None):
        raise ValueError("Step-up sampling overrides require the V15 profile")
    spec = json.loads(PROFILE_PATHS[name].read_text())
    if name == STEP_UP_PROFILE:
        overlay = spec
        if (overlay["schema"] != "wheelbipe-foundation-jump-v15"
                or overlay["base_profile"] != "foundation-jump-v12"):
            raise ValueError("Step-up requires the V12 base contract")
        spec = specification(overlay["base_profile"])
        fraction = overlay["platform_fraction"] if step_up_fraction is None else step_up_fraction
        if not 0. < fraction < 1.:
            raise ValueError("The step-up fraction must be between 0 and 1")
        if step_up_noise_std is not None:
            if not 0. < step_up_noise_std <= 1.:
                raise ValueError("Step-up exploration standard deviation must be in (0, 1]")
            spec["ppo_overrides"]["init_noise_std"] = step_up_noise_std
        spec.update(schema=overlay["schema"], status="step_up_unqualified",
                    platform=overlay["platform"], base_profile=overlay["base_profile"])
        spec["changes"] = [
            "Add chassis-first ascent to the V12 plant and six-axis policy interface.",
            f"Share the pool with all V12 tasks; dedicate {fraction:.1%} to staged 15–27 cm platforms.",
            "Command the highest ordinary stance at reset. For full ascents, ramp the forward request after a stand period.",
            "Practice recovery on the flat floor before adding deck recoveries and full ascents.",
            "Place wheels rearward and allow a passive reset prelude before policy recovery. Keep ordinary forward and height commands on deck.",
            "Complete the ascent window through contact and transient falls; reward independent geometric and support progress.",
        ]
        spec["tasks"].insert(spec["tasks"].index("slope"), "platform")
        spec["task_fractions"] = {key: value*(1.-fraction) for key, value in spec["task_fractions"].items()}
        spec["task_fractions"]["platform"] = fraction
    if name == FULL_CURRICULUM_PROFILE:
        overlay = spec
        if overlay["schema"] != "wheelbipe-full-curriculum-v20" or overlay["base_profile"] != STEP_UP_PROFILE:
            raise ValueError("V20 requires the complete staged step-up and ground-recovery course")
        spec = specification(STEP_UP_PROFILE)
        for key in ("balls", "caps", "performance_adjustments", "numerical_adjustments", "interpretation",
                    "course_scaling_policy"):
            spec.pop(key, None)
        spec.update(overlay, status="rigid_full_curriculum")
        if ("caps" in spec or "balls" in spec or len(spec["tasks"]) != 13 or "balls" in spec["tasks"]
                or "balls" in spec["task_fractions"]
                or any(name.startswith(("ball_", "balls_")) for name in spec["terrain_reward_weights"])):
            raise ValueError("V20 requires 13 mixed tasks without ball-field allocation or rewards")
    if name == MOTION_JUMP_PROFILE:
        overlay = spec
        if overlay["schema"] != "wheelbipe-motion-jump-v23" or overlay["base_profile"] != FULL_CURRICULUM_PROFILE:
            raise ValueError("V23 requires the V20 rigid course as its base")
        spec = specification(FULL_CURRICULUM_PROFILE)
        for key in ("platform", "slope", "step_down", "bump"):
            del spec[key]
        spec["tasks"] = [task for task in spec["tasks"] if task in overlay["task_fractions"]]
        hold = spec["position_hold"]
        hold["lanes"] = [task for task in hold["lanes"] if task in spec["tasks"]]
        hold["lane_scale"] = {task: hold["lane_scale"][task] for task in hold["lanes"]}
        spec["terrain_reward_weights"] = {key: spec["terrain_reward_weights"][key]
                                          for key in ("level_roll", "level_pitch", "position_hold", "position_drift")}
        spec["jump"].update(overlay.pop("jump_overrides"))
        spec["reward_overrides"].update(overlay.pop("reward_overrides"))
        spec["parameter_overrides"].update(overlay.pop("parameter_overrides"))
        spec.update(overlay, status="flat_motion_and_jump")
    if name == ZERO_HOLD_PROFILE:
        overlay = spec
        if overlay["schema"] != "wheelbipe-zero-hold-v24" or overlay["base_profile"] != MOTION_JUMP_PROFILE:
            raise ValueError("V24 requires the V23 flat motion and jump course")
        spec = specification(MOTION_JUMP_PROFILE)
        spec["motion"].update(overlay.pop("motion_overrides"))
        spec["control"].update(overlay.pop("control_overrides"))
        terrain = specification(FULL_CURRICULUM_PROFILE)
        spec["step_down"] = deepcopy(terrain["step_down"])
        spec["step_down"].update(overlay.pop("step_down_overrides"))
        spec["terrain_reward_weights"].update({key: value for key, value in
            terrain["terrain_reward_weights"].items() if key.startswith("step_down_")})
        spec["tasks"].append("step_down")
        spec.update(overlay, status="zero_hold_unqualified")
    if name in (REAL2SIM_V25_PROFILE, REAL2SIM_V28_PROFILE, REAL2SIM_V29_PROFILE, REAL2SIM_V30_PROFILE, REAL2SIM_V31_PROFILE, REAL2SIM_V32_PROFILE, REAL2SIM_V33_PROFILE, REAL2SIM_V34_PROFILE, REAL2SIM_V35_PROFILE, REAL2SIM_V36_PROFILE, REAL2SIM_V37_PROFILE):
        overlay = deepcopy(spec)
        if name == REAL2SIM_V25_PROFILE:
            expected_base = ZERO_HOLD_PROFILE
            expected_schema = "wheelbipe-coupled-real2sim-v25"
            status = "real2sim_v25_unqualified"
        elif name == REAL2SIM_V28_PROFILE:
            expected_base = REAL2SIM_V25_PROFILE
            expected_schema = "wheelbipe-coupled-real2sim-v28"
            status = "real2sim_v28_unqualified"
        elif name == REAL2SIM_V29_PROFILE:
            expected_base = REAL2SIM_V28_PROFILE
            expected_schema = "wheelbipe-coupled-real2sim-v29"
            status = "real2sim_v29_unqualified"
        elif name == REAL2SIM_V37_PROFILE:
            expected_base = REAL2SIM_V36_PROFILE
            expected_schema = "wheelbipe-coupled-real2sim-v37"
            status = "real2sim_v37_unqualified"
        elif name == REAL2SIM_V36_PROFILE:
            expected_base = REAL2SIM_V35_PROFILE
            expected_schema = "wheelbipe-coupled-real2sim-v36"
            status = "real2sim_v36_unqualified"
        elif name == REAL2SIM_V35_PROFILE:
            expected_base = REAL2SIM_V34_PROFILE
            expected_schema = "wheelbipe-coupled-real2sim-v35"
            status = "real2sim_v35_unqualified"
        elif name == REAL2SIM_V34_PROFILE:
            expected_base = REAL2SIM_V33_PROFILE
            expected_schema = "wheelbipe-coupled-real2sim-v34"
            status = "real2sim_v34_unqualified"
        elif name == REAL2SIM_V33_PROFILE:
            expected_base = REAL2SIM_V32_PROFILE
            expected_schema = "wheelbipe-coupled-real2sim-v33"
            status = "real2sim_v33_unqualified"
        elif name == REAL2SIM_V32_PROFILE:
            expected_base = REAL2SIM_V31_PROFILE
            expected_schema = "wheelbipe-coupled-real2sim-v32"
            status = "real2sim_v32_unqualified"
        elif name == REAL2SIM_V31_PROFILE:
            expected_base = REAL2SIM_V30_PROFILE
            expected_schema = "wheelbipe-coupled-real2sim-v31"
            status = "real2sim_v31_unqualified"
        else:
            expected_base = REAL2SIM_V29_PROFILE
            expected_schema = "wheelbipe-coupled-real2sim-v30"
            status = "real2sim_v30_unqualified"
            if "jump_pitch_transfer" in overlay:
                from .pitch_transfer import validate_transfer
                validate_transfer(overlay["jump_pitch_transfer"])
            if "imu_alignment_overrides" in overlay:
                imu_ov = overlay["imu_alignment_overrides"]
                deg = imu_ov.get("fixed_degrees") if isinstance(imu_ov, dict) else None
                if (not isinstance(deg, (list, tuple)) or len(deg) != 3
                        or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                   and math.isfinite(v) and 0. <= v <= 10. for v in deg)):
                    raise ValueError("imu_alignment_overrides.fixed_degrees must be 3 finite values in [0, 10] deg")
        if overlay["schema"] != expected_schema or overlay["base_profile"] != expected_base:
            raise ValueError(f"{name} requires {expected_base} as its base")
        spec = specification(expected_base)
        if "control_overrides" in overlay:
            ctrl_ov = overlay.pop("control_overrides")
            for nested in ("tuck_spring_compensation", "jump_pd_schedule"):
                if nested in ctrl_ov and isinstance(spec["control"].get(nested), dict):
                    spec["control"][nested].update(ctrl_ov.pop(nested))
            spec["control"].update(ctrl_ov)
        if "reward_policy_overrides" in overlay:
            rp_ov = overlay.pop("reward_policy_overrides")
            for nested in ("jump_request_cost_scales", "jump_push_flight_scales",
                           "jump_push_cost_scales", "jump_level_suppression"):
                if nested in rp_ov and isinstance(spec["reward_policy"].get(nested), dict):
                    spec["reward_policy"][nested].update(rp_ov.pop(nested))
            spec["reward_policy"].update(rp_ov)
        if "reward_overrides" in overlay:
            spec["reward_overrides"].update(overlay.pop("reward_overrides"))
        if "parameter_overrides" in overlay:
            spec["parameter_overrides"].update(overlay.pop("parameter_overrides"))
        if "stability_rewards_overrides" in overlay:
            stab_ov = overlay.pop("stability_rewards_overrides")
            for nested in ("reward_weights", "jump_pitch", "straight_yaw"):
                if nested in stab_ov and isinstance(spec["stability_rewards"].get(nested), dict):
                    spec["stability_rewards"][nested].update(stab_ov.pop(nested))
            spec["stability_rewards"].update(stab_ov)
        if "body_ringing_overrides" in overlay:
            ring_ov = overlay.pop("body_ringing_overrides")
            if "reward_weights" in ring_ov:
                spec["body_ringing"]["reward_weights"].update(ring_ov.pop("reward_weights"))
            spec["body_ringing"].update(ring_ov)
        if "oscillation_overrides" in overlay:
            osc_ov = overlay.pop("oscillation_overrides")
            if "reward_weights" in osc_ov:
                spec["oscillation"]["reward_weights"].update(osc_ov.pop("reward_weights"))
            spec["oscillation"].update(osc_ov)
        if "pitch_wheel_gain_regularization_overrides" in overlay:
            pw_ov = overlay.pop("pitch_wheel_gain_regularization_overrides")
            spec["pitch_wheel_gain_regularization"].update(pw_ov)
        if "terrain_reward_weights_overrides" in overlay:
            spec["terrain_reward_weights"].update(overlay.pop("terrain_reward_weights_overrides"))
        if "level_overrides" in overlay:
            spec["level"].update(overlay.pop("level_overrides"))
        if "position_hold_overrides" in overlay:
            hold_ov = overlay.pop("position_hold_overrides")
            if "lane_scale" in hold_ov:
                spec["position_hold"]["lane_scale"].update(hold_ov.pop("lane_scale"))
            spec["position_hold"].update(hold_ov)
        if "step_down_overrides" in overlay:
            sd_ov = overlay.pop("step_down_overrides")
            for nested in ("unlock", "calm", "success", "stumble", "event_bonuses", "support_recovery"):
                if nested in sd_ov and isinstance(spec["step_down"].get(nested), dict):
                    spec["step_down"][nested].update(sd_ov.pop(nested))
            spec["step_down"].update(sd_ov)
        if "bump_overrides" in overlay:
            bump_ov = overlay.pop("bump_overrides")
            for nested in ("unlock", "success", "event_bonuses", "reflex_reward", "scaled_during_window"):
                if nested in bump_ov and isinstance(spec["bump"].get(nested), dict):
                    spec["bump"][nested].update(bump_ov.pop(nested))
            spec["bump"].update(bump_ov)
        if "cornering_overrides" in overlay:
            cor_ov = overlay.pop("cornering_overrides")
            for nested in ("reward_weights", "evaluation"):
                if nested in cor_ov and isinstance(spec["cornering"].get(nested), dict):
                    spec["cornering"][nested].update(cor_ov.pop(nested))
            spec["cornering"].update(cor_ov)
        if "arc_commands_overrides" in overlay:
            arc_ov = overlay.pop("arc_commands_overrides")
            if "fast" in arc_ov and isinstance(spec["arc_commands"].get("fast"), dict):
                spec["arc_commands"]["fast"].update(arc_ov.pop("fast"))
            spec["arc_commands"].update(arc_ov)
        if "motion_overrides" in overlay:
            mot_ov = overlay.pop("motion_overrides")
            if "zero_speed_tracking" in mot_ov and "zero_speed_tracking" in spec["motion"]:
                spec["motion"]["zero_speed_tracking"].update(mot_ov.pop("zero_speed_tracking"))
            spec["motion"].update(mot_ov)
        if "jump_overrides" in overlay:
            jmp_ov = overlay.pop("jump_overrides")
            if "active_sequence" in jmp_ov and isinstance(spec["jump"].get("active_sequence"), dict):
                seq_ov = jmp_ov.pop("active_sequence")
                for sub_key in ("air_course", "crouch_course", "push_course", "launch", "v30_guards"):
                    if sub_key in seq_ov and isinstance(spec["jump"]["active_sequence"].get(sub_key), dict):
                        spec["jump"]["active_sequence"][sub_key].update(seq_ov.pop(sub_key))
                spec["jump"]["active_sequence"].update(seq_ov)
            for nested in ("sequence_objective", "moving_jump", "supported_push_tracking",
                           "crouch_profile", "pre_jump_height_sampling", "mastery_curriculum"):
                if nested in jmp_ov and isinstance(spec["jump"].get(nested), dict):
                    spec["jump"][nested].update(jmp_ov.pop(nested))
            spec["jump"].update(jmp_ov)
        if "phase_height_range_overrides" in overlay:
            for phase_name, hr in overlay.pop("phase_height_range_overrides").items():
                for phase_row in spec["phases"]:
                    if phase_row["name"] == phase_name:
                        phase_row["height_range_m"] = list(hr)
        spec.update(overlay, status=status)
    if course_updates is None:
        return spec
    if name not in SCALABLE or type(course_updates) is not int or course_updates <= 0:
        raise ValueError("Course scaling requires a scalable mixed profile and a positive update budget")
    original = spec["total_updates"]
    scale = lambda update: round(update*course_updates/original)
    for row in spec["phases"]:
        row["start_update"] = scale(row["start_update"])
    starts = [row["start_update"] for row in spec["phases"]]
    if len(set(starts)) != len(starts) or max(starts) >= course_updates:
        raise ValueError("Course budget is too short to retain every phase")
    spec["special_mode_starts"] = {key:scale(value) for key,value in spec["special_mode_starts"].items()}
    if "fast_forward_jump" in spec:
        spec["fast_forward_jump"]["ramp"] = list(map(scale, spec["fast_forward_jump"]["ramp"]))
    if "high_jump" in spec:
        spec["high_jump"]["ramp"] = list(map(scale, spec["high_jump"]["ramp"]))
    if "gimbal_scan" in spec:
        spec["gimbal_scan"]["ramp"] = list(map(scale, spec["gimbal_scan"]["ramp"]))
    if "spin_curriculum" in spec:
        spec["spin_curriculum"]["ramp"] = list(map(scale, spec["spin_curriculum"]["ramp"]))
    jump = spec["jump"]
    jump["difficulty_full_update"] = scale(jump["difficulty_full_update"])
    if "active_sequence" in jump:
        from .active_jump import validate_course
        for stage in jump["active_sequence"]["stages"]:
            stage["update"] = scale(stage["update"])
        air_course = jump["active_sequence"].get("air_course")
        if air_course and "strict_push_ramp" in air_course:
            air_course["strict_push_ramp"] = list(map(scale, air_course["strict_push_ramp"]))
        validate_course(jump)
    if "pre_jump_height_start_update" in jump:
        jump["pre_jump_height_start_update"] = scale(jump["pre_jump_height_start_update"])
    if "pre_jump_height_full_update" in jump:
        jump["pre_jump_height_full_update"] = scale(jump["pre_jump_height_full_update"])
    if "mastery_curriculum" in jump:
        mc = jump["mastery_curriculum"]
        for key in ("min_update", "hold_updates", "stage1_ramp_updates", "stage2_ramp_updates"):
            mc[key] = max(1, scale(mc[key]))
        if "stage2_fallback_updates" in mc and mc["stage2_fallback_updates"] is not None:
            mc["stage2_fallback_updates"] = max(1, scale(mc["stage2_fallback_updates"]))
    for key in ("start_update","full_update"):
        jump["moving_jump"][key] = scale(jump["moving_jump"][key])
    if "platform" in spec:
        for key in ("start_update","full_update"):
            spec["platform"]["unlock"][key] = scale(spec["platform"]["unlock"][key])
        if "recovery_practice" in spec["platform"]:
            practice = spec["platform"]["recovery_practice"]
            practice["enable_update"] = scale(practice["enable_update"])
            practice["deck_ramp_updates"] = list(map(scale, practice["deck_ramp_updates"]))
    for name in ("slope", "step_down", "bump"):
        if name in spec:
            for key in ("start_update", "full_update"):
                spec[name]["unlock"][key] = scale(spec[name]["unlock"][key])
    if "step_down" in spec:
        spec["step_down"]["speed_ramp"] = list(map(scale, spec["step_down"]["speed_ramp"]))
        if spec["step_down"].get("heading_ramp") is not None:
            spec["step_down"]["heading_ramp"] = list(map(scale, spec["step_down"]["heading_ramp"]))
    if "slope" in spec:
        spec["slope"]["spin"]["rpm_ramp"] = list(map(scale, spec["slope"]["spin"]["rpm_ramp"]))
        spec["slope"]["spin"]["late_update"] = scale(spec["slope"]["spin"]["late_update"])
        for key in ("probability_ramp", "angle_limit_ramp"):
            spec["slope"]["jump"][key] = list(map(scale, spec["slope"]["jump"][key]))
        if "balls" in spec:
            spec["balls"]["coverage_ramp"] = list(map(scale, spec["balls"]["coverage_ramp"]))
        spec["retention"]["every_updates"] = max(1, scale(spec["retention"]["every_updates"]))
    if (jump["difficulty_full_update"] <= 0
            or jump["moving_jump"]["start_update"] >= jump["moving_jump"]["full_update"]):
        raise ValueError("Course budget collapses the jump progression")
    spec["total_updates"] = course_updates
    spec["course_scaling"] = dict(source_total_updates=original,total_updates=course_updates,
        method="linear update milestones; physical episode timing, task quotas and reward scales unchanged")
    return spec


def profile_sha256(name="foundation-v1", course_updates=None, *, step_up_fraction=None, step_up_noise_std=None):
    if (course_updates is None and name not in (STEP_UP_PROFILE, *RIGID_PROFILES)
            and step_up_fraction is None and step_up_noise_std is None):
        return hashlib.sha256(PROFILE_PATHS[name].read_bytes()).hexdigest()
    spec = specification(name, course_updates, step_up_fraction=step_up_fraction, step_up_noise_std=step_up_noise_std)
    return hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def apply_control_overrides(cfg, *, kp=None, kd=None, overtravel=None, overtravel_scope=None,
                            tuck_mode=None, tuck_gain=None, tuck_cap_nm=None):
    """Keep training and independent evaluation on the same actuator contract."""
    from .training_contract import resolve_leg_pd_gains, target_overtravel_rad
    from .control import validate_tuck_compensation
    cfg.port_leg_kp,cfg.port_leg_kd = resolve_leg_pd_gains(
        cfg.port_leg_kp if kp is None else kp,cfg.port_leg_kd if kd is None else kd)
    if overtravel is not None:
        cfg.port_leg_target_overtravel_rad = target_overtravel_rad(overtravel)
    if overtravel_scope is not None:
        if overtravel_scope not in ("all","jump-request"):
            raise ValueError("Virtual target overtravel scope must be all or jump-request")
        cfg.port_leg_target_overtravel_scope = overtravel_scope
    settings = deepcopy(cfg.port_tuck_spring_compensation)
    for key,value in (("mode",tuck_mode),("gain",tuck_gain),("cap_nm",tuck_cap_nm)):
        if value is not None:
            settings[key] = value
    cfg.port_tuck_spring_compensation = validate_tuck_compensation(settings)


def phase_for_update(completed_updates, spec=None):
    if not isinstance(completed_updates, int) or completed_updates < 0:
        raise ValueError("Completed updates must be a nonnegative integer")
    phases = (spec or specification())["phases"]
    return max((row for row in phases if row["start_update"] <= completed_updates),
               key=lambda row: row["start_update"])


def apply_phase(cfg, completed_updates, spec=None):
    if spec is None:
        spec = specification(getattr(cfg,"port_training_profile","foundation-v1"),
                             getattr(cfg,"port_course_updates",None))
    phase = phase_for_update(completed_updates, spec)
    cfg.commands.ranges.lin_vel_x = (-phase["vx_max_m_s"], phase["vx_max_m_s"])
    cfg.commands.ranges.ang_vel_z = (-phase["yaw_max_rad_s"], phase["yaw_max_rad_s"])
    cfg.commands.rel_standing_envs = phase["standing_fraction"]
    cfg.height_range = list(phase["height_range_m"])
    cfg.leg_length_range = list(phase["reset_leg_length_m"])
    cfg.leg_angle_range = list(phase["reset_leg_angle_rad"])
    cfg.use_predefined_leg_random_start = phase["predefined_ground_start"]
    return phase


def configure_profile(cfg, name, *, course_updates=None, step_up_fraction=None, step_up_noise_std=None):
    if name not in ("legacy", *PROFILE_PATHS):
        raise ValueError("Unknown Wheelbipe training profile: "+name)
    cfg.port_training_profile = name
    cfg.port_course_updates = course_updates
    from .control import DEFAULT_TUCK_COMPENSATION
    cfg.port_leg_target_overtravel_rad = 0.
    cfg.port_leg_target_overtravel_scope = "all"
    cfg.port_tuck_spring_compensation = deepcopy(DEFAULT_TUCK_COMPENSATION)
    cfg.port_jump_pd_schedule = None
    cfg.port_gas_feedforward = True
    cfg.port_reward_motor_only = False
    cfg.port_review_updates = ()
    cfg.port_behavior_auto_exit_enabled = False
    cfg.port_real2sim = None
    cfg.port_ppo_overrides = {}
    cfg.port_motion = None
    if name == "legacy":
        if course_updates is not None:
            raise ValueError("Legacy training does not support course scaling")
        if step_up_fraction is not None or step_up_noise_std is not None:
            raise ValueError("Step-up sampling overrides require the V15 profile")
        return
    step_up = dict(step_up_fraction=step_up_fraction, step_up_noise_std=step_up_noise_std)
    spec = specification(name,course_updates,**step_up)
    cfg.port_profile_sha256 = profile_sha256(name,course_updates,**step_up)
    if "real2sim" in spec:
        from .real2sim import load
        cfg.port_real2sim = load(spec["real2sim"])
    if name in ("foundation-jump-v11", "foundation-jump-v12", "foundation-jump-v13", STEP_UP_PROFILE):
        from .real2sim import V11_SCHEMA
        calibration = cfg.port_real2sim or {}
        if (calibration.get("schema") != V11_SCHEMA
                or spec.get("native_physics_hz") != calibration["leg_transmission"]["native_physics_hz"]
                or not math.isclose(1./spec["feedback_pd_hz"], calibration["physics_dt_s"])):
            raise ValueError(f"{name} requires the complete V11 real2sim calibration contract")
    elif name in RIGID_PROFILES:
        from .real2sim import V20_RIGID_SCHEMA, V25_COUPLED_SCHEMA, V28_COUPLED_SCHEMA, V29_COUPLED_SCHEMA
        expected_schema = (
            V29_COUPLED_SCHEMA if name in (REAL2SIM_V29_PROFILE, REAL2SIM_V30_PROFILE, REAL2SIM_V31_PROFILE, REAL2SIM_V32_PROFILE, REAL2SIM_V33_PROFILE, REAL2SIM_V34_PROFILE, REAL2SIM_V35_PROFILE, REAL2SIM_V36_PROFILE, REAL2SIM_V37_PROFILE)
            else (
                V28_COUPLED_SCHEMA if name == REAL2SIM_V28_PROFILE
                else (V25_COUPLED_SCHEMA if name == REAL2SIM_V25_PROFILE else V20_RIGID_SCHEMA)
            )
        )
        calibration = cfg.port_real2sim or {}
        if (calibration.get("schema") != expected_schema
                or spec["native_physics_hz"] != spec["feedback_pd_hz"]
                or not math.isclose(1./spec["feedback_pd_hz"], calibration["physics_dt_s"])):
            raise ValueError(f"{name} requires its declared rigid identified drivetrain at its 200 Hz feedback clock")
    cfg.port_ppo_overrides = dict(spec.get("ppo_overrides", {}))
    if set(cfg.port_ppo_overrides) - {"init_noise_std"}:
        raise ValueError("Only the declared PPO init_noise_std override is supported")
    cfg.port_gas_feedforward = spec["gas_cancellation_feedforward"]
    if "control" in spec:
        from .control import validate_jump_pd_schedule, validate_tuck_compensation
        from .training_contract import resolve_leg_pd_gains
        control = spec["control"]
        cfg.port_leg_kp, cfg.port_leg_kd = resolve_leg_pd_gains(
            control["leg_kp_nm_per_rad"], control["leg_kd_nm_s_per_rad"])
        cfg.port_leg_target_overtravel_rad = control["virtual_pair_overtravel_rad"]
        cfg.port_leg_target_overtravel_scope = control["virtual_pair_overtravel_scope"]
        cfg.port_tuck_spring_compensation = deepcopy(validate_tuck_compensation(
            control["tuck_spring_compensation"]))
        if "jump_pd_schedule" in control:
            cfg.port_jump_pd_schedule = deepcopy(validate_jump_pd_schedule(control["jump_pd_schedule"]))
    cfg.port_reward_motor_only = True
    # User 2026-11-03: behavior diagnostics must never interrupt PPO. Historical
    # v1 review metadata remains immutable but no longer schedules learner exits.
    cfg.rewards = deepcopy(cfg.rewards)
    cfg.rewards.update(spec["reward_overrides"])
    for key, value in spec["parameter_overrides"].items():
        setattr(cfg, key, value)
    cfg.commands = deepcopy(cfg.commands)
    # Early random heading targets otherwise saturate yaw even when ordinary
    # yaw sampling is narrow. Train explicit yaw commands in every new phase.
    cfg.commands.heading_command = False
    cfg.commands.rel_heading_envs = 0.
    for mode_name, mode in cfg.commands.special_modes.items():
        mode.iteration_start = spec["special_mode_starts"].get(mode_name, spec["total_updates"])
    cfg.use_leg_random_start = True
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}
    apply_phase(cfg, 0, spec)
    if name.startswith("foundation-jump-"):
        from .mixed_curriculum import reward_names, validate
        validate(spec)
        cfg.port_mixed_spec = spec
        cfg.rewards.update({key: 1. for key in reward_names(spec)})
        if "wheel_power" in spec:
            cfg.rewards["wheel_power_excess"] = spec["wheel_power"]["penalty_weight"]
        cfg.rewards.update(spec.get("terrain_reward_weights", {}))
        cfg.rewards.update(spec.get("oscillation", {}).get("reward_weights", {}))
        cfg.rewards.update(spec.get("body_ringing", {}).get("reward_weights", {}))
        cfg.rewards.update(spec.get("roll_damping", {}).get("reward_weights", {}))
        cfg.rewards.update(spec.get("wheel_stillness", {}).get("reward_weights", {}))
        cfg.rewards.update(spec.get("cornering", {}).get("reward_weights", {}))
        cfg.rewards.update(spec.get("stability_rewards", {}).get("reward_weights", {}))
        if "motion" in spec:
            from .motion import observation_contract
            cfg.port_motion = deepcopy(spec["motion"])
            cfg.rewards.update(spec["motion_reward_weights"])
            cfg.observation_space = observation_contract(spec)["actor_dim"]
            # The source's auxiliary policy_hist remains one frame. The
            # adapter owns the tick-aware history returned as policy below.
            cfg.use_frame_stack = False
        if "balls" in spec and hasattr(cfg, "sim"):
            for key, value in spec["balls"]["physx_buffers"].items():
                setattr(cfg.sim.physx, key, value)


def electrical_reward_terms(motor, velocity, previous, before_previous):
    """Motor order is (left rear, front, wheel, right rear, front, wheel)."""
    legs = [0, 1, 3, 4]
    wheels = [2, 5]
    delta = motor-previous
    second = motor-2.*previous+before_previous
    return dict(joint_torque=motor.square().sum(-1),
        wheel_power=(motor[:,wheels]*velocity[:,wheels]).clamp_min(0.).sum(-1),
        torque_rate=delta.square().sum(-1),
        torque_smoothness_leg=second[:,legs].square().sum(-1),
        torque_smoothness_wheel=second[:,wheels].square().sum(-1))


def behavior_gate(receipt, spec=None):
    """Offline historical-v1 score only; never a learner continuation control."""
    gate = (spec or specification())["review_gate"]
    errors = []
    if receipt.get("status") != "complete" or receipt.get("ppo_updates") != 0:
        return dict(passed=False, errors=["Native inference did not complete without PPO"])
    arguments = receipt.get("arguments",{})
    if (arguments.get("seed")!=gate["seed"] or arguments.get("vehicle")!="port"
            or arguments.get("control")!="actor" or arguments.get("training_profile")!="foundation-v1"):
        errors.append("Inference identity/seed differs from the gate")
    cases = {row["case"]: row for row in receipt.get("cases", [])}
    for name in gate["cases"]:
        if name not in cases:
            errors.append("Missing case: "+name)
            continue
        row = cases[name]
        w = row["windows"]["tail_half"]
        if row["envs"] != gate["envs"] or row["duration_s"] != gate["seconds_per_case"]:
            errors.append(name+": population/duration differs from the gate")
        if row["resets"] > gate["maximum_resets_per_case"]:
            errors.append(name+": reset occurred")
        speed = w["vx_m_s"]["mean"]
        expected_command = {"stand_mid":[0.,0.,.305],"forward":[.5,0.,.305],"reverse":[-.5,0.,.305]}[name]
        if row["command"]!=expected_command:
            errors.append(name+": fixed command differs from the gate")
        if not all(math.isfinite(float(value)) for value in (speed,w["vx_m_s"]["abs_mean"],
                w["tilt_deg"]["mean"],w["height_error_m"]["abs_mean"])):
            errors.append(name+": nonfinite summary")
        stand_limit = gate["maximum_mean_abs_stand_speed_m_s"]
        if name == "stand_mid" and stand_limit is not None and w["vx_m_s"]["abs_mean"] > stand_limit:
            errors.append(name+": excessive residual speed")
        if name == "forward" and not gate["minimum_forward_mean_speed_m_s"] <= speed <= gate["maximum_forward_mean_speed_m_s"]:
            errors.append(name+": forward tracking outside review range")
        if name == "reverse" and not gate["minimum_reverse_mean_speed_m_s"] <= speed <= gate["maximum_reverse_mean_speed_m_s"]:
            errors.append(name+": reverse tracking outside review range")
        if w["tilt_deg"]["mean"] > gate["maximum_mean_tilt_degrees"]:
            errors.append(name+": excessive mean tilt")
        # The audit records E|height-command| directly, avoiding cancellation
        # between high and low lanes in a mean-height-only check.
        if w["height_error_m"]["abs_mean"] > gate["maximum_mean_absolute_height_error_m"]:
            errors.append(name+": excessive height error")
    return dict(passed=not errors, errors=errors, qualification=False, scope=gate["scope"])
