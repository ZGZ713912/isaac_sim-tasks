"""Declarative profile loader with generic deep-merge inheritance and budget scaling.

New training profiles drop a JSON file in ``configs/profiles/`` optionally
declaring ``"base_profile": "v37_baseline"`` plus nested overrides, requiring
no Python code changes in the loader.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from wheelleg.paths import PROFILE_DIR, ROOT

DEFAULT_PROFILE = "v37_baseline"
REAL2SIM_V37_PROFILE = "foundation-jump-v37"

PROFILE_ALIASES = {
    alias: f"v{version}_baseline"
    for version in (35, 36, 37)
    for alias in (f"v{version}", f"foundation-jump-v{version}")
}

POLICY_HZ = 50
PHYSICS_CHOICES = (200, 400, 500, 1000, 2000)


def _discover_profiles(profile_dir: Path = PROFILE_DIR) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    if profile_dir.is_dir():
        for path in sorted(profile_dir.glob("*.json")):
            paths[path.stem] = path
    for alias, target in PROFILE_ALIASES.items():
        if target in paths:
            paths[alias] = paths[target]
    return paths


def available_profiles(profile_dir: Path = PROFILE_DIR) -> dict[str, Path]:
    """Return canonical profile names and compatibility aliases mapped to JSON files."""
    return _discover_profiles(profile_dir)


def resolve_profile_path(name: str | Path, *, profile_dir: Path = PROFILE_DIR) -> Path:
    """Resolve a profile name, alias, or explicit JSON file path."""
    if isinstance(name, Path) or (isinstance(name, str) and (name.endswith(".json") or "/" in name)):
        path = Path(name)
        if not path.is_absolute():
            path = (ROOT / path).resolve()
        if not path.is_file():
            raise ValueError(f"Training profile file not found: {name}")
        return path
    profiles = _discover_profiles(profile_dir)
    if name not in profiles:
        raise ValueError(f"Unknown Wheelbipe training profile: {name}")
    return profiles[name]


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge nested dictionaries without mutating inputs."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_profile_file(path: Path, *, _seen: tuple[Path, ...] = (), profile_dir: Path = PROFILE_DIR) -> dict:
    """Load a declarative profile JSON and recursively resolve optional ``base_profile``."""
    resolved = path.resolve()
    if resolved in _seen:
        cycle = " -> ".join(p.name for p in (*_seen, resolved))
        raise ValueError(f"Cyclic base_profile inheritance: {cycle}")
    raw = json.loads(resolved.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"Training profile must be a JSON object: {resolved}")
    base_name = raw.get("base_profile")
    if base_name is None:
        return raw
    base_path = resolve_profile_path(base_name, profile_dir=profile_dir)
    base_spec = load_profile_file(base_path, _seen=(*_seen, resolved), profile_dir=profile_dir)
    overlay = deepcopy(raw)
    overlay.pop("base_profile", None)
    phase_heights = overlay.pop("phase_height_range_overrides", None)
    # A new motor model can have a completely different set of parameters.
    replacements = overlay.pop("replace_sections", [])
    if not isinstance(replacements, list) or any(
        not isinstance(key, str) or key not in base_spec or key not in overlay for key in replacements
    ):
        raise ValueError("replace_sections must list sections present in both profiles")
    merged = deep_merge({k: v for k, v in base_spec.items() if k not in replacements}, overlay)
    if phase_heights is not None:
        phases = {row["name"]: row for row in merged["phases"]}
        for phase_name, height_range in phase_heights.items():
            if phase_name not in phases:
                raise ValueError(f"Unknown curriculum phase: {phase_name}")
            phases[phase_name]["height_range_m"] = list(height_range)
    return merged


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
    cfg.sim.dt = 1.0 / native_hz
    cfg.decimation = cfg.sim.render_interval = native_hz // POLICY_HZ


def solver_settings(
    spec,
    *,
    solver_type=None,
    position_iterations=None,
    velocity_iterations=None,
    default_position_iterations=12,
    default_velocity_iterations=6,
):
    """Resolve explicit CLI choices over the frozen profile's solver defaults."""
    defaults = spec.get("physics_solver", {})
    kind = defaults.get("type", "tgs") if solver_type is None else solver_type
    position = (
        defaults.get("position_iterations", default_position_iterations)
        if position_iterations is None
        else position_iterations
    )
    velocity = (
        defaults.get("velocity_iterations", default_velocity_iterations)
        if velocity_iterations is None
        else velocity_iterations
    )
    if (
        kind not in ("tgs", "pgs")
        or type(position) is not int
        or type(velocity) is not int
        or not 1 <= position <= 255
        or not 0 <= velocity <= 255
    ):
        raise ValueError("PhysX solver requires tgs/pgs, 1..255 position and 0..255 velocity iterations")
    return dict(type=kind, position_iterations=position, velocity_iterations=velocity)


def scale_course_budget(spec: dict, course_updates: int) -> dict:
    """Linearly rescale curriculum milestones to an explicit update budget."""
    if type(course_updates) is not int or course_updates <= 0:
        raise ValueError("Course scaling requires a positive integer update budget")
    spec = deepcopy(spec)
    original = spec["total_updates"]
    scale = lambda update: round(update * course_updates / original)

    for row in spec["phases"]:
        row["start_update"] = scale(row["start_update"])
    starts = [row["start_update"] for row in spec["phases"]]
    if len(set(starts)) != len(starts) or max(starts) >= course_updates:
        raise ValueError("Course budget is too short to retain every phase")

    spec["special_mode_starts"] = {k: scale(v) for k, v in spec["special_mode_starts"].items()}
    for ramp_key in ("fast_forward_jump", "high_jump", "gimbal_scan", "spin_curriculum"):
        if ramp_key in spec:
            spec[ramp_key]["ramp"] = list(map(scale, spec[ramp_key]["ramp"]))

    jump = spec["jump"]
    jump["difficulty_full_update"] = scale(jump["difficulty_full_update"])
    if "active_sequence" in jump:
        from wheelleg.rewards.active_jump import validate_course

        for stage in jump["active_sequence"]["stages"]:
            stage["update"] = scale(stage["update"])
        air_course = jump["active_sequence"].get("air_course")
        if air_course and "strict_push_ramp" in air_course:
            air_course["strict_push_ramp"] = list(map(scale, air_course["strict_push_ramp"]))
        validate_course(jump)
    for key in ("pre_jump_height_start_update", "pre_jump_height_full_update"):
        if key in jump:
            jump[key] = scale(jump[key])
    if "mastery_curriculum" in jump:
        mc = jump["mastery_curriculum"]
        for key in ("min_update", "hold_updates", "stage1_ramp_updates", "stage2_ramp_updates"):
            mc[key] = max(1, scale(mc[key]))
        if mc.get("stage2_fallback_updates") is not None:
            mc["stage2_fallback_updates"] = max(1, scale(mc["stage2_fallback_updates"]))
    for key in ("start_update", "full_update"):
        jump["moving_jump"][key] = scale(jump["moving_jump"][key])

    if "platform" in spec:
        for key in ("start_update", "full_update"):
            spec["platform"]["unlock"][key] = scale(spec["platform"]["unlock"][key])
        if "recovery_practice" in spec["platform"]:
            practice = spec["platform"]["recovery_practice"]
            practice["enable_update"] = scale(practice["enable_update"])
            practice["deck_ramp_updates"] = list(map(scale, practice["deck_ramp_updates"]))

    for terrain_name in ("slope", "step_down", "bump"):
        if terrain_name in spec:
            for key in ("start_update", "full_update"):
                spec[terrain_name]["unlock"][key] = scale(spec[terrain_name]["unlock"][key])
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

    if (
        jump["difficulty_full_update"] <= 0
        or jump["moving_jump"]["start_update"] >= jump["moving_jump"]["full_update"]
    ):
        raise ValueError("Course budget collapses the jump progression")

    spec["total_updates"] = course_updates
    spec["course_scaling"] = dict(
        source_total_updates=original,
        total_updates=course_updates,
        method="linear update milestones; physical episode timing, task quotas and reward scales unchanged",
    )
    return spec


def specification(
    name: str | Path = DEFAULT_PROFILE, course_updates: int | None = None, *, profile_dir: Path = PROFILE_DIR
) -> dict:
    """Load and optionally rescale a training profile specification."""
    path = resolve_profile_path(name, profile_dir=profile_dir)
    spec = load_profile_file(path, profile_dir=profile_dir)
    if course_updates is not None:
        spec = scale_course_budget(spec, course_updates)
    return spec


def profile_sha256(
    name: str | Path = DEFAULT_PROFILE, course_updates: int | None = None, *, profile_dir: Path = PROFILE_DIR
) -> str:
    spec = specification(name, course_updates, profile_dir=profile_dir)
    return spec_sha256(spec)


def spec_sha256(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def apply_control_overrides(
    cfg,
    *,
    kp=None,
    kd=None,
    overtravel=None,
    overtravel_scope=None,
    tuck_mode=None,
    tuck_gain=None,
    tuck_cap_nm=None,
):
    """Keep training and independent evaluation on the same actuator contract."""
    from .contract import resolve_leg_pd_gains, target_overtravel_rad
    from wheelleg.hardware.control import validate_tuck_compensation

    cfg.port_leg_kp, cfg.port_leg_kd = resolve_leg_pd_gains(
        cfg.port_leg_kp if kp is None else kp,
        cfg.port_leg_kd if kd is None else kd,
    )
    if overtravel is not None:
        cfg.port_leg_target_overtravel_rad = target_overtravel_rad(overtravel)
    if overtravel_scope is not None:
        if overtravel_scope not in ("all", "jump-request"):
            raise ValueError("Virtual target overtravel scope must be all or jump-request")
        cfg.port_leg_target_overtravel_scope = overtravel_scope
    settings = deepcopy(cfg.port_tuck_spring_compensation)
    for key, value in (("mode", tuck_mode), ("gain", tuck_gain), ("cap_nm", tuck_cap_nm)):
        if value is not None:
            settings[key] = value
    cfg.port_tuck_spring_compensation = validate_tuck_compensation(settings)


def phase_for_update(completed_updates: int, spec=None):
    if not isinstance(completed_updates, int) or completed_updates < 0:
        raise ValueError("Completed updates must be a nonnegative integer")
    phases = (spec or specification())["phases"]
    return max(
        (row for row in phases if row["start_update"] <= completed_updates),
        key=lambda row: row["start_update"],
    )


def apply_phase(cfg, completed_updates: int, spec=None):
    if spec is None:
        spec = specification(
            getattr(cfg, "port_training_profile", DEFAULT_PROFILE),
            getattr(cfg, "port_course_updates", None),
        )
    phase = phase_for_update(completed_updates, spec)
    cfg.commands.ranges.lin_vel_x = (-phase["vx_max_m_s"], phase["vx_max_m_s"])
    cfg.commands.ranges.ang_vel_z = (-phase["yaw_max_rad_s"], phase["yaw_max_rad_s"])
    cfg.commands.rel_standing_envs = phase["standing_fraction"]
    cfg.height_range = list(phase["height_range_m"])
    cfg.leg_length_range = list(phase["reset_leg_length_m"])
    cfg.leg_angle_range = list(phase["reset_leg_angle_rad"])
    cfg.use_predefined_leg_random_start = phase["predefined_ground_start"]
    return phase


def configure_profile(
    cfg,
    name: str | Path = DEFAULT_PROFILE,
    *,
    course_updates: int | None = None,
    resolved: dict | None = None,
):
    """Apply a declarative training profile to an Isaac Lab environment config."""
    from wheelleg.hardware.control import (
        DEFAULT_TUCK_COMPENSATION,
        validate_jump_pd_schedule,
        validate_tuck_compensation,
    )
    from wheelleg.curriculum.mixed import reward_names, validate
    from wheelleg.rewards.motion import observation_contract
    from wheelleg.sim.real2sim import V29_COUPLED_SCHEMA, load as load_real2sim
    from .contract import resolve_leg_pd_gains

    spec = specification(name, course_updates) if resolved is None else deepcopy(resolved)
    cfg.port_training_profile = str(name)
    cfg.port_course_updates = course_updates
    cfg.port_profile_sha256 = spec_sha256(spec)
    cfg.port_leg_target_overtravel_rad = 0.0
    cfg.port_leg_target_overtravel_scope = "all"
    cfg.port_tuck_spring_compensation = deepcopy(DEFAULT_TUCK_COMPENSATION)
    cfg.port_jump_pd_schedule = None
    cfg.port_gas_feedforward = spec["gas_cancellation_feedforward"]
    cfg.port_reward_motor_only = True
    cfg.port_review_updates = ()
    cfg.port_behavior_auto_exit_enabled = False
    cfg.port_real2sim = load_real2sim(spec["real2sim"]) if "real2sim" in spec else None

    if cfg.port_real2sim is not None:
        if (
            cfg.port_real2sim.get("schema") != V29_COUPLED_SCHEMA
            or spec["native_physics_hz"] != spec["feedback_pd_hz"]
            or not math.isclose(1.0 / spec["feedback_pd_hz"], cfg.port_real2sim["physics_dt_s"])
        ):
            raise ValueError(
                f"{name} requires its declared coupled real2sim drivetrain at its 200 Hz feedback clock"
            )

    cfg.port_ppo_overrides = dict(spec.get("ppo_overrides", {}))
    if set(cfg.port_ppo_overrides) - {"init_noise_std"}:
        raise ValueError("Only the declared PPO init_noise_std override is supported")

    if "control" in spec:
        control = spec["control"]
        cfg.port_leg_kp, cfg.port_leg_kd = resolve_leg_pd_gains(
            control["leg_kp_nm_per_rad"], control["leg_kd_nm_s_per_rad"]
        )
        cfg.port_leg_target_overtravel_rad = control["virtual_pair_overtravel_rad"]
        cfg.port_leg_target_overtravel_scope = control["virtual_pair_overtravel_scope"]
        cfg.port_tuck_spring_compensation = deepcopy(
            validate_tuck_compensation(control["tuck_spring_compensation"])
        )
        if "jump_pd_schedule" in control:
            cfg.port_jump_pd_schedule = deepcopy(validate_jump_pd_schedule(control["jump_pd_schedule"]))

    cfg.rewards = deepcopy(cfg.rewards)
    cfg.rewards.update(spec["reward_overrides"])
    for key, value in spec["parameter_overrides"].items():
        setattr(cfg, key, value)

    cfg.commands = deepcopy(cfg.commands)
    cfg.commands.heading_command = False
    cfg.commands.rel_heading_envs = 0.0
    for mode_name, mode in cfg.commands.special_modes.items():
        mode.iteration_start = spec["special_mode_starts"].get(mode_name, spec["total_updates"])

    cfg.use_leg_random_start = True
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}
    apply_phase(cfg, 0, spec)

    validate(spec)
    cfg.port_mixed_spec = spec
    cfg.rewards.update({key: 1.0 for key in reward_names(spec)})
    if "wheel_power" in spec:
        cfg.rewards["wheel_power_excess"] = spec["wheel_power"]["penalty_weight"]
    cfg.rewards.update(spec.get("terrain_reward_weights", {}))
    for section in (
        "oscillation",
        "body_ringing",
        "roll_damping",
        "wheel_stillness",
        "cornering",
        "stability_rewards",
    ):
        cfg.rewards.update(spec.get(section, {}).get("reward_weights", {}))

    if "motion" in spec:
        cfg.port_motion = deepcopy(spec["motion"])
        cfg.rewards.update(spec["motion_reward_weights"])
        cfg.observation_space = observation_contract(spec)["actor_dim"]
        cfg.use_frame_stack = False
    else:
        cfg.port_motion = None

    if "balls" in spec and hasattr(cfg, "sim"):
        for key, value in spec["balls"]["physx_buffers"].items():
            setattr(cfg.sim.physx, key, value)


def electrical_reward_terms(motor, velocity, previous, before_previous):
    """Motor order is (left rear, front, wheel, right rear, front, wheel)."""
    legs = [0, 1, 3, 4]
    wheels = [2, 5]
    delta = motor - previous
    second = motor - 2.0 * previous + before_previous
    return dict(
        joint_torque=motor.square().sum(-1),
        wheel_power=(motor[:, wheels] * velocity[:, wheels]).clamp_min(0.0).sum(-1),
        torque_rate=delta.square().sum(-1),
        torque_smoothness_leg=second[:, legs].square().sum(-1),
        torque_smoothness_wheel=second[:, wheels].square().sum(-1),
    )
