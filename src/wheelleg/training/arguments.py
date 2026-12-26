"""Train a wheel-leg policy or run a native preflight, benchmark or evaluation."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from wheelleg.config import (
    DEFAULT_PROFILE,
    PHYSICS_CHOICES,
    POLICY_HZ,
    physics_frequency,
    solver_settings,
    specification,
)
from wheelleg.config.contract import (
    DEFAULT_LEG_ARMATURE_KG_M2,
    constraint_limit_m,
    leg_armature_kg_m2,
    projection_penalty,
    resolve_leg_pd_gains,
    target_overtravel_rad,
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("preflight", "train", "evaluate", "benchmark"), default="train")
    parser.add_argument(
        "--benchmark-course-update",
        type=int,
        default=20000,
        help="Fresh diagnostic PPO benchmark only: fixed course clock, never used by a managed experiment",
    )
    parser.add_argument(
        "--preflight-course-update",
        type=int,
        help="Select a fixed curriculum phase for a zero-PPO native preflight",
    )
    parser.add_argument(
        "--iteration-time-limit-s",
        type=float,
        help="Save and stop managed training at the first completed update at or above this PPO seconds limit",
    )
    parser.add_argument(
        "--benchmark-without-balls",
        action="store_true",
        help="Diagnostic benchmark only: omit ball rigid bodies, retaining the same task quotas",
    )
    parser.add_argument("--task", choices=("flat", "rough"), default="flat")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, help="Defaults to the profile budget, or 50 for benchmark")
    parser.add_argument(
        "--course-updates",
        type=int,
        default=None,
        help="Scale the curriculum milestones of a supported profile; training iterations must match",
    )
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=107)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--sampling-backend",
        choices=("eager", "cuda-graph", "gpu-compiled"),
        help="GPU sampling execution backend; gpu-compiled is the default for CUDA training and probes",
    )
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument(
        "--profile-sampling",
        action="store_true",
        help="Preflight only: record four steady policy steps after four warmup steps",
    )
    parser.add_argument("--randomization-profile", default="requested")
    parser.add_argument("--randomization-strength", type=float, default=1.0)
    parser.add_argument(
        "--wheel-power-stress",
        action="store_true",
        help="Zero-PPO preflight only: alternate high wheel demands to exercise the shared limiter",
    )
    parser.add_argument(
        "--wheel-referee-w",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="V37 referee power range in W before buffer and boost. Use equal values for a fixed base.",
    )
    parser.add_argument("--wheel-boost-probability", type=float, help="V37 per-episode Shift probability")
    parser.add_argument(
        "--wheel-hard-ramp",
        type=float,
        nargs=2,
        metavar=("START", "END"),
        help="V37 course fractions for the transition from penalty only to strict shared power",
    )
    parser.add_argument(
        "--training-profile",
        default=DEFAULT_PROFILE,
        help="Profile name in configs/profiles/ (e.g. v37_baseline, foundation-jump-v37) or path to a profile JSON",
    )
    parser.add_argument(
        "--gas-feedforward",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly override cancellation of the physical spring torque; the spring itself is retained",
    )
    parser.add_argument(
        "--solver-type",
        choices=("tgs", "pgs"),
        default=None,
        help="Explicit PhysX solver; otherwise use the frozen profile default",
    )
    parser.add_argument("--solver-position-iterations", type=int, default=None)
    parser.add_argument("--solver-velocity-iterations", type=int, default=None)
    parser.add_argument(
        "--external-forces-every-iteration", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--physics-hz",
        type=int,
        choices=PHYSICS_CHOICES,
        default=None,
        help="Native integration frequency, using the selected profile's rate by default",
    )
    parser.add_argument(
        "--policy-hz",
        type=int,
        choices=(POLICY_HZ,),
        default=POLICY_HZ,
        help="The Wheelbipe policy and history clock",
    )
    parser.add_argument(
        "--leg-armature",
        type=float,
        default=0.015795,
        help="Additional inertia on each of the four driven leg axes, kg*m^2",
    )
    parser.add_argument(
        "--leg-kp", type=float, default=None, help="Override profile Kp with one value for all leg axes"
    )
    parser.add_argument(
        "--leg-kd", type=float, default=None, help="Override profile Kd with one value for all leg axes"
    )
    parser.add_argument(
        "--leg-target-overtravel-rad",
        type=float,
        default=None,
        help="Virtual pair-target extension per boundary; actual mechanical protection is unchanged",
    )
    parser.add_argument("--leg-target-overtravel-scope", choices=("all", "jump-request"), default=None)
    parser.add_argument("--tuck-spring-compensation", choices=("off", "model"), default=None)
    parser.add_argument("--tuck-spring-gain", type=float, default=None)
    parser.add_argument("--tuck-spring-cap-nm", type=float, default=None)
    parser.add_argument(
        "--leg-target-projection-penalty",
        type=float,
        default=None,
        help="Cost weight for unreachable leg targets in rad^2; defaults to the profile setting",
    )
    parser.add_argument(
        "--max-constraint-gap-mm",
        type=float,
        default=None,
        help="Optional historical policy-sampled gap limit; omitted means diagnostics only",
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Read-only evaluation only; never initializes training"
    )
    parser.add_argument(
        "--managed-control-dir", type=Path, help="Internal binding created by trainctl wheelbipe init/start"
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Full learning state from a cleanly stopped managed attempt; requires --managed-control-dir",
    )

    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        profile = specification(args.training_profile, args.course_updates)
        power_options = {
            key: value
            for key, value in {
                "referee_w": args.wheel_referee_w,
                "boost_probability": args.wheel_boost_probability,
                "hard_ramp_fraction": args.wheel_hard_ramp,
            }.items()
            if value is not None
        }
        if power_options:
            if "wheel_power" not in profile:
                raise ValueError("Wheel power options require a profile with wheel_power")
            from wheelleg.sim.wheel_power import validate_power

            validate_power(profile["wheel_power"] | power_options)
            profile["wheel_power"].update(power_options)
        if args.iterations is None:
            args.iterations = 50 if args.mode == "benchmark" else profile["total_updates"]
        if profile.get("caps") is not None or "balls" in profile:
            raise ValueError("The rigid locomotion task requires native PPO and a ball-free scene")
        from wheelleg.curriculum.mixed import quota_counts

        quota_counts(args.num_envs, profile)
        args.physics_hz = physics_frequency(profile, args.physics_hz)
        control_defaults = profile.get("control", {})
        if (
            args.mode == "train"
            and args.course_updates is not None
            and args.iterations != args.course_updates
        ):
            raise ValueError("--iterations must match the explicit --course-updates budget")
        args.leg_kp = control_defaults.get("leg_kp_nm_per_rad", 160.0) if args.leg_kp is None else args.leg_kp
        args.leg_kd = control_defaults.get("leg_kd_nm_s_per_rad", 2.5) if args.leg_kd is None else args.leg_kd
        if args.leg_target_projection_penalty is None:
            args.leg_target_projection_penalty = profile.get("leg_target_projection_penalty", 1.0)
        if args.leg_target_overtravel_rad is not None:
            args.leg_target_overtravel_rad = target_overtravel_rad(args.leg_target_overtravel_rad)
        gap_limit = constraint_limit_m(args.max_constraint_gap_mm)
        args.leg_armature = leg_armature_kg_m2(args.leg_armature)
        if "real2sim" in profile:
            from wheelleg.sim.real2sim import COUPLED_SCHEMAS
            from wheelleg.sim.real2sim import load as load_real2sim

            contract = load_real2sim(profile["real2sim"])
            if (
                contract.get("schema") in COUPLED_SCHEMAS
                and "nominal_kg_m2" in contract.get("leg_armature", {})
                and args.leg_armature != DEFAULT_LEG_ARMATURE_KG_M2
            ):
                raise ValueError(
                    "Per-axis leg armature is pinned by the coupled real2sim contract; omit --leg-armature"
                )
        args.leg_target_projection_penalty = projection_penalty(args.leg_target_projection_penalty)
        args.leg_kp, args.leg_kd = resolve_leg_pd_gains(args.leg_kp, args.leg_kd)
        solver = solver_settings(
            profile,
            solver_type=args.solver_type,
            position_iterations=args.solver_position_iterations,
            velocity_iterations=args.solver_velocity_iterations,
        )
        args.solver_type = solver["type"]
        args.solver_position_iterations = solver["position_iterations"]
        args.solver_velocity_iterations = solver["velocity_iterations"]
    except ValueError as error:
        parser.error(str(error))
    if (
        args.num_envs < 1
        or args.iterations < 1
        or args.steps < 1
        or not 0.0 <= args.randomization_strength <= 1.0
    ):
        parser.error("Invalid positive budget or randomization strength")
    if args.mode == "train" and args.iterations != profile["total_updates"]:
        parser.error(
            f"{args.training_profile} requires its configured {profile['total_updates']}-update budget"
        )
    if args.task != "flat" and "motion" in profile:
        parser.error("The flat motion and jump courses require --task flat")
    if (args.mode == "evaluate") != (args.checkpoint is not None):
        parser.error("--checkpoint is required only for read-only evaluate mode")
    if args.resume is not None and args.managed_control_dir is None:
        parser.error(
            "--resume requires a pinned managed session; legacy model-only checkpoints cannot cold-resume"
        )
    if args.managed_control_dir is not None and args.mode != "train":
        parser.error("Only PPO training can use a managed control binding")
    if args.wheel_power_stress and (args.mode != "preflight" or "wheel_power" not in profile):
        parser.error("--wheel-power-stress requires a wheel power preflight")
    if args.profile_sampling and (args.mode != "preflight" or args.steps < 8):
        parser.error("--profile-sampling requires a preflight with at least eight steps")
    if args.preflight_course_update is not None and (
        args.mode != "preflight" or not 0 <= args.preflight_course_update <= profile.get("total_updates", -1)
    ):
        parser.error("--preflight-course-update requires a mixed preflight and valid completed-update count")
    if args.iteration_time_limit_s is not None and (
        args.managed_control_dir is None
        or not math.isfinite(args.iteration_time_limit_s)
        or args.iteration_time_limit_s <= 0.0
    ):
        parser.error("--iteration-time-limit-s requires a finite positive limit and managed training")
    if args.save_interval < 1:
        parser.error("--save-interval must be positive")
    if args.mode == "benchmark" and args.iterations > 50:
        parser.error("Diagnostic benchmarks support at most 50 fresh updates")
    args.sampling_backend = args.sampling_backend or (
        "gpu-compiled" if (args.device.startswith("cuda") and args.mode != "evaluate") else "eager"
    )
    args.output = args.output.resolve()
    return args, profile, solver, gap_limit
