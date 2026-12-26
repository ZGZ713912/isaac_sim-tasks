#!/usr/bin/env python3
"""Read-only fixed scenarios for a Wheelbipe actor.

Each scenario runs scripts/validate_wheelbipe_mixed.py in its own process with a
course override for the requested task and conditions. The arc suite measures turn entry, sustained tracking and exit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.path.insert(0, str(ROOT / "src"))
    from wheelleg.config import DEFAULT_PROFILE, specification

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite",
        choices=(
            "step_up",
            "slope_spin",
            "slope_still",
            "step_down",
            "bump",
            "slope_jump",
            "balls",
            "motion",
            "arc",
            "flat_jump",
            "regression",
            "retention",
            "jump_retention",
            "fast_jump",
            "height_jump",
            "low_standup",
        ),
        default="motion",
    )
    p.add_argument("--course-update", type=int, help="Completed updates, defaulting to the resolved budget")
    p.add_argument(
        "--course-updates", type=int, default=None, help="Match an explicitly scaled training course"
    )
    p.add_argument("--episodes", type=int, default=64)
    p.add_argument("--seeds", type=int, nargs="+", default=[173, 293])
    p.add_argument(
        "--max-cells", type=int, default=None, help="Smoke check only; partial grids cannot qualify"
    )
    p.add_argument("--retention-csv", type=Path, default=None)
    p.add_argument(
        "--reference-summary", type=Path, default=None, help="Matched baseline summary for jump_retention"
    )
    p.add_argument("--randomization-profile", choices=("both", "nominal", "requested"), default="both")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--steps", type=int, default=350)
    p.add_argument("--training-profile", default=DEFAULT_PROFILE)
    p.add_argument("--python", default=sys.executable)
    a = p.parse_args()
    spec = specification(a.training_profile, a.course_updates)
    if a.course_update is None:
        a.course_update = spec["total_updates"]
    if not 0 <= a.course_update <= spec["total_updates"]:
        p.error("--course-update must be within the resolved training budget")
    if a.suite == "step_up" and "platform" not in spec:
        p.error(f"{a.training_profile} does not define a platform/step_up task")
    if a.suite == "balls" and "balls" not in spec:
        p.error(f"{a.training_profile} does not define a ball-field task")
    return evaluate_suite(a, spec)


def evaluate_suite(a, spec):
    from wheelleg.eval.scenarios import scenario_grid, scenario_override, retention_warnings
    from torch.utils.tensorboard import SummaryWriter

    if a.episodes < 1 or a.num_envs < 1:
        raise ValueError("Positive episode and target-lane counts are required")
    tasks = spec["tasks"]
    if "step_up" in spec.get("platform", {}) and a.suite != "step_up":
        tasks = [task for task in tasks if task != "platform"]
    grid = scenario_grid(
        a.suite,
        update=a.course_update,
        tasks=tasks,
        bump_mastery="mastery" in spec.get("bump", {}),
        high_apex=spec["high_jump"]["apex_m"][1] if "high_jump" in spec and not a.reference_summary else None,
        step_down_cfg=spec.get("step_down"),
    )
    if not grid:
        raise ValueError(f"{a.training_profile} has no tasks in the {a.suite} scenario suite")
    if a.max_cells is not None and a.max_cells < 1:
        raise ValueError("--max-cells must be positive")
    a.output.mkdir(parents=True, exist_ok=False)
    expected_cells = len(grid)
    if a.max_cells is not None:
        grid = grid[: a.max_cells]
    domains = ["nominal", "requested"] if a.randomization_profile == "both" else [a.randomization_profile]
    writer = SummaryWriter(str(a.output / "events"))
    rows = []
    reference = json.loads(a.reference_summary.read_text())["scenarios"] if a.reference_summary else []
    try:
        for index, cell in enumerate(grid):
            for domain in domains:
                for seed in a.seeds:
                    target = 16 if cell["task"] == "balls" or a.suite == "retention" else a.num_envs
                    patch, count = scenario_override(spec, cell, target)
                    # Include enough full windows for the requested sample count.
                    episodes = 16 if a.suite == "retention" else a.episodes
                    duration = patch["evaluation"]["duration_s"]
                    steps = max(a.steps, round((duration + 0.04) / 0.02) * math.ceil(episodes / target))
                    name = f"{index:03d}_{cell['kind']}_{domain}_seed{seed}"
                    out = a.output / name
                    cmd = [
                        a.python,
                        "-u",
                        str(ROOT / "scripts/validate_wheelbipe_mixed.py"),
                        "--checkpoint",
                        str(a.checkpoint),
                        "--output",
                        str(out),
                        "--num-envs",
                        str(count),
                        "--steps",
                        str(steps),
                        "--seed",
                        str(seed),
                        "--course-update",
                        str(a.course_update),
                        "--training-profile",
                        a.training_profile,
                        "--randomization-profile",
                        domain,
                        "--randomization-strength",
                        "1" if domain == "requested" else "0",
                        "--spec-override",
                        json.dumps(patch),
                    ]
                    if a.course_updates is not None:
                        cmd.extend(("--course-updates", str(a.course_updates)))
                    with (a.output / (name + ".log")).open("w") as log:
                        code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
                    receipt = (
                        json.loads((out / "receipt.json").read_text())
                        if (out / "receipt.json").exists()
                        else {}
                    )
                    row = receipt.get(
                        "scenario",
                        dict(
                            cell=cell,
                            episodes=0,
                            successes=0,
                            metrics={},
                            passed=False,
                            missing=["native scenario receipt"],
                        ),
                    )
                    row.update(
                        domain=domain,
                        seed=seed,
                        exit_code=code,
                        native_status=receipt.get("status"),
                        output=str(out),
                        course_update=a.course_update,
                    )
                    if code or receipt.get("status") != "complete":
                        row["missing"].append("completed native evaluation")
                        row["passed"] = False
                    if row["episodes"] < episodes:
                        row["missing"].append("requested completed episode population")
                        row["passed"] = False
                    if a.suite == "jump_retention":
                        from wheelleg.eval.scenarios import check_motion_retention

                        row.update(
                            target_lanes=target,
                            steps=steps,
                            course_updates=a.course_updates,
                            training_profile=a.training_profile,
                        )
                        if a.reference_summary:
                            check_motion_retention(row, reference)
                    rows.append(row)
                    for key, value in row["metrics"].items():
                        if isinstance(value, (int, float)) and math.isfinite(value):
                            writer.add_scalar(
                                "Retention/" + cell["name"] + "/" + domain + "/" + key, value, a.course_update
                            )
                    print(json.dumps(row, allow_nan=False), flush=True)
                    (a.output / "summary.json").write_text(
                        json.dumps(
                            dict(
                                suite=a.suite,
                                expected_cells=expected_cells,
                                sampled_cells=len(grid),
                                checkpoint=str(a.checkpoint),
                                checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                                course_update=a.course_update,
                                scenarios=rows,
                                behavior_qualified=False,
                            ),
                            indent=2,
                            allow_nan=False,
                        )
                        + "\n"
                    )
    finally:
        writer.flush()
        writer.close()
    if a.suite == "retention":
        csv_path = a.retention_csv or a.output.parent / "retention.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fresh = not csv_path.exists()
        with csv_path.open("a", newline="") as stream:
            fields = [
                "update",
                "cell",
                "domain",
                "seed",
                "episodes",
                "success_fraction",
                "radius_max_m",
                "speed_error_mean_m_s",
                "roll_max_deg",
                "pitch_max_deg",
                "receipt",
            ]
            writer_csv = csv.DictWriter(stream, fieldnames=fields)
            if fresh:
                writer_csv.writeheader()
            for row in rows:
                record = dict(
                    update=a.course_update,
                    cell=row["cell"]["name"],
                    domain=row["domain"],
                    seed=row["seed"],
                    episodes=row["episodes"],
                    receipt=row["output"],
                )
                record.update({key: row["metrics"].get(key) for key in fields if key in row["metrics"]})
                writer_csv.writerow(record)
        history = []
        for path in sorted(a.output.parent.glob("*/summary.json")):
            if path == a.output / "summary.json":
                continue
            old = json.loads(path.read_text())
            if old.get("suite") == "retention" and old.get("course_update", 0) < a.course_update:
                history.append(old["scenarios"])
        warnings = retention_warnings(history, rows)
        (a.output / "warnings.json").write_text(json.dumps(warnings, indent=2) + "\n")
        if warnings:
            print("RETENTION WARNING " + json.dumps(warnings), flush=True)


if __name__ == "__main__":
    main()
