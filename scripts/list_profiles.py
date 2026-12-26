#!/usr/bin/env python3
"""Inspect resolved courses, including task counts and actuator models, without starting Isaac Sim."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=4096)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from wheelleg.config import DEFAULT_PROFILE, PROFILE_DIR, physics_frequency, specification
    from wheelleg.curriculum.mixed import quota_counts
    from wheelleg.hardware.model import authenticate_source
    from wheelleg.rewards.motion import observation_contract
    from wheelleg.sim.real2sim import load

    authenticate_source()
    for path in sorted(PROFILE_DIR.glob("*.json")):
        spec = specification(path)
        load(spec["real2sim"])
        counts = quota_counts(args.num_envs, spec)
        obs = observation_contract(spec)
        marker = " (default)" if path.stem == DEFAULT_PROFILE else ""
        print(
            f"{path.stem}{marker}  {spec['total_updates']} updates  {physics_frequency(spec)} Hz  "
            f"actor {obs['actor_dim']} → {obs['action_dim']}  {spec['real2sim']}"
        )
        print("  " + "  ".join(f"{key}={count}" for key, count in counts.items()))


if __name__ == "__main__":
    main()
