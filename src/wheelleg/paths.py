"""Shared locations in a checkout or a frozen training source tree."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROFILE_DIR = ROOT / "configs/profiles"
BUNDLE = ROOT / "model/wheel_leg_v2.0.2/friction_v1/isaac"
VENDOR = ROOT / "third_party/wheelbipe"
