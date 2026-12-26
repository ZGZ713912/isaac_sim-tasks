"""Write atomic run receipts and pin the runtime dependencies."""

import hashlib
import importlib.metadata
import json
from pathlib import Path

from wheelleg.paths import BUNDLE, ROOT


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record_runtime(args, receipt):
    from wheelleg.hardware.model import TABLE, expose_source

    expose_source()
    versions = {n: importlib.metadata.version(n) for n in ("isaacsim", "isaaclab", "torch", "rsl-rl-lib")}
    rsl_version = "2.3.3"
    if versions["rsl-rl-lib"] != rsl_version or not versions["isaacsim"].startswith("5.1."):
        raise ValueError(f"This experiment requires Isaac Sim 5.1 and RSL-RL {rsl_version}: {versions}")
    if versions["torch"] != "2.7.0+cu128":
        raise ValueError(f"{args.training_profile} requires Torch 2.7.0+cu128: {versions}")
    receipt.update(
        versions=versions,
        source_snapshot_sha256=sha(ROOT / "third_party/wheelbipe/provenance.json"),
        asset_manifest_sha256=sha(BUNDLE / "manifest.json"),
        reset_lookup_sha256=sha(TABLE),
        collision_support_sha256=sha(TABLE.parent / "collision_support.json"),
    )
    receipt["ground_plane_sha256"] = sha(TABLE.parent / "ground_plane.usda")
    implementation = [
        *sorted((ROOT / "src/wheelleg").rglob("*.py")),
        ROOT / "scripts/train.py",
        ROOT / "scripts/train_wheelbipe_port.py",
        ROOT / "scripts/export_wheelbipe_port_onnx.py",
    ]
    receipt["implementation_files_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in implementation}
    deployment = ROOT / "deployment.json"
    if deployment.is_file():
        receipt["deployment"] = json.loads(deployment.read_text())
