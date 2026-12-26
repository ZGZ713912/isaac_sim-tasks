#!/usr/bin/env python3
"""Catch accidentally tracked run output, including files added with git add -f."""

from pathlib import Path, PurePosixPath
import subprocess
import sys

LOCAL_DIRS = {
    ".codex",
    ".opencode",
    ".gemini",
    ".tools",
    ".venv",
    "__pycache__",
    "runs",
    "logs",
    "reports",
    "report",
    "results",
    "models",
    "artifacts",
    "outputs",
}
GENERATED = (
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".safetensors",
    ".log",
    ".zip",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".bundle",
    ".patch",
    ".pyc",
)


def is_output(name: str) -> bool:
    path = PurePosixPath(name)
    return (
        bool(LOCAL_DIRS.intersection(path.parts[:-1]))
        or path.parts[0] in LOCAL_DIRS
        or path.name.lower().endswith(GENERATED)
        or path.name.startswith("events.out.tfevents.")
    )


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    outputs = [path for path in files if path and is_output(path)]
    for path in outputs:
        print(f"Generated file in Git index: {path}", file=sys.stderr)
    return int(bool(outputs))


if __name__ == "__main__":
    raise SystemExit(main())
