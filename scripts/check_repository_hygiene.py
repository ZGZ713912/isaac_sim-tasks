#!/usr/bin/env python3
"""Reject local AI output in the Git index, including files added with -f."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path, PurePosixPath


LOCAL_ROOTS = {".codex", ".opencode", ".gemini", ".tools", "report", "reports", "results", "models", "runs", "logs"}
MARKDOWN_SUFFIXES = {".md", ".mdx", ".markdown"}
NOTICES = {"LICENSE.md", "NOTICE.md", "THIRD_PARTY_NOTICES.md"}
RUN_DOCUMENT = re.compile(
    r"(?:^|_)(?:REPORT|REVIEW|AUDIT|STATUS|RECEIPT|RESULT|DRAFT|CANDIDATE|PILOT|LAUNCH|RUNNING)(?:_|$)",
    re.IGNORECASE,
)
GENERATED_SUFFIXES = {".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".log", ".bundle", ".patch", ".zip", ".tar", ".tgz"}
CONVENTION_FILES = ("AGENTS.md", "CLAUDE.md")


def violation(filename: str) -> str | None:
    path = PurePosixPath(filename)
    if path.parts[0] in LOCAL_ROOTS or path.parts[0].startswith("_cleanup_"):
        return "local output belongs in .codex/, .opencode/ or .gemini/"
    if path.parts[0] == "model" and len(path.parts) > 1 and re.search(r"_u\d", path.parts[1]):
        return "exported policy packages belong in the local artifacts/ directory"
    if path.suffix.lower() in GENERATED_SUFFIXES or filename.endswith(".tar.gz"):
        return "generated checkpoints, logs and archives must stay local"
    if path.suffix.lower() in MARKDOWN_SUFFIXES:
        if filename in {"AGENTS.md", "CLAUDE.md", "README.md"} or path.name in NOTICES:
            return None
        if path.name == "README.md" and path.parts[0] in {"assets", "model", "tools"}:
            return None
        if filename == "assets/urdf_v40/evidence/V40_TRAINING_DESIGN.md":
            return None
        if path.parts[0] != "docs":
            return "maintained documentation belongs in docs/; working notes stay local"
        if RUN_DOCUMENT.search(path.stem):
            return "run reports, reviews and working drafts belong in a local report/ directory"
    if path.parts[0] == "docs" and (
        any(part in {"evidence", "report", "reports"} for part in path.parts[1:-1])
        or path.name in {"runC_curves.png", "training_curves.png"}
    ):
        return "generated evidence does not belong in docs/"
    return None


def convention_mirror_violation(root: Path) -> str | None:
    """AGENTS.md and CLAUDE.md must be byte-identical and both tracked."""
    contents = {}
    for name in CONVENTION_FILES:
        path = root / name
        if not path.is_file():
            return f"{name} is missing; AGENTS.md and CLAUDE.md must both exist"
        contents[name] = path.read_bytes()
    if not contents["AGENTS.md"].strip():
        return "AGENTS.md is empty"
    if contents["AGENTS.md"] != contents["CLAUDE.md"]:
        return "CLAUDE.md is not byte-identical to AGENTS.md; copy AGENTS.md to CLAUDE.md"
    staged = {}
    for name in CONVENTION_FILES:
        result = subprocess.run(["git", "cat-file", "blob", f":{name}"], cwd=root, capture_output=True)
        if result.returncode != 0:
            return f"{name} is not tracked; stage it with git add {name}"
        staged[name] = result.stdout
    if staged["AGENTS.md"] != staged["CLAUDE.md"]:
        return "staged AGENTS.md and CLAUDE.md differ; stage both after syncing"
    return None


def main() -> int:
    if len(sys.argv) != 1:
        print("usage: python scripts/check_repository_hygiene.py", file=sys.stderr)
        return 2
    root = Path(__file__).resolve().parents[1]
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    failures = [(name, violation(name)) for name in names if name]
    failures = [(name, reason) for name, reason in failures if reason]
    mirror = convention_mirror_violation(root)
    for name, reason in failures:
        print(f"{name}: {reason}", file=sys.stderr)
    if mirror:
        print(f"conventions: {mirror}", file=sys.stderr)
    if failures or mirror:
        print("Keep AI reports in .codex/report/, .opencode/report/ or .gemini/report/ and unstage them.", file=sys.stderr)
        return 1
    print("Repository hygiene: no local AI output is tracked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
