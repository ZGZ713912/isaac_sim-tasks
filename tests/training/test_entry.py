"""CPU checks for launch behavior, frozen profiles and snapshot routing."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers import fake_cfg
from wheelleg.config import configure_profile, profile_sha256, specification
from wheelleg.config.loader import spec_sha256
from wheelleg.paths import ROOT
from wheelleg.trainctl import main as trainctl
from wheelleg.trainctl.managed_training import WheelbipeSession
from wheelleg.training.arguments import parse_args


# Effective JSON from the three branch heads, after removing base_profile
# and relocating the plant path references. Inputs and revisions are in docs/architecture.md.
@pytest.mark.parametrize(
    ("version", "expected"),
    [
        (35, "51e64e49a07327c6105e0b5ad549e4d78be00cb09646ca05837a1ceda9160306"),
        (36, "fb10fd24902077f934cb2d62d96f6c8c8b857d480cf74b515612968463633433"),
        (37, "203e13e470a8f42dc4cbbaf02ab9c9e8a1cc707acc20c11eda62b4e81720a6b0"),
    ],
)
def test_release_profiles(version, expected, tmp_path):
    name = f"v{version}"
    assert profile_sha256(name) == profile_sha256(f"{name}_baseline") == expected
    args, profile, solver, _ = parse_args(
        [
            "--training-profile",
            f"foundation-jump-{name}",
            "--num-envs",
            "64",
            "--output",
            str(tmp_path / "run"),
        ]
    )
    cfg = fake_cfg()
    configure_profile(cfg, name, resolved=profile)
    assert cfg.port_profile_sha256 == expected
    assert cfg.observation_space == 175
    assert args.iterations == 25000 and args.physics_hz == 200 and solver["type"] == "tgs"
    assert ("wheel_power" in profile) == (version == 37)
    assert ("amplitude_rad" in profile["gimbal_scan"]) == (version < 37)
    assert not args.output.exists()


def test_cli_uses_resolved_course_for_overrides():
    args, course, _, _ = parse_args(
        ["--output", "unused", "--course-updates", "10000", "--wheel-referee-w", "55", "60"]
    )
    assert args.iterations == course["total_updates"] == 10000
    cfg = fake_cfg()
    configure_profile(cfg, args.training_profile, course_updates=args.course_updates, resolved=course)
    assert cfg.port_mixed_spec["wheel_power"]["referee_w"] == [55, 60]
    assert cfg.port_profile_sha256 == spec_sha256(course)
    assert cfg.port_profile_sha256 != profile_sha256("v37", 10000)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--iterations", "20000"],
        ["--mode", "benchmark", "--iterations", "51"],
        ["--resume", "other.pt"],
        ["--mode", "evaluate"],
        ["--num-envs", "2"],
        ["--training-profile", "v35", "--wheel-referee-w", "45", "90"],
        ["--save-interval", "0"],
        ["--init-actor-from", "other.pt"],
        ["--benchmark-without-balls"],
    ],
)
def test_bad_launch_fails_before_simulation(arguments, tmp_path):
    out = tmp_path / "run"
    with pytest.raises(SystemExit) as err:
        parse_args(["--output", str(out), *arguments])
    assert err.value.code == 2 and not out.exists()


def test_unknown_inheritance_targets_are_not_ignored(tmp_path):
    path = tmp_path / "experiment.json"
    for key, value in [
        ("replace_sections", ["wrong_name"]),
        ("phase_height_range_overrides", {"typo": [0, 1]}),
    ]:
        path.write_text(json.dumps({"base_profile": "v37", key: value}))
        with pytest.raises(ValueError):
            specification(path)


def test_new_and_compatibility_scripts_have_same_options(tmp_path):
    for name in ("train.py", "train_wheelbipe_port.py"):
        out = subprocess.check_output(
            [sys.executable, ROOT / "scripts" / name, "--help"], cwd=tmp_path, text=True
        )
        assert "--training-profile" in out
        assert "--init-actor-from" not in out
        assert "--benchmark-without-balls" not in out


def test_launch_sets_eula_default_before_parsing(monkeypatch):
    import os
    from wheelleg.training import launch

    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    with pytest.raises(SystemExit) as err:
        launch.main(["--output", "unused", "--save-interval", "0"])
    assert err.value.code == 2
    assert os.environ["OMNI_KIT_ACCEPT_EULA"] == "YES"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"


def test_trainctl_freezes_calibration_and_picks_new_entry(tmp_path, capsys):
    source = tmp_path / "source"
    for rel in (
        "scripts/train.py",
        "scripts/train_wheelbipe_port.py",
        "model/leg_joint/model.json",
        "configs/profiles/test.json",
        "src/package.egg-info/PKG-INFO",
    ):
        path = source / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    root = tmp_path / "session"
    assert (
        trainctl(
            [
                "wheelbipe",
                "init",
                str(root),
                "--source",
                str(source),
                "--python",
                sys.executable,
                "--",
                "--iterations",
                "25000",
                "--seed",
                "107",
                "--num-envs",
                "64",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["phase"] == "ready"
    session = WheelbipeSession(root)
    assert Path(session.spec["script"]) == source / "scripts/train.py"
    (source / "src/package.egg-info/PKG-INFO").unlink()
    session.verify_sources()
    (source / "model/leg_joint/model.json").write_text("changed")
    with pytest.raises(ValueError):
        session.verify_sources()
