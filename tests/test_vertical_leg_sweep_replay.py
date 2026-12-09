"""CPU checks for the v2.0.2 suspended vertical leg sweep replay."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

SPEC = importlib.util.spec_from_file_location(
    "vertical_leg_sweep_isaac", SCRIPTS / "replay_wheel_leg_sweep_isaac.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

from wheel_leg_sweep_capture import JOINTS, limited_command, sweep_feedforward


def test_baseline_and_profile_loader_supports_spring_damping_and_offset(tmp_path):
    base = MODULE.baseline_profile()
    assert base["spring_slider_damping_n_s_per_m"] == [0.0, 0.0]
    assert base["spring_force_offset_n"] == [0.0, 0.0]

    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "schema": MODULE.PROFILE_SCHEMA,
                "joint_names": list(JOINTS),
                "variants": {
                    "coupled_damped": {
                        "static_friction_nm": [2.4, 2.1, 2.3, 1.9],
                        "dynamic_friction_nm": [2.2, 1.9, 2.1, 1.7],
                        "spring_force_offset_n": [-5.0, 4.5],
                        "spring_slider_damping_n_s_per_m": [250.0, 220.0],
                    }
                },
            }
        )
    )
    loaded = MODULE.load_profiles([profile_path])
    assert set(loaded) == {"baseline", "coupled_damped"}
    assert loaded["coupled_damped"]["spring_slider_damping_n_s_per_m"] == [250.0, 220.0]
    assert loaded["coupled_damped"]["spring_force_offset_n"] == [-5.0, 4.5]


@pytest.mark.parametrize(
    "bad_override",
    [
        {"spring_slider_damping_n_s_per_m": [-1.0, 0.0]},
        {"spring_force_offset_n": [250.0, 0.0]},
        {"static_friction_nm": [1.0, 2.0, 2.0, 2.0], "dynamic_friction_nm": [1.5, 2.0, 2.0, 2.0]},
        {"unknown_field": [0.0, 0.0]},
    ],
)
def test_profile_loader_rejects_invalid_overrides(tmp_path, bad_override):
    profile_path = tmp_path / "bad.json"
    profile_path.write_text(
        json.dumps(
            {
                "schema": MODULE.PROFILE_SCHEMA,
                "joint_names": list(JOINTS),
                "variants": {"bad": bad_override},
            }
        )
    )
    with pytest.raises(ValueError):
        MODULE.load_profiles([profile_path])


def test_repo_vertical_profile_is_valid():
    repo_profile = ROOT / "model/wheel_leg_v2.0.2/vertical_leg_sweep_profile.json"
    loaded = MODULE.load_profiles([repo_profile])
    assert "baseline" in loaded
    assert "prior_calibrated" in loaded
    assert "calibrated" in loaded
    assert all(val > 0.0 for val in loaded["calibrated"]["spring_slider_damping_n_s_per_m"])


def test_limited_command_applies_slew_cap_and_outward_projection():
    request = np.array([[30.0, -30.0]])
    previous = np.array([[0.0, 0.0]])
    q = np.array([[0.0, 1.41]])  # near left upper delta bound 1.428
    bounds = np.array([[-0.140893, 1.428276]])
    cmd = limited_command(request, previous, q, np.array([1]), bounds)
    # First slewed by 0.18 -> [0.18, -0.18], outward = -0.36 < 0 -> not blocked!
    np.testing.assert_allclose(cmd, [[0.18, -0.18]])

    # Outward direction at upper bound: delta = q[1] - q[0] >= 1.428 - 0.03 and command[1] - command[0] > 0
    request_out = np.array([[-10.0, 10.0]])
    cmd_out = limited_command(request_out, previous, q, np.array([1]), bounds)
    np.testing.assert_allclose(cmd_out, [[0.0, 0.0]])


def test_sweep_feedforward_distinguishes_small_and_large_profiles():
    q = np.array([[0.0, 0.713375]])
    np.testing.assert_allclose(sweep_feedforward(q, 0, False), [[19.0819, -18.3120]])
    np.testing.assert_allclose(sweep_feedforward(q, 1, True), [-19.0823, 18.3122])
