"""Tests for full-vehicle USD->MJCF conversion, closed-chain parity, and V25 ONNX MuJoCo sim2sim."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wheeled_sim2sim.runner import DEFAULT_ONNX, DEFAULT_USD, MuJoCoV25Env, SimConfig, run_episode
from wheeled_sim2sim.usd_to_mjcf import convert_usd_to_mjcf


@pytest.mark.parametrize("formulation", ["connect6", "tendon4"])
def test_usd_to_mjcf_closure_and_mass(formulation: str):
    usd = ROOT / "model/wheel_leg_v2.0.2/friction_v1/training/robot.usda"
    res = convert_usd_to_mjcf(usd, formulation=formulation)
    m = mujoco.MjModel.from_xml_path(str(res.xml_path))
    d = mujoco.MjData(m)
    manifest = json.loads((usd.parent / "manifest.json").read_text())
    mujoco.mj_resetData(m, d)
    d.qpos[2] = manifest["nominal_base_height_m"]
    d.qpos[3:7] = (1, 0, 0, 0)
    for j in range(m.njnt):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        if n in manifest["nominal_joint_pos"]:
            d.qpos[m.jnt_qposadr[j]] = manifest["nominal_joint_pos"][n]
    mujoco.mj_forward(m, d)
    eq_err = float(np.max(np.abs(d.efc_pos[: m.neq * 3])))
    assert eq_err < 2e-5
    assert res.gimbal_joints == ("M_joint1", "M_joint2")
    if formulation == "connect6":
        assert m.neq == 6
        assert abs(float(m.body_mass.sum()) - 21.44174) < 1e-4
    else:
        assert m.neq == 4
        assert m.ntendon == 2


@pytest.mark.parametrize("formulation", ["connect6", "tendon4"])
def test_v25_onnx_standing_and_forward_smoke(formulation: str):
    if not DEFAULT_ONNX.is_file():
        pytest.skip("V25 ONNX not found")
    summary = run_episode(
        SimConfig(usd_path=DEFAULT_USD, formulation=formulation),
        seconds=3.0,
        command_fn=lambda t: (0.8 if t > 1.0 else 0.0, 0.0, 0.305),
    )
    assert summary.survived
    assert summary.max_tilt_deg < 20.0
    assert summary.max_eq_viol_m < 0.002


def test_v25_fallen_recovery_handoff():
    if not DEFAULT_ONNX.is_file():
        pytest.skip("V25 ONNX not found")
    summary = run_episode(
        SimConfig(
            usd_path=DEFAULT_USD,
            formulation="connect6",
            spawn="belly_down",
            ground_friction="0.5 0.005 0.0001",
        ),
        seconds=7.0,
    )
    assert summary.recovered_at_s is not None
    assert summary.survived
