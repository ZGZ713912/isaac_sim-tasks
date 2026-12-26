"""Golden parity and declarative inheritance tests for the V37 baseline config system."""
from __future__ import annotations

import json
import pytest

from wheelleg.config import (
    DEFAULT_PROFILE,
    REAL2SIM_V37_PROFILE,
    available_profiles,
    deep_merge,
    physics_frequency,
    profile_sha256,
    solver_settings,
    specification,
)
from wheelleg.curriculum import mixed as mixed_curriculum
from wheelleg.sim import real2sim
from wheelleg.sim import wheel_power
from wheelleg.paths import ROOT


def test_v37_baseline_and_alias_resolve_identically():
    assert DEFAULT_PROFILE in available_profiles()
    assert REAL2SIM_V37_PROFILE in available_profiles()
    canonical = specification(DEFAULT_PROFILE)
    aliased = specification(REAL2SIM_V37_PROFILE)
    assert canonical == aliased
    assert profile_sha256(DEFAULT_PROFILE) == profile_sha256(REAL2SIM_V37_PROFILE)
    assert canonical["schema"] == "wheelbipe-coupled-real2sim-v37"
    assert canonical["real2sim"] == "configs/real2sim/v37_plant.json"
    assert physics_frequency(canonical) == 200
    assert solver_settings(canonical)["type"] == "tgs"
    mixed_curriculum.validate(canonical)
    wheel_power.validate_power(canonical["wheel_power"])


def test_v37_plant_contract_loads_with_authenticated_models():
    spec = specification(DEFAULT_PROFILE)
    loaded = real2sim.load(spec["real2sim"], root=ROOT)
    assert loaded["schema"] == real2sim.V29_COUPLED_SCHEMA
    assert loaded["physics_dt_s"] == pytest.approx(0.005)
    assert loaded["coupled_leg_plant"]["model_path"] == "model/leg_joint_20261214/model.json"
    assert loaded["gas_spring_plant"]["model_path"] == "model/gas_spring_20261112/gas_spring_model.json"
    assert loaded["wheel_response"]["model_path"] == "model/wheelbipe_port_v202/wheel_response_v30.json"


def test_declarative_delta_profile_deep_merge_without_python_code(tmp_path):
    delta = {
        "base_profile": DEFAULT_PROFILE,
        "schema": "wheelbipe-v38-demo-delta",
        "wheel_power": {"penalty_weight": -0.75},
        "bump": {"mastery": {"pass_fraction": 0.80}},
        "phase_height_range_overrides": {"low_speed_balance": [0.24, 0.40]},
    }
    delta_path = tmp_path / "v38_demo.json"
    delta_path.write_text(json.dumps(delta, indent=2))
    base = specification(DEFAULT_PROFILE)
    derived = specification(delta_path)
    assert derived["phases"][0]["height_range_m"] == [0.24, 0.40]
    assert derived["schema"] == "wheelbipe-v38-demo-delta"
    assert derived["wheel_power"]["penalty_weight"] == -0.75
    # Sibling keys inside nested dicts are preserved
    assert derived["wheel_power"]["referee_w"] == base["wheel_power"]["referee_w"]
    assert derived["bump"]["mastery"]["pass_fraction"] == 0.80
    assert derived["bump"]["mastery"]["dual_width_m"] == base["bump"]["mastery"]["dual_width_m"]
    mixed_curriculum.validate(derived)


def test_cyclic_base_profile_inheritance_rejected(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"base_profile": "b"}))
    (tmp_path / "b.json").write_text(json.dumps({"base_profile": "a"}))
    with pytest.raises(ValueError, match="Cyclic base_profile"):
        specification("a", profile_dir=tmp_path)


def test_course_scaling_preserves_structure_and_scales_milestones():
    base = specification(DEFAULT_PROFILE)
    scaled = specification(DEFAULT_PROFILE, course_updates=10000)
    assert scaled["total_updates"] == 10000
    assert scaled["course_scaling"]["source_total_updates"] == base["total_updates"]
    assert scaled["jump"]["difficulty_full_update"] == round(
        base["jump"]["difficulty_full_update"] * 10000 / base["total_updates"]
    )
    mixed_curriculum.validate(scaled)
    assert deep_merge({"a": {"x": 1, "y": 2}}, {"a": {"y": 3}}) == {"a": {"x": 1, "y": 3}}
