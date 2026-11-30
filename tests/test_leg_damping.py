"""Synthetic protocol and model checks for the fixed-base damping pipeline."""
import csv
import hashlib
import itertools
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from wheeled_tasks.chassis.full_robot_v202 import FullRobotV202
from wheeled_tasks.wheelbipe_port.damping_fit import (
    TABLE, InverseDynamics, baseline_plant, design, gas_damping, identify, motor_loss,
    required_strokes, solve_stages, stage_response, static_force,
)
from wheeled_tasks.wheelbipe_port.damping_recording import SWEEP, Linkage, Recording, read_columns, sha256
from wheeled_tasks.wheelbipe_port.damping_replay import (
    Cascade, build_replay_config, coverage_gate, dynamic_scale, error_metric, score_stage,
)


@pytest.fixture(scope="module")
def asset():
    return FullRobotV202()


def write_recording(directory, *, validation=False, complete=True, sign=-1):
    directory.mkdir()
    config = {"side": "left", "joint_fixture": "horizontal", "joint_mode": 7,
              "model_sign": [-1.] * 4, "joint_damping_fixture_confirmed": True,
              "joint_damping_validation": validation, "joint_damping_max_speed_band": 1,
              "joint_damping_beta_deg": [48., 102.]}
    params = {"frequency_sweep": {"ros__parameters": config}}
    rig = {"split": "validation" if validation else "fit", "gravity_body_m_s2": [0., 0., 0.],
           "fixture_confirmed": True, "max_speed_band": 1}
    frozen = {"parameters": params, "source_sha256": {}, "built_library_sha256": None, "rig": rig}
    fingerprint = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
    contract = int(fingerprint[:15], 16)
    config["joint_contract_id"] = contract
    path = directory / "parameters.yaml"
    path.write_text(yaml.safe_dump(params))
    manifest = dict(schema="wheel_leg_collection_v1", project="damping", side="left", fixture="horizontal",
                    excitation_revision=10, raw_csv="raw.csv", parameters=path.name,
                    parameters_sha256=sha256(path), contract_id=contract, contract_sha256=fingerprint,
                    source_sha256={}, built_library_sha256=None, rig=rig)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    count = 1001
    n = np.arange(count, dtype=np.int64)
    clock = 2**55 + 3 + n * 1_000_000
    seconds = n * .001
    end = (n == count - 1) & complete
    cols = {SWEEP + key: np.broadcast_to(value, n.shape) for key, value in {
        "state": np.where(end, 4, 3), "mode": 7, "side": 0, "run_id": 1, "stage": 0,
        "waveform": 14, "reference_active": (~end).astype(int), "control_steady_ns": clock,
        "excitation_revision": 10, "validation": int(validation), "reference_sequence": n // 5,
        "contract_id": contract, "fixture": 0, "completed": end.astype(int), "speed_band": 1,
        "approach_direction": 1, "drives_ready": 1, "motion_guards_enabled": 1,
        "stage_elapsed_s": seconds, "stage_duration_s": 1., "left/beta_estimate": np.deg2rad(75.),
        "theta_reference": seconds * .25, "beta_reference": np.deg2rad(75.),
    }.items()}
    cols["/predefined/update_count"] = n
    for axis, joint in enumerate(("hip", "knee")):
        stem = f"left_{joint}_joint/"
        fresh_frame = n // 2
        position = -.25 * (.002 * fresh_frame) + axis * .71
        for name, value in {
            "model_angle": position, "model_sign": float(sign), "reference": position,
            "reference_velocity": -.25, "model_velocity": -.25, "probe_torque_model": 0.,
            "load_compensation_model": 0., "saturated": 0, "diagnostic_flags": 0, "velocity_target_limited": 0,
        }.items():
            cols[SWEEP + stem + name] = np.broadcast_to(value, n.shape)
        for name, value in {
            "feedback_sequence": fresh_frame + 1, "feedback_steady_ns": clock[0] + fresh_frame * 2_000_000 - 500_000,
            "tx_sequence": fresh_frame + 1, "tx_kind": np.where(n % 2 == 0, 1, 0),
            "tx_queued_steady_ns": clock[0] + fresh_frame * 2_000_000 + 300_000,
            "fault_code": 0, "status_code": 1, "tau_frame_api": 2. + axis, "torque": 1.,
            "temperature_rotor": 35., "max_torque": 40.,
        }.items():
            cols["/wheel_leg/" + stem + name] = np.broadcast_to(value, n.shape)
    with (directory / "raw.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(cols)
        writer.writerows(zip(*cols.values()))
    return directory


def test_recording_binds_contract_and_preserves_feedback_and_tx_clocks(tmp_path):
    directory = write_recording(tmp_path / "validation", validation=True)
    record = Recording(directory)
    assert record.split == "validation"
    assert record.identity["contract_id"] > 2**53
    assert record.t_fb[0][0] == pytest.approx(-.0005)
    assert record.t_tx[0][0] == pytest.approx(.0003)
    np.testing.assert_allclose(np.diff(record.t_fb[1]), .002)
    np.testing.assert_array_equal(record.fb_rows[0], np.arange(0, 1001, 2))
    np.testing.assert_allclose(record.encoded_effort([.015, .076]), [[-2., -3.], [-2., -3.]])
    stage, = record.stages()
    assert stage["variant"] == "middle"
    assert stage["issues"] == []
    with (directory / "parameters.yaml").open("a") as f:
        f.write("# edited after capture\n")
    with pytest.raises(ValueError, match="checksum"):
        Recording(directory)


def test_revision_ten_rejects_incomplete_runs_wrong_sign_and_bad_rows(tmp_path):
    with pytest.raises(ValueError, match="Incomplete revision 10"):
        Recording(write_recording(tmp_path / "unfinished", complete=False))
    with pytest.raises(ValueError, match="signs differ"):
        Recording(write_recording(tmp_path / "wrong-sign", sign=1))
    path = tmp_path / "short.csv"
    path.write_text("a,b\n36028797018963971,5\n6")
    with pytest.raises(ValueError, match="Incomplete CSV row"):
        read_columns(path, {"a": "i8", "b": "i8"})
    assert read_columns(path, {"a": "i8"}, legacy=True)["a"].tolist() == [36028797018963971]


def test_real2sim_static_force_and_cad_exact_forward_signs(asset):
    _, plant = baseline_plant(asset)
    s = np.linspace(.012, .075, 70)
    torch_force = plant.physical_force(torch.tensor(s, dtype=plant.compression.dtype)).numpy()
    np.testing.assert_allclose(static_force(plant, s), torch_force, atol=1e-4)
    table = json.loads(TABLE.read_text())
    for side in ("left", "right"):
        link = Linkage(asset, table, side)
        q = link.nominal[link.active]
        _, rate, jac = link.spring(q, np.array([2., 2.]))
        assert abs(rate) < 1.e-12
        assert np.sign(jac[1]) == link.sign
        dynamics = InverseDynamics(asset, link, (0., 0., 0.))
        ones = np.ones((2, 2))
        predicted = dynamics.effort_required(np.broadcast_to(q, (2, 2)), 0 * ones, np.eye(2))
        np.testing.assert_allclose(predicted, predicted.T, atol=1e-9)
        assert np.min(np.linalg.eigvalsh(predicted)) > 0
    v = np.array([-.2, 0., .2])
    np.testing.assert_allclose(gas_damping([20., 30.], [50., 100.], v), [-10., 0., 6.])
    assert np.all(gas_damping([20., 30.], [50., 100.], v) * v >= 0)
    assert np.all(motor_loss({"coulomb_nm": [2., 3.], "motor_viscous_nm_s_rad": [.5, 1.]},
                             np.array([-.3, .5])) * [-.3, .5] > 0)


@pytest.mark.parametrize("quadratic", [False, True])
def test_known_damping_is_recovered_and_common_only_data_are_rank_deficient(quadratic):
    rng = np.random.default_rng(108)
    expected = np.array([2.2, 2.9, .21, .63, .017, .014, 85., 165., 150., 450.])
    if not quadratic:
        expected[8:] = 0.
    rows = []
    for scale in (.25, 1.5, 4.5):
        dq = rng.uniform(-scale, scale, (200, 2))
        ddq = rng.uniform(-60., 60., dq.shape)
        jacobian = rng.uniform(.025, .043, len(dq))[:, None] * [-1., 1.]
        speed = -(dq * jacobian).sum(1)
        x = design(dq, ddq, speed, jacobian)
        rows.append({"matrix": x, "target": x @ expected})
    estimated, condition = solve_stages(rows, quadratic=quadratic)
    np.testing.assert_allclose(estimated, expected, atol=1e-7)
    assert condition < 30.
    x = design(dq, ddq, np.zeros_like(speed), jacobian)
    with pytest.raises(ValueError, match="Unexcited"):
        solve_stages([{"matrix": x, "target": x @ expected}])


def test_fit_rejects_holdout_and_keeps_missing_speed_bins_visible(tmp_path, asset):
    holdout = Recording(write_recording(tmp_path / "valid", validation=True))
    with pytest.raises(ValueError, match="Only separate horizontal fit"):
        identify(asset, [holdout])
    fit = Recording(write_recording(tmp_path / "fit"))
    config = fit.parameters["frequency_sweep"]["ros__parameters"]
    config["joint_damping_theta_speeds_rad_s"] = [.25, 1.5, 3.]
    result = identify(asset, [fit])
    assert result["runtime_admissible"] is False
    assert not result["sides"]
    assert result["audit"]["right"]["used_stages"] == 0
    assert (15, 3, -1, "fixed_hip") in result["audit"]["left"]["missing_cells"]


def test_high_band_checks_measured_rod_speed_and_coupled_direction(asset):
    link = Linkage(asset, json.loads(TABLE.read_text()), "left")
    lo, hi = link.delta_bounds
    beta = np.deg2rad([48., 102.])
    delta = np.interp(beta, link.spline(link.spline.x)[:, link.knee] + link.knee_zero, link.spline.x)
    config = {"joint_damping_beta_deg": [48., 102.], "joint_damping_beta_speeds_rad_s": [.4, 1.6, 4.5],
              "joint_damping_theta_speeds_rad_s": [.25, 1.5, 3.]}
    record = SimpleNamespace(legacy=False, side="left", parameters={"frequency_sweep": {"ros__parameters": config}})

    def motion(times):
        q = np.column_stack((np.zeros(len(times)), np.linspace(*delta, len(times))))
        dq = np.gradient(q, .002, axis=0)
        return q, dq, np.zeros_like(q)

    assert lo < delta[0] < delta[-1] < hi
    record.kinematics = motion
    stage = dict(start=0., end=.2, waveform=15, band=3, direction=1, variant="fixed_hip")
    assert stage_response(record, stage, link)["slider_speed_p95_m_s"] > .15
    with pytest.raises(ValueError, match="coupled direction"):
        stage_response(record, dict(stage, waveform=16, variant="same_sign"), link)
    with pytest.raises(ValueError, match="fell below the required band"):
        stage_response(record, dict(stage, end=1.), link)


def test_gate_rejects_missing_variants_and_no_averaging_over_failed_strokes():
    cases = [dict(fixture=f, side=s, waveform=w, band=b, direction=d, variant=v, passed=True)
             for f, s, (w, b, d, v) in itertools.product(
                 ("horizontal", "vertical"), ("right", "left"), sorted(required_strokes()))]
    assert len(cases) == 144 and coverage_gate(cases)["passed"]
    gate = coverage_gate([cases[1], *cases[1:]])
    assert not gate["passed"] and len(gate["missing_cells"]) == 1
    assert not coverage_gate([*cases, dict(cases[0], passed=False)])["passed"]


def test_score_uses_issued_clock_strict_cutoff_and_flags_phase_error():
    t = np.arange(0., .100, .001)
    f = t[::2]
    issue = np.r_[t[::2] + .0002, t[1::2] + .0007]
    issue.sort()
    tx = (issue[::2], issue[1::2])
    u = np.column_stack((2. + issue ** 2, 10. - issue ** 2))
    enc = np.column_stack((np.sin(550 * t), np.sin(300 * t)))
    record = SimpleNamespace(t_fb=(f, f), t_tx=tx, q_fb=(enc[::2, 0], enc[::2, 1]),
                             v_fb=(f, f), tau=(u[::2, 0], u[1::2, 1]))
    table = {"time_s": f, "beta_fk_rad": f, "compression_fk_m": f, "slider_speed_fk_m_s": f}
    trace = {**table, "fk_time_s": f, "time_s": t, "encoder_rad": enc,
             "encoder_speed_rad_s": np.column_stack((t, t)), "issued_time_s": issue,
             "issued_effort_nm": u}
    stage = {"start": 0., "end": .1}
    metrics = score_stage(record, stage, table, trace, closed_loop=True)
    assert all(v["passed"] for v in metrics.values())
    assert json.loads(json.dumps(metrics))["hip/encoded_command_nm"]["rmse"] == 0.
    assert not score_stage(record, stage, table, dict(trace, encoder_rad=np.roll(enc, 2, axis=0)),
                           closed_loop=True)["hip/angle_rad"]["passed"]
    assert not error_metric(np.zeros(100), np.full(100, .05), 1.)["passed"]
    assert dynamic_scale(np.full(100, 20.), "encoded_command_nm") == 1.


def test_replay_uses_rmcs_reversed_torque_codec_and_resets_integrator():
    cfg = build_replay_config(SimpleNamespace(legacy=True))
    cascade = Cascade(cfg, "left", [40., 40.])
    zero = np.zeros(2)
    sign = -np.ones(2)
    np.testing.assert_allclose(cascade.request(zero, zero, zero, zero, zero, .001, sign), 54. / 4095.)
    capped = cascade.request(zero, zero, np.ones(2), zero, np.full(2, 50.), .001, sign)
    assert np.all((39.9 < capped) & (capped <= 40.))
    cascade.request(zero, zero, np.ones(2) * .1, zero, zero, .001, sign)
    assert cascade.integral.min() > 0.
    cascade.request(zero, zero, zero, zero, zero, .020, sign)
    np.testing.assert_array_equal(cascade.integral, zero)
