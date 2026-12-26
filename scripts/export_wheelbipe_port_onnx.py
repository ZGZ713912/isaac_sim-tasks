#!/usr/bin/env python3
"""Export a fresh Wheelbipe-port actor and verify ONNX Runtime numerical parity."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from wheelleg.config.contract import check_constraint_gap


def generic_path(path, roots=()):
    resolved = Path(path).resolve()
    for name, base in [("isaac_wheeled_rl_train", ROOT), *roots]:
        if resolved.is_relative_to(base):
            return name + ":" + resolved.relative_to(base).as_posix()
    raise ValueError("Path has no repository mapping; provide --path-root NAME=DIR")


def training_course(run_dir, receipt):
    """Prefer the exact course used at training time, including CLI overrides."""
    from wheelleg.config.loader import spec_sha256, specification

    frozen = run_dir / "params/course.json"
    args = receipt["arguments"]
    spec = (json.loads(frozen.read_text()) if frozen.is_file()
            else specification(args["training_profile"], args.get("course_updates")))
    expected = receipt.get("effective_course_sha256")
    if expected and spec_sha256(spec) != expected:
        raise ValueError("Training course differs from the completed training receipt")
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--allow-pilot",action="store_true",help="Permit diagnostic exports before the full budget")
    parser.add_argument("--rmcs-contract", type=Path)
    parser.add_argument("--gas-model", type=Path)
    parser.add_argument("--path-root", action="append", default=[], metavar="NAME=DIR")
    args = parser.parse_args()
    if bool(args.rmcs_contract) != bool(args.gas_model):
        parser.error("--rmcs-contract and --gas-model must be supplied together")
    roots = []
    for mapping in args.path_root:
        name, separator, directory = mapping.partition("=")
        if not separator or not name or any(c in name for c in ":/\\"):
            parser.error("--path-root requires NAME=DIR with a repository name")
        roots.append((name, Path(directory).resolve()))

    path_name = lambda path: generic_path(path, roots)

    def generic_values(value):
        if isinstance(value, dict):
            return {k: generic_values(v) for k, v in value.items()}
        if isinstance(value, list):
            return [generic_values(v) for v in value]
        if isinstance(value, str) and Path(value).is_absolute():
            return path_name(value)
        return value
    import numpy as np
    import torch
    import onnx
    import onnxruntime as ort
    source = args.checkpoint.resolve()
    receipt = json.loads((source.parent/"receipt.json").read_text())
    if receipt["status"]!="training_complete":
        raise ValueError("Export requires a completed training receipt")
    gap_limit = receipt.get("constraint_gap_limit_m",.003)
    check_constraint_gap(receipt["max_constraint_gap_m"],gap_limit,"Completed training")
    from wheelleg.rewards.motion import observation_contract,actor_from_state_dict
    profile_spec = training_course(source.parent, receipt)
    expected_updates = int(profile_spec["total_updates"])
    if not args.allow_pilot and receipt["completed_updates"] != expected_updates:
        raise ValueError(f"Final export requires the complete {expected_updates}-update budget")
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest()!=receipt["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the completed training receipt")
    data = torch.load(source,map_location="cpu",weights_only=False)
    state = data["model_state_dict"]
    observation_abi = observation_contract(profile_spec)
    if receipt["native"]["actor_dim"] != observation_abi["actor_dim"]:
        raise ValueError("Receipt actor dimension differs from its observation history contract")
    actor_dim = observation_abi["actor_dim"]
    actor = actor_from_state_dict(state,actor_dim)
    # Source empirical normalization is disabled. Refuse a different policy
    # instead of silently dropping an inferred preprocessing layer.
    normalization = {k:v for k,v in state.items() if "obs_normalizer" in k}
    if normalization:
        raise ValueError("This source actor unexpectedly contains observation normalization")
    checkpoint_path = path_name(source)
    rmcs_contract = json.loads(args.rmcs_contract.read_text()) if args.rmcs_contract else None
    header = None
    if rmcs_contract is not None:
        from generate_jump_policy_header import generate
        header = generate(rmcs_contract, args.gas_model.read_bytes())
        path_name(args.rmcs_contract)
        path_name(args.gas_model)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=False)
    target = args.output/"policy.onnx"
    torch.onnx.export(actor,torch.zeros(1,actor_dim),str(target),input_names=["obs"],output_names=["actions"],
        dynamic_axes={"obs":{0:"batch"},"actions":{0:"batch"}},opset_version=17,dynamo=False)
    onnx.checker.check_model(str(target))
    session = ort.InferenceSession(str(target),providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(107)
    sample = rng.uniform(-5.,5.,size=(1024,actor_dim)).astype(np.float32)
    with torch.inference_mode():
        expected = actor(torch.from_numpy(sample)).numpy()
    actual = session.run(None,{"obs":sample})[0]
    error = float(np.max(np.abs(actual-expected)))
    if not np.allclose(actual,expected,rtol=1e-5,atol=1e-5):
        raise ValueError(f"ONNX actor parity failed: {error}")
    metadata = {}
    header_sha = None
    if rmcs_contract is not None:
        model = onnx.load(str(target))
        graph = model.graph.SerializeToString()
        metadata = {entry.key: entry.value for entry in model.metadata_props}
        policy_hz = rmcs_contract["policy_hz"]
        if int(policy_hz) != policy_hz or policy_hz <= 0:
            raise ValueError("RMCS policy_hz must be a positive integer")
        metadata.update({
            "wheelbipe_deployment_contract_sha256": rmcs_contract["deployment_contract_sha256"],
            "rmcs_observation_contract_sha256": rmcs_contract["observation_contract_sha256"],
            "leg_target_model_spec_sha256": rmcs_contract["model_spec_sha256"],
            "rmcs_observation_version": rmcs_contract["observation_version"],
            "rmcs_obs_normalization": "none",
            "policy_hz": str(int(policy_hz)),
            "pilot": "true" if args.allow_pilot else "false",
            "rmcs_checkpoint_sha256": hashlib.sha256(content).hexdigest(),
        })
        onnx.helper.set_model_props(model, metadata)
        onnx.checker.check_model(model)
        onnx.save(model, str(target))
        if onnx.load(str(target)).graph.SerializeToString() != graph:
            raise ValueError("Writing metadata changed the ONNX graph")
        restamped = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        final = restamped.run(None, {"obs": sample})[0]
        if actual.tobytes() != final.tobytes():
            raise ValueError("Writing metadata changed inference values")
        header_path = args.output / "jump_policy.hpp"
        header_path.write_text(header)
        header_sha = hashlib.sha256(header_path.read_bytes()).hexdigest()
    contract = dict(schema="wheelbipe-v202-onnx-contract-v1",checkpoint=checkpoint_path,
        checkpoint_sha256=hashlib.sha256(content).hexdigest(),
        onnx_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),completed_updates=receipt["completed_updates"],
        source_snapshot_sha256=receipt["source_snapshot_sha256"],
        asset_manifest_sha256=receipt["asset_manifest_sha256"],
        native=receipt["native"],actor="deterministic Gaussian mean; no teacher or previous policy",
        obs_dim=actor_dim,observation_contract=observation_abi,action_dim=6,opset=17,parity_samples=len(sample),max_absolute_error=error,
        constraint_gap_limit_m=gap_limit,training_constraint_gap_peak_m=receipt["max_constraint_gap_m"],
        constraint_gap_hard_limit_enabled=gap_limit is not None,
        diagnostic_sampling_scope=receipt.get("diagnostic_sampling_scope","all physics steps; historical receipt"),
        behavior_qualified=False,hardware_mapping_verified=False,
        observation_order="each 35D frame: source V14 command(3), height(1), gyro(3), gravity(3), leg-relative-position(4), muted-wheel-position(2), joint-velocity(6), previous-action(6), control-mode(7); flatten frames newest first",
        preprocessing="original V14 clip/scale and v2 sensor model, then observation_contract history; repeat first frame on reset and append once per 20ms policy tick; see params/env.yaml",
        postprocessing="leg defaults + 0.5*action; wheels 10*action rad/s; v202 PD, physical spring, limits and measured wheel response required; cancellation FF is selected by native.gas_cancellation_feedforward",
        gas_cancellation_feedforward=receipt["native"].get("gas_cancellation_feedforward",True),
        deployment_requires_matching_low_level_control=True)
    if rmcs_contract is not None:
        contract.update(
            rmcs_contract=dict(path=path_name(args.rmcs_contract),
                sha256=hashlib.sha256(args.rmcs_contract.read_bytes()).hexdigest()),
            gas_model=dict(path=path_name(args.gas_model),
                sha256=hashlib.sha256(args.gas_model.read_bytes()).hexdigest()),
            header_sha256=header_sha, metadata=metadata, metadata_graph_unchanged=True,
            metadata_bitwise_parity_samples=len(sample), pilot=bool(args.allow_pilot))
    contract = generic_values(contract)
    # The textual order above is checked against dimensions rather than being
    # used as executable preprocessing; exact per-field scales remain in YAML.
    (args.output/"contract.json").write_text(json.dumps(contract,indent=2)+"\n")
    print(json.dumps(dict(path=str(target),max_absolute_error=error,completed_updates=receipt["completed_updates"]),indent=2))


if __name__=="__main__":
    main()
