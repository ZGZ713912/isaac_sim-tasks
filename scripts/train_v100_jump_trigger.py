#!/usr/bin/env python3
"""Fit the V100 trigger to Isaac Sim sensor records and measured timing windows."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from wheeled_algo.training_control import TrainingControl
from wheeled_tasks.wheelbipe_port.auto_jump import (
    COLS, CONTRACT_FILE, FIELDS, HISTORY, ROWS, TerrainTriggerNet, current_distance,
    riser_coordinates, timing_target, validate_window,
)


def dataset(paths, contract_sha, window):
    groups = []
    identities = []
    for path in paths:
        groups_for_path = []
        item = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if item["contract_sha256"] != contract_sha:
            raise ValueError(f"Incompatible camera and observation contract in {path}")
        labels = torch.tensor([case["surface"] == "up" and .18 <= case["rise"] <= .22
                               for case in item["cases"]])
        truth, ego, ready = item["truth_m"], item["state"], item["ready"]
        if (truth.shape != ready.shape or truth.shape != ego.shape[:-1] or truth.shape[1] != len(labels)
                or ego.shape[-1] != len(FIELDS) or item["images"].shape != (*truth.shape, 4*HISTORY, ROWS, COLS)):
            raise ValueError(f"Unexpected training tensor shapes in {path}")
        # Do not ask the detector to see beyond the camera or learn from resets.
        keep = ready & (truth >= .07) & (truth <= .67) & torch.isfinite(ego).all(-1)
        image = item["images"][keep].contiguous()
        state, distance = ego[keep], truth[keep]
        known_step = labels.expand_as(truth)[keep]
        _, pixels = riser_coordinates(image.float(), state)
        step = known_step & (pixels >= 6) & (distance <= .50)
        low, high = window["approach_speed_m_s"]
        speed = state[:, 13]
        target_error = distance-timing_target(speed, window)
        timing = (step & (speed >= low-1e-5) & (speed <= high+1e-5)
                  & (target_error >= -.029) & (target_error <= .025))
        groups_for_path.extend((image, state, distance, step, timing))
        groups.append(groups_for_path)
        identities.append({"path": str(path), "seed": item["seed"], "domain": item["domain"],
                           "selected_samples": len(state), "visible_steps": int(step.sum()),
                           "request_window_samples": int(timing.sum())})
    images, state, distance, step, timing = (torch.cat(column, dim=0) for column in zip(*groups))
    if not step.any() or not timing.any() or step.all() or timing.all():
        raise ValueError("Depth dataset must contain both positive and negative timing and terrain samples")
    return (images, state, distance, step, timing), identities


def losses(model, data, weights):
    images, state, truth, step, timing = data
    step_logit, estimate, timing_logit = model(images.float(), state)
    estimate = current_distance(estimate, state)
    classification = F.binary_cross_entropy_with_logits(step_logit, step.float(), pos_weight=weights[0])
    request = F.binary_cross_entropy_with_logits(timing_logit, timing.float(), pos_weight=weights[1])
    error = (estimate-truth).abs()
    metric = (F.smooth_l1_loss(estimate, truth, beta=.008, reduction="none")*step).sum()/step.sum().clamp_min(1)
    loss = classification + .7*request + 40.*metric
    return loss, step_logit, timing_logit, error


def summaries(model, data, weights, batch_size, window):
    with torch.inference_mode():
        outputs = [losses(model, batch, weights) for batch in zip(*(t.split(batch_size) for t in data))]
        loss, step, timing, error = zip(*outputs)
        detected = torch.cat(step).sigmoid() >= window["confidence"]
        in_window = torch.cat(timing).sigmoid() >= window["timing_probability"]
        actual_step, actual_window = data[-2:]
        def metrics(name, prediction, truth):
            correct = (prediction & truth).sum()
            return {name+"_precision": float(correct/prediction.sum().clamp_min(1)),
                    name+"_recall": float(correct/truth.sum())}
        return {"loss": float(torch.stack(loss).mean()), "edge_mae_m": float(torch.cat(error)[actual_step].mean()),
                **metrics("step", detected, actual_step), **metrics("timing", detected & in_window, actual_window)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", nargs="+", type=Path, required=True)
    p.add_argument("--validation", nargs="+", type=Path, required=True)
    p.add_argument("--window", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=192)
    p.add_argument("--learning-rate", type=float, default=.0015)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=101)
    args = p.parse_args()
    if (args.output.exists() or args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0.
            or {x.resolve() for x in args.train} & {x.resolve() for x in args.validation}):
        p.error("Use separate datasets, positive training settings and a new output directory")
    window = validate_window(json.loads(args.window.read_text()))
    contract_sha = hashlib.sha256(CONTRACT_FILE.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device(args.device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    from torch.utils.tensorboard import SummaryWriter

    control = TrainingControl("V100-depth-trigger", synchronize=sync)
    writer = SummaryWriter(str(args.output/"events"))
    print(f"[trainctl] {control.run_id}", flush=True)
    receipt = dict(status="failed", run_id=control.run_id, contract_sha256=contract_sha, window=window,
                   seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate)
    try:
        train, receipt["train"] = dataset(args.train, contract_sha, window)
        valid, receipt["validation"] = dataset(args.validation, contract_sha, window)
        train, valid = tuple(t.to(device) for t in train), tuple(t.to(device) for t in valid)
        weights = [(1./target.float().mean()-1.).clamp(1., cap) for target, cap in zip(train[-2:], (8., 18.))]
        model = TerrainTriggerNet().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=2e-4)
        best = float("inf")
        for epoch in range(args.epochs):
            model.train()
            batches = torch.randperm(len(train[0]), device=device).split(args.batch_size)
            train_loss = torch.zeros((), device=device)
            for ids in batches:
                control.checkpoint("supervised minibatch", completed_updates=epoch)
                optimizer.zero_grad(set_to_none=True)
                loss, *_ = losses(model, tuple(value[ids] for value in train), weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                train_loss += loss.detach()
            schedule.step()
            model.eval()
            summary = summaries(model, valid, weights, args.batch_size, window)
            score = summary["loss"] + 3.*summary["edge_mae_m"]
            if not torch.isfinite(train_loss) or not all(torch.isfinite(torch.tensor(v)) for v in summary.values()):
                raise ValueError("Non-finite training or validation output")
            writer.add_scalar("V100Train/loss", float(train_loss/len(batches)), epoch+1)
            for key, value in summary.items():
                writer.add_scalar("V100Validation/"+key, value, epoch+1)
            control.checkpoint("supervised epoch complete", completed_updates=epoch+1)
            stat = control.snapshot()
            for key in ("pause_count", "paused_seconds", "active_seconds"):
                writer.add_scalar("TrainControl/"+key, stat[key], epoch+1)
            if score < best:
                best = score
                receipt.update(best_epoch=epoch+1, best_validation=summary)
                path = args.output/"trigger.tmp"
                torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                                contract_sha256=contract_sha, window=window, epoch=epoch+1), path)
                path.replace(args.output/"trigger.pt")
            if epoch == 0 or (epoch+1) % 10 == 0:
                print(json.dumps({"epoch": epoch+1, **summary}), flush=True)
        receipt.update(status="complete", trigger_sha256=hashlib.sha256((args.output/"trigger.pt").read_bytes()).hexdigest())
    except BaseException as error:
        receipt["error"] = repr(error)
        raise
    finally:
        control.close("finished" if receipt["status"] == "complete" else "failed")
        writer.close()
        receipt["trainctl"] = {key: control.snapshot()[key] for key in ("pause_count", "paused_seconds", "active_seconds")}
        (args.output/"receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
