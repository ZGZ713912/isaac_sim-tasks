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
from wheeled_tasks.wheelbipe_port.auto_jump_landing import LANDING
from wheeled_tasks.wheelbipe_port.tof_array import TOF, TOF_SHAPE, ToFConfig
from wheeled_tasks.wheelbipe_port.tof_trigger import (
    CHANNELS, FAR, ToFTerrainNet, tof_riser_coordinates, validate_tof_window,
)


def dataset(paths, contract_sha, window, sensor):
    tof = sensor == "tof"
    height_low, height_high = LANDING["step_height_m"] if tof else (.18, .22)
    image_shape = (TOF["history_frames"]*CHANNELS, *TOF_SHAPE) if tof else (HISTORY*4, ROWS, COLS)
    groups = []
    identities = []
    for path in paths:
        item = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if item["contract_sha256"] != contract_sha or item.get("sensor", "depth") != sensor:
            raise ValueError(f"Incompatible sensor or calibration in {path}")
        labels = torch.tensor([case["surface"] == "up" and height_low <= case["rise"] <= height_high
                               for case in item["cases"]], dtype=torch.bool)
        truth, ego, ready = item["truth_m"], item["state"], item["ready"]
        if (truth.shape != ready.shape or truth.shape != ego.shape[:-1] or truth.shape[1] != len(labels)
                or ego.shape[-1] != len(FIELDS) or item["images"].shape != (*truth.shape, *image_shape)):
            raise ValueError(f"Unexpected training tensor shapes in {path}")
        keep = ready & (truth >= .07) & (truth <= (FAR if tof else .67)) & torch.isfinite(ego).all(-1)
        image = item["images"][keep].contiguous()
        state, distance = ego[keep], truth[keep]
        known_step = labels.expand_as(truth)[keep]
        if tof:
            _, _, points = tof_riser_coordinates(image.float())
            step = known_step & (points >= 3)
            auxiliary = torch.tensor([case["rise"] for case in item["cases"]]).expand_as(truth)[keep]
        else:
            _, pixels = riser_coordinates(image.float(), state)
            step = known_step & (pixels >= 6) & (distance <= .50)
            low, high = window["approach_speed_m_s"]
            speed = state[:, 13]
            target_error = distance-timing_target(speed, window)
            auxiliary = (step & (speed >= low-1e-5) & (speed <= high+1e-5)
                         & (target_error >= -.029) & (target_error <= .025))
        groups.append((image, state, distance, step, auxiliary))
        identities.append({"path": str(path), "seed": item["seed"], "domain": item["domain"],
                           "selected_samples": len(state), "visible_steps": int(step.sum())})
        if not tof:
            identities[-1]["request_window_samples"] = int(auxiliary.sum())
    data = tuple(torch.cat(column, dim=0) for column in zip(*groups))
    targets = data[-2:-1] if tof else data[-2:]
    if any(not target.any() or target.all() for target in targets):
        raise ValueError("Dataset must contain both positive and negative label samples")
    return data, identities


def losses(model, data, weights, sensor):
    images, state, truth, step, auxiliary = data
    step_logit, estimate, prediction = model(images.float(), state)
    classification = F.binary_cross_entropy_with_logits(step_logit, step.float(), pos_weight=weights[0])
    visible = step.sum().clamp_min(1)
    if sensor == "tof":
        distance = F.smooth_l1_loss(estimate, truth, beta=.018, reduction="none")
        rise = F.smooth_l1_loss(prediction, auxiliary, beta=.015, reduction="none")
        loss = classification + ((18.*distance+12.*rise)*step).sum()/visible
    else:
        estimate = current_distance(estimate, state)
        request = F.binary_cross_entropy_with_logits(prediction, auxiliary.float(), pos_weight=weights[1])
        distance = F.smooth_l1_loss(estimate, truth, beta=.008, reduction="none")
        loss = classification + .7*request + 40.*(distance*step).sum()/visible
    return loss, step_logit, prediction, (estimate-truth).abs()


def summaries(model, data, weights, batch_size, window, sensor):
    with torch.inference_mode():
        outputs = [losses(model, batch, weights, sensor) for batch in zip(*(t.split(batch_size) for t in data))]
        loss, step, auxiliary, error = zip(*outputs)
        detected = torch.cat(step).sigmoid() >= window["confidence"]
        actual_step, actual_auxiliary = data[-2:]
        def metrics(name, prediction, truth):
            correct = (prediction & truth).sum()
            return {name+"_precision": float(correct/prediction.sum().clamp_min(1)),
                    name+"_recall": float(correct/truth.sum())}
        result = {"loss": float(torch.stack(loss).mean()), "edge_mae_m": float(torch.cat(error)[actual_step].mean()),
                  **metrics("step", detected, actual_step)}
        if sensor == "tof":
            result["rise_mae_m"] = float((torch.cat(auxiliary)-actual_auxiliary).abs()[actual_step].mean())
        else:
            in_window = torch.cat(auxiliary).sigmoid() >= window["timing_probability"]
            result.update(metrics("timing", detected & in_window, actual_auxiliary))
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", nargs="+", type=Path, required=True)
    p.add_argument("--validation", nargs="+", type=Path, required=True)
    p.add_argument("--window", type=Path, required=True)
    p.add_argument("--sensor", choices=("tof", "depth"), default="tof")
    p.add_argument("--tof-pitch", type=float, default=TOF["pitch_down_deg"])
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
    window = json.loads(args.window.read_text())
    tof = ToFConfig(args.tof_pitch) if args.sensor == "tof" else None
    if tof is not None:
        validate_tof_window(window)
        contract_sha = tof.sha256
    else:
        validate_window(window)
        contract_sha = hashlib.sha256(CONTRACT_FILE.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device(args.device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    from torch.utils.tensorboard import SummaryWriter

    control = TrainingControl(f"V100-{args.sensor}-trigger", synchronize=sync)
    writer = SummaryWriter(str(args.output/"events"))
    print(f"[trainctl] {control.run_id}", flush=True)
    receipt = dict(status="failed", run_id=control.run_id, contract_sha256=contract_sha, window=window,
                   sensor=args.sensor, tof_pitch=args.tof_pitch if tof is not None else None,
                   seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate)
    try:
        train, receipt["train"] = dataset(args.train, contract_sha, window, args.sensor)
        valid, receipt["validation"] = dataset(args.validation, contract_sha, window, args.sensor)
        train, valid = tuple(t.to(device) for t in train), tuple(t.to(device) for t in valid)
        targets = train[-2:-1] if tof is not None else train[-2:]
        weights = [(1./target.float().mean()-1.).clamp(1., cap) for target, cap in zip(targets, (8., 18.))]
        model = (ToFTerrainNet() if tof is not None else TerrainTriggerNet()).to(device)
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
                loss, *_ = losses(model, tuple(value[ids] for value in train), weights, args.sensor)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                train_loss += loss.detach()
            schedule.step()
            model.eval()
            summary = summaries(model, valid, weights, args.batch_size, window, args.sensor)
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
                                sensor=args.sensor, contract_sha256=contract_sha, window=window, epoch=epoch+1), path)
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
