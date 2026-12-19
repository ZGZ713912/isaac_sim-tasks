"""Train only the high-level action selector from measured V28 physics trials."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wheeled_algo.training_control import TrainingControl
from wheeled_tasks.wheelbipe_port.step_fusion import JumpWindow
from run_frozen_jump import SHA


def fit(a):
    if hashlib.sha256(a.checkpoint.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected V28 checkpoint")
    rows = []
    provenance = {}
    for path in a.trials:
        cfg = json.loads((path.parent / "args.json").read_text())
        if cfg.get("sensor", "oracle") != "oracle" or cfg.get("double", False):
            raise ValueError("Expected single-step search trajectories")
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.extend(
            r
            for r in json.loads(path.read_text())
            if r["requests"] == 1
            and r["rise"] == 0.2
            and r["apex"] == 0.55
            and r["tuck_end_s"] > 0
        )
    x = torch.tensor(
        [[r["speed"], r["request_distance"], r["tuck_end_s"]] for r in rows]
    )
    y = torch.tensor([float(r["success"]) for r in rows])
    if y.sum() < 2 or y.sum() == len(y):
        raise ValueError("Need distinct safe landings and failures")
    torch.manual_seed(a.seed)
    model = JumpWindow()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.02)
    a.output.mkdir(parents=True, exist_ok=False)
    control = TrainingControl("V28-jump-window")
    print(control.run_id, flush=True)
    writer = SummaryWriter(str(a.output))
    status = "failed"
    try:
        for i in range(a.epochs):
            control.checkpoint("V28 landing classifier", completed_updates=i)
            logits = model(x)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, y, pos_weight=(len(y) - y.sum()) / y.sum()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            writer.add_scalar("Window/weighted_bce", loss.item(), i)
            for key in ("pause_count", "paused_seconds", "active_seconds"):
                writer.add_scalar("TrainControl/" + key, control.snapshot()[key], i)
        torch.save(
            dict(
                model=model.state_dict(),
                actor_sha=SHA,
                trials=provenance,
                samples=len(rows),
                positives=int(y.sum()),
            ),
            a.output / "window.pt",
        )
        print(
            len(rows),
            int(y.sum()),
            float(loss.detach()),
            model.choose(torch.tensor([1.2, 1.35, 1.5, 1.65, 1.8])).detach(),
        )
        status = "finished"
    finally:
        control.close(status)
        writer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=Path, nargs="+", required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--seed", type=int, default=28)
    fit(p.parse_args())
