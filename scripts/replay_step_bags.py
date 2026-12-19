"""Offline D435i geometry replay. No invented inertial signals or jump commands."""

import argparse
import json
from pathlib import Path
import sqlite3
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wheeled_tasks.wheelbipe_port.step_fusion import fronts


def read(path):
    c = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        ids = {n: i for i, n in c.execute("select id,name from topics")}
        prefix = "/device_0/sensor_0/"

        def text(key):
            blob = c.execute(
                "select data from messages where topic_id=? limit 1",
                (ids[prefix + key],),
            ).fetchone()[0]
            return blob[8:-1].decode()

        calibration = text("Depth_0/camera_info")
        expected = "width=640;height=480;fx=385.09375;ppx=322.519379;fy=385.09375;ppy=244.709396"
        if (
            not calibration.startswith(expected)
            or abs(float(text("option/Depth_Units/value")) - 0.001) > 1e-8
        ):
            raise ValueError("Unexpected intrinsics or scale")
        stream = ids[prefix + "Depth_0/image/data"]
        for ts, blob in c.execute(
            "select timestamp,data from messages where topic_id=? order by timestamp",
            (stream,),
        ):
            if len(blob) != 614452 or b"mono16" not in blob[:52]:
                raise ValueError("Unexpected ROS image encoding")
            yield ts, np.frombuffer(blob, dtype="<u2", offset=52).reshape(480, 640)
    finally:
        c.close()


x, y = np.meshgrid(
    (np.arange(640) - 322.519379) / 385.09375, (np.arange(480) - 244.709396) / 385.09375
)


def align(d):
    z = d * 0.001
    # Fit near ground only, without assuming a fixed bag pitch or real IMU.
    crop = z[345::4, 185:455:4]
    keep = (crop > 0.25) & (crop < 1.2)
    if keep.sum() < 180:
        return
    pt = np.stack([crop * x[345::4, 185:455:4], crop * y[345::4, 185:455:4], crop], 2)[
        keep
    ]
    for _ in range(3):
        n = np.linalg.lstsq(pt, np.ones(len(pt)), rcond=None)[0]
        h = 1 / np.linalg.norm(n)
        n *= h
        pt = pt[abs(pt @ n - h) < 0.012]
        if len(pt) < 120:
            return
    if n[1] < 0.72 or h < 0.13 or h > 0.72:
        return
    f = np.array([0, 0, 1.0]) - n * n[2]
    f /= np.linalg.norm(f)
    r = np.cross(n, f)

    def proj(v):
        return (v[0] * x + v[1] * y + v[2]) * z

    return np.stack([proj(f), proj(r), h - proj(n)]).astype("f").reshape(3, -1)


def summarize(rows):
    def hits(column):
        found = []
        for j in range(len(rows) - 2):
            a = rows[j : j + 3]
            if all(r[column] is not None and 0.5 < r[2] < 1.30 for r in a):
                if (
                    max(r[2] for r in a) - min(r[2] for r in a) < 0.09
                    and a[-1][1] - a[0][1] < 100_000_000
                ):
                    found.append(j)
        return found

    first, second = hits(2), hits(3)
    return dict(
        frames=len(rows),
        front_windows=len(first),
        double_windows=len(second),
        first_double=second[0] if second else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {}
    root = args.directory.resolve()
    for path in sorted(root.glob("*/*.db3")):
        rows = []
        for i, (ts, d) in enumerate(read(path)):
            points = align(d)
            result = (
                fronts(*torch.from_numpy(points).unsqueeze(1))
                if points is not None
                else [np.inf, np.inf]
            )
            rows.append(
                [
                    i,
                    ts,
                    *[round(float(v), 3) if float(v) < 2.5 else None for v in result],
                ]
            )
        summary[str(path.relative_to(root))] = summarize(rows)
        (args.output / (path.stem + ".json")).write_text(json.dumps(rows))
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
