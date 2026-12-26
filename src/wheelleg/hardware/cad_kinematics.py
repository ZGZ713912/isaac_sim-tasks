"""Closed-chain CAD forward kinematics and loop-closure pose solver."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def point(frame, local):
    return frame[:3, :3] @ np.asarray(local) + frame[:3, 3]


def fk(spec, q, root=None):
    result = {"base_link": np.eye(4) if root is None else root}
    pending = list(spec["joints"])
    while pending:
        before = len(pending)
        for j in pending[:]:
            if j["parent"] not in result:
                continue
            motion = np.eye(4)
            if j["type"] == "prismatic":
                motion[:3, 3] = np.asarray(j["axis"]) * q.get(j["name"], 0.)
            elif j["type"] != "fixed":
                motion[:3, :3] = Rotation.from_rotvec(np.asarray(j["axis"]) * q.get(j["name"], 0.)).as_matrix()
            result[j["child"]] = result[j["parent"]] @ np.asarray(j["origin"]) @ motion
            pending.remove(j)
        if len(pending) == before:
            raise ValueError("Disconnected joint tree")
    return result


def closure_error(spec, q):
    frames = fk(spec, q)
    return np.concatenate([
        point(frames[c["body0"]], c["local_pos0_m"]) - point(frames[c["body1"]], c["local_pos1_m"])
        for c in spec["constraints"]
    ])


def solve_pose(spec, prescribed, initial=None):
    q = dict.fromkeys((j["name"] for j in spec["joints"]), 0.)
    q.update(initial or {})
    q.update(prescribed)
    for j in spec["joints"]:
        if j["type"] == "fixed":
            q[j["name"]] = 0.
    unknown = [j["name"] for j in spec["joints"] if j["name"] not in prescribed and j["type"] != "fixed"]

    def residual(values):
        return closure_error(spec, {**q, **dict(zip(unknown, values))})

    result = least_squares(
        residual, [q[n] for n in unknown], xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200, diff_step=1e-5
    )
    q.update(zip(unknown, result.x.tolist()))
    if np.abs(residual(result.x)).max() > 2e-7:
        raise ValueError(f"Full vehicle loop solve failed: {np.abs(residual(result.x)).max()} m")
    return q
