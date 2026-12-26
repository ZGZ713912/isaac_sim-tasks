"""Shared CPU test fixtures for wheelleg behavioral and config tests."""
from __future__ import annotations

from types import SimpleNamespace as S

import torch

from wheeled_tasks.wheelbipe_port.jump_objectives import JumpPhysics


def fake_cfg():
    return S(
        commands=S(
            ranges=S(),
            special_modes={k: S(iteration_start=0) for k in ("dash", "spin_low", "spin_mid")},
        ),
        rewards={"track_lin_vel_xy": 1.0, "joint_torque": -0.0001},
        events=S(reset_base=S(params={})),
    )


def tick(
    s,
    o,
    *,
    vz=0.8,
    root_vz=None,
    com_z=0.5,
    height=0.5,
    clear=0.15,
    force=0.0,
    length=0.38,
    age=None,
    motor=0.0,
    speed=0.0,
    momentum=0.0,
    pitch_rate=0.0,
):
    n = len(s.role)
    vec = lambda x: torch.full((n,), x, dtype=torch.float32)
    velocity = torch.zeros(n, 3)
    velocity[:, 2] = vz if root_vz is None else root_vz
    gravity = torch.zeros(n, 3)
    gravity[:, 2] = -1.0
    wheel_force = torch.full((n, 2), force / 2.0)
    legs = torch.as_tensor(length).float().expand(n, 2).clone()
    physics = JumpPhysics(
        vec(com_z),
        vec(vz),
        wheel_force,
        torch.full((n, 4), motor),
        torch.full((n, 4), speed),
        vec(0.2),
        pitch_rate=vec(pitch_rate),
        pitch_momentum=vec(momentum),
    )
    o.observe(
        s.delay + 0.4 if age is None else age,
        vec(height),
        velocity,
        gravity,
        torch.full((n, 2), clear),
        wheel_force,
        vec(0.0),
        leg_lengths=legs,
        physics=physics,
    )
    return physics


def rewards(s, o, length=0.30):
    wheel = torch.zeros(len(s.role), 2, 3)
    wheel[:, :, 2] = -length
    return o.reward_terms(s.delay + 0.4, torch.full((len(s.role),), 0.5), torch.full((len(s.role),), 0.8), wheel, 0.02)


def fly(s, o):
    tick(s, o, clear=0.0, force=200.0)
    tick(s, o, com_z=0.42)
    for _ in range(7):
        tick(s, o, com_z=0.47)
    assert o.flown[s.mask("jump")].all()
