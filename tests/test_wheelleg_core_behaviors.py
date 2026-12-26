"""Core behavioral invariants for V37 curriculum, jump physics, launch momentum, and spin course."""
from __future__ import annotations

import torch

from wheelleg.config import DEFAULT_PROFILE, specification
from wheeled_tasks.wheelbipe_port.launch import pitch_momentum
from wheeled_tasks.wheelbipe_port.mixed_curriculum import JumpObserver, TaskSchedule, quota_counts, rollout_metrics
from wheeled_tasks.wheelbipe_port.spin_course import GimbalScan


def test_task_schedule_quotas_and_rollout_metrics_cover_v37_tasks():
    spec = specification(DEFAULT_PROFILE)
    counts = quota_counts(1024, spec)
    assert sum(counts.values()) == 1024
    assert set(counts) == set(spec["tasks"])

    schedule = TaskSchedule(128, "cpu", 107, spec)
    schedule.reset(torch.arange(128), 10000)
    adv = torch.randn(24, 128, 1)
    rew = torch.randn(24, 128, 1)
    ret = torch.randn(24, 128, 1)
    metrics = rollout_metrics(schedule.role, adv, rew, ret, schedule.tasks)
    assert sum(int(metrics[f"MixedRollout/{t}/samples"]) for t in schedule.tasks) == 24 * 128


def test_pitch_momentum_is_frame_and_translation_invariant():
    mass = torch.ones(1, 2)
    rotation = torch.eye(3).repeat(1, 2, 1, 1)
    rotation[0, 0] = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    inertia = torch.eye(3).repeat(1, 2, 1, 1)
    inertia[0, 0, 0, 0] = 3.0
    pos = torch.tensor([[[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    vel = torch.tensor([[[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]])
    omega = torch.tensor([[[0.0, -2.0, 0.0], [0.0, 0.0, 0.0]]])
    axis = torch.tensor([[0.0, 1.0, 0.0]])
    base = pitch_momentum(mass, inertia, pos, vel, omega, rotation, axis)
    shifted = pitch_momentum(
        mass,
        inertia,
        pos + torch.tensor([[[5.0, -3.0, 2.0]]]),
        vel + torch.tensor([[[1.5, 0.5, -0.5]]]),
        omega,
        rotation,
        axis,
    )
    torch.testing.assert_close(base, shifted, atol=1e-5, rtol=1e-5)


def test_gimbal_scan_bounds_and_reset_isolation():
    from types import SimpleNamespace

    spec = specification(DEFAULT_PROFILE)
    schedule = TaskSchedule(64, "cpu", 107, spec)
    applied = []
    robot = SimpleNamespace(
        cad_joint_names=["M_joint1", "M_joint2"],
        data=SimpleNamespace(joint_pos=torch.zeros(64, 2), joint_vel=torch.zeros(64, 2)),
        set_joint_effort_target=lambda t, joint_ids: applied.append((t.clone(), joint_ids)),
    )
    scan = GimbalScan(robot, schedule)
    scan.reset(torch.arange(64))
    scan.apply(torch.full((64,), 1.0), 20000)
    assert len(applied) == 1
    torque, joint_ids = applied[0]
    assert torque.shape == (64, 2) and joint_ids == [0, 1]
    assert torch.isfinite(torque).all()
    assert (torque.abs() <= scan.cap_nm + 1e-6).all()


def test_jump_observer_initializes_and_resets_cleanly_on_v37():
    spec = specification(DEFAULT_PROFILE)
    schedule = TaskSchedule(64, "cpu", 211, spec)
    schedule.reset(torch.arange(64), 15000)
    observer = JumpObserver(schedule, 0.005, torch.full((64,), 23.0))
    observer.reset(torch.arange(64))
    assert observer.sequence is not None
    assert not observer.flown.any()
