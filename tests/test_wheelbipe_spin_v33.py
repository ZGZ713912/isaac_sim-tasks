"""Disjoint spin phases, unilateral geometry, anti-farming and jump retention."""
from types import SimpleNamespace

import pytest
import torch

from wheeled_tasks.wheelbipe_port.mixed_curriculum import TaskSchedule
from wheeled_tasks.wheelbipe_port.spin_course import GimbalScan, RPM
from wheeled_tasks.wheelbipe_port.terrain_objectives import BumpObserver
from wheeled_tasks.wheelbipe_port.training_profile import (
    REAL2SIM_V32_PROFILE, REAL2SIM_V33_PROFILE, phase_for_update, specification,
)


def schedule():
    spec = specification(REAL2SIM_V33_PROFILE)
    s = TaskSchedule(512, "cpu", 107, spec)
    s.reset(torch.arange(len(s.role)), 24999)
    return s


def test_retention_and_budget():
    old, new = (specification(p) for p in (REAL2SIM_V32_PROFILE, REAL2SIM_V33_PROFILE))
    for key in ("jump", "control", "real2sim", "stability_rewards"):
        assert old[key] == new[key]
    for task in ("jump", "airborne"):
        assert old["task_fractions"][task] == new["task_fractions"][task]
    half = specification(REAL2SIM_V33_PROFILE, 12500)
    assert half["gimbal_scan"]["ramp"] == [7500, 10750]
    assert half["bump"]["unlock"]["full_update"] == 8000


def test_reverse():
    s = schedule()
    phase = dict(phase_for_update(24999, s.spec), completed_update=24999)
    c = s.spin_course
    ids = s.mask("spin").nonzero().flatten()
    a, b, d = ids[:3]
    c.mode[ids[:3]] = torch.tensor([.8, .95, .1])

    def step(t):
        cmd, h = s.update_commands(torch.full_like(s.height, t), phase)
        return cmd[:, 2].clone(), h.clone()

    w, height = step(0)
    assert (w[ids].abs()*RPM > 149.99).any()
    assert not c.reverse.any()
    yaw, h = step(5.)
    assert c.reverse[a] and c.reverse[b] and c.steady[d]
    assert yaw[a] == w[a] and yaw[b] == -w[b] and yaw[d] == w[d]
    assert torch.equal(h[ids[:2]], height[ids[:2]])
    assert 1.4 <= c.duration[a] <= 2.
    mid, _ = step(5.+float(c.duration[a])/2)
    assert mid[a].abs() < 1e-4
    final, _ = step(7.1)
    assert c.after[a] and not c.reverse[a] and final[a] == -w[a]
    s.reset(ids, 24999)
    step(0.)
    assert not c.reverse.any()


@pytest.mark.parametrize("work,correct,success", [(True, True, True), (False, True, False), (True, False, False)])
def test_strip(work, correct, success):
    s = schedule()
    t = s.terrain
    ids = t.ids["bump"]
    assert t.limits(4999)["bump"] == 0
    assert t.limits(16000)["bump"] == pytest.approx(.07)
    b = BumpObserver(s, .005)
    z = torch.zeros_like(s.height)
    xy = z.new_zeros(len(z), 2, 2)
    xy[:, :, 1] = torch.tensor([.22, -.22])
    left = t.strip_offsets[:, 0] > 0
    side = torch.stack((left, ~left), 1)
    power = torch.ones_like(xy[..., 0])*100.*work
    for x, tuck in ((.68, 0.), (.77, .7), (.85, .85), (1.6, 0.)):
        xy[:, :, 0] = x
        reach = .25-(side if correct else ~side)*t.terrain_height[:, None]*tuck
        b.observe(z, xy, z, z, z+1, z+1, z, z, leg_reach=reach,
                  force_z=power*0+60., leg_power=power)
        if x == .85:
            actual = s.support_height(xy)
            assert torch.equal(actual[ids], (side*t.terrain_height[:, None])[ids])
    assert b.settled[ids, 0].all()
    assert (b.strip_succeeded[ids, 0] == success).all()
    b.begin_interval()
    assert b.tuck_credit.sum() == 0.
    assert not b.done_now.any()


def test_scan_neutral_then_periodic():
    s = schedule()
    q = s.height.new_zeros(len(s.height), 2)
    robot = SimpleNamespace(cad_joint_names=["M_joint1", "M_joint2"],
                            data=SimpleNamespace(joint_pos=q, joint_vel=q),
                            set_joint_effort_target=lambda torque, joint_ids: None)
    scan = GimbalScan(robot, s)
    scan.reset(torch.arange(len(q)))
    scan.apply(q[:, 0]+2., 14000)
    assert not scan.error.any()
    scan.apply(q[:, 0]+2., 24999)
    assert (scan.error.abs() <= scan.amplitude_rad).all()
    assert (scan.error.max(0).values > .2).all() and (scan.error.min(0).values < -.2).all()
