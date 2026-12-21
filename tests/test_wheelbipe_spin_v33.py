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


def test_corrections_measured_bank_and_height_limits():
    from test_wheelbipe_cornering import make_corner
    c = make_corner(schedule().spec, [True]*7+[False])
    height = torch.tensor([.305]*5+[.23, .42, .305])
    age = torch.ones_like(height)
    cmd = torch.zeros(8, 3)
    cmd[:, 0] = 2.
    cmd[:, 2] = torch.tensor([.2, 1., 1., 1., -1., 1.25, -1.25, 1.])
    measured = torch.tensor([1., .4, -1., 1., -1., 1.25, -1.25, 1.])
    for _ in range(70):
        c.begin_interval(cmd, height, age, speed=cmd[:, 0], yaw_rate=measured)
    assert not c.lean[:3].any() and not c.lean[-1]
    assert 0. < c.lean[5] < c.lean[3] <= torch.deg2rad(torch.tensor(11.))
    assert c.lean[4] < c.lean[6] < 0.
    assert torch.equal(c.height, height)
    y, radius, width, lo, hi = c.geometry
    assert ((c.reach >= lo) & (c.reach <= hi)).all()
    a = c.lean[:, None]
    reconstructed = (radius+c.reach)*a.cos()+width*a.sin().abs()+y*a.sin()
    torch.testing.assert_close(reconstructed, height[:, None].expand(-1, 2))
    cmd[:, 2] = 0.
    for _ in range(55):
        c.begin_interval(cmd, height, age, speed=cmd[:, 0], yaw_rate=measured)
    assert c.lean.abs().max() < .001
    g = torch.tensor([.6, 0., -.8]).repeat(8, 1)
    assert c.motion_terms(height, g, -g*10.)["motion_roll_rate"].max() == 0.
    assert c.motion_terms(height, g, g.roll(1, dims=1))["motion_roll_rate"][0] > 0.


def test_spin_height_tracking_and_slew():
    s = schedule()
    c = s.spin_course
    phase = dict(phase_for_update(24999, s.spec), completed_update=24999)
    ids = s.mask("spin").nonzero().flatten()
    c.mode[ids] = .3

    def step(t):
        return s.update_commands(torch.full_like(s.height, t), phase)[1].clone()

    initial = step(0)
    assert torch.equal(step(2.)[ids], initial[ids])
    assert (step(2.02)[ids]-initial[ids]).abs().max() <= .01334
    assert torch.allclose(step(3.)[ids], c.next_stance[ids])
    assert torch.allclose(step(8.)[ids], initial[ids])
    z = torch.zeros_like(initial)
    obj = SimpleNamespace(roll=z, pitch=z, hold=SimpleNamespace(radius=z, valid=z.bool()))
    terms = {k: z+1 for k in ("position_hold", "spin_wide_tracking", "track_ang_vel_z", "track_ang_vel_z_square")}
    error = z.clone()
    error[ids[:3]] = torch.tensor([0., .10, .17])
    c.shape(terms, z+15., z+15., obj, initial+error, initial)
    a,b,d = ids[:3]
    assert terms["spin_capture"][a] > terms["spin_capture"][b] > terms["spin_capture"][d]
    assert terms["spin_height"][a] < terms["spin_height"][b] < terms["spin_height"][d]
    assert not terms["spin_height_hold"][~c.spin].any()
    assert (terms["track_ang_vel_z"][~c.spin] == 1.).all()


def test_high_jump_stage_and_bilateral_apex():
    from wheeled_tasks.wheelbipe_port.mixed_curriculum import JumpObserver
    from wheeled_tasks.wheelbipe_port.scenario_evaluation import scenario_grid
    from test_wheelbipe_jump_v8 import tick

    s = schedule()
    ids = torch.arange(len(s.role))
    o = JumpObserver(s, .005, torch.full_like(s.height, 23.))
    seq = o.sequence
    s.reset(ids, 14999)
    assert not s.high_jump.any()
    for update, apex, clearance in [(15000, .62, .30), (18000, .6625, .35), (21000, .705, .40)]:
        s.reset(ids, update)
        o.reset(ids)
        high = s.high_jump
        assert high.any() and not high[~s.mask("jump")].any()
        assert torch.allclose(s.apex[high], torch.full_like(s.apex[high], apex))
        assert torch.allclose(seq.course.clear_target[high], torch.full_like(s.apex[high], clearance))
    physics = tick(s, o)
    o.flown[high] = True
    o.apex_seen[high] = True
    empty = torch.zeros_like(high)
    legs = s.height.new_full((len(ids), 2), .2)
    for pair in ([.43, .39], [.40, .45]):
        seq.after_observe(o, empty, empty, legs, torch.tensor(pair).expand_as(legs), physics)
    assert (seq.values["apex_clearance"][high] == .39).all()
    assert (seq.values["max_wheel_clearance"][high] == .40).all()
    seq.record_outcomes(o, high, empty)
    assert seq.metrics()["JumpSequence/jump/high_40cm_fraction"] == 0.
    grid = scenario_grid("jump_retention", tasks=s.tasks, high_apex=.705)
    assert sum(cell.get("apex") == .705 for cell in grid) == 5
    assert specification(REAL2SIM_V33_PROFILE, 12500)["high_jump"]["ramp"] == [7500,10500]
