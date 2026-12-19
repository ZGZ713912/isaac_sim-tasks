"""Counterexamples for the measured V29 launch and height curriculum."""
import pytest
import torch

from test_wheelbipe_active_jump_v29 import setup, touch
from test_wheelbipe_jump_v8 import tick, rewards
from wheeled_tasks.wheelbipe_port.launch import pitch_momentum


def test_momentum_is_frame_and_translation_invariant_with_spin_and_orbit():
    mass = torch.ones(1, 2)
    rotation = torch.eye(3).repeat(1, 2, 1, 1)
    # First body's local X (inertia 3) points along world Y.
    rotation[0, 0] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    inertia = torch.eye(3).repeat(1, 2, 1, 1)
    inertia[0, 0, 0, 0] = 3.
    pos = torch.tensor([[[-1., 0., 0.], [1., 0., 0.]]])
    vel = torch.tensor([[[0., 0., -1.], [0., 0., 1.]]])
    omega = torch.tensor([[[0., -2., 0.], [0., 0., 0.]]])
    axis = torch.tensor([[0., 1., 0.]])
    # Nose up: 2 orbital + 6 spin. Rotate the entire experiment about Z.
    for r in (torch.eye(3), rotation[0, 0]):
        h = pitch_momentum(mass, inertia, pos @ r.T + 34., vel @ r.T + 8.,
                           omega @ r.T, r @ rotation, axis @ r.T)
        torch.testing.assert_close(h, torch.tensor([8.]))


def jump(momentum=0., rate=0., apex=.70, height=.66, clear=.36, leg=.20):
    s, o, lane = setup()
    s.apex[lane] = .62
    o.begin_interval()
    tick(s, o, clear=0., force=300., vz=2.)
    tick(s, o, com_z=.42, vz=2., momentum=momentum, pitch_rate=rate)
    for _ in range(7):
        tick(s, o, com_z=.47)
    launch = rewards(s, o)
    paid = sum(launch[k][lane].mean() for k in ("jump_push_velocity", "jump_release_energy")) * .02
    o.begin_interval()
    for _ in range(9):
        tick(s, o, length=leg, com_z=.54, height=.54)
    tick(s, o, vz=0., length=leg, height=height, com_z=apex, clear=clear)
    for _ in range(9):
        tick(s, o, vz=-.5, length=leg, clear=.08, height=.52)
    tick(s, o, vz=-1., length=.34, clear=.04, height=.49)
    for _ in range(54):
        touch(s, o, .34 if _ == 0 else .30)
    high = rewards(s, o)["jump_high_clearance"] * .02
    return s, o, lane, paid, high


@pytest.mark.parametrize("momentum,rate", [(.38, 0.), (-.38, 0.), (0., 1.2), (0., -1.2)])
def test_high_spin_at_level_release_cannot_be_redeemed_by_later_stillness(momentum, rate):
    _, o, lane, paid, high = jump(momentum, rate)
    _, clean, _, full, good = jump()
    assert clean.succeeded[lane].all() and not o.succeeded[lane].any()
    assert 0. < paid < full
    assert (high[lane] < good[lane]).all()
    assert not high[~lane].any()
    torch.testing.assert_close(good[lane], torch.full_like(good[lane], 1.5))


def test_no_bonus_from_straight_clearance_ground_rebound_or_repeated_squats():
    _, o, lane, _, high = jump(leg=.38)
    assert not high.any() and not o.succeeded[lane].any()
    s, o, lane, _, high = jump(apex=.47, clear=.50, height=.55)
    assert not high.any() and not o.succeeded[lane].any()
    s, o, lane, _, high = jump(clear=.10)
    assert (high[lane] < .5).all() and not o.sequence.values["height_reached"][lane].any()
    o.begin_interval()
    for _ in range(5):
        touch(s, o, .22)
        touch(s, o, .35)
    assert not rewards(s, o)["jump_high_clearance"].any()


def test_stale_push_and_contactless_launch_never_unlock_release_payment():
    s, o, lane = setup()
    tick(s, o, age=s.delay+.3, clear=0., force=300., vz=1.)
    assert o.sequence.push[lane].all()
    o.begin_interval()
    for _ in range(10):
        tick(s, o, age=s.delay+.5, vz=2., clear=.15)
    assert not o.flown[lane].any()
    assert not rewards(s, o)["jump_release_energy"].any()


def test_late_handover_cannot_start_or_finish_a_jump():
    s, o, lane = setup()
    s.handover_active[lane] = True
    age = s.delay+s.handover_duration+.01
    for _ in range(2):
        o.begin_interval()
        tick(s, o, age=age, clear=0., force=300.)
        assert o.failed[lane].all()
        assert (o.timeout_event[lane] == (_ == 0)).all()
        assert not o.sequence.push[lane].any()
        assert not o.succeeded[lane].any()


def test_airborne_height_required_and_later_standing_cannot_replace_it():
    s, o, lane, _, _ = jump(height=.55)
    assert not o.succeeded[lane].any()
    tick(s, o, vz=0., clear=0., height=.70, force=230.)
    assert (o.peak_height[lane] < .6).all()


def test_high_goals_and_pitch_state_are_reset_per_lane():
    s, o, lane, _, _ = jump()
    v = o.sequence.values
    assert v["height_reached"][lane].all() and v["height_paid"][lane].all()
    ids = lane.nonzero().flatten()[::2]
    s.reset(ids, 0)
    o.reset(ids)
    for signal in v.values():
        assert not signal[ids].any()
    assert (o.sequence.course.rise_target[ids] == .08).all()
    assert (o.sequence.course.clear_target[ids] == .12).all()
    assert (o.sequence.course.clear_target[lane] == .35).any()
    assert s.spec["jump"]["apex_final_m"] == [.49, .62]


def test_brief_prelaunch_speed_spike_has_bounded_credit():
    s, o, lane = setup()
    o.begin_interval()
    for k in range(12):
        tick(s, o, vz=3. if k % 2 else 0., force=300., clear=0.)
    terms = rewards(s, o)
    assert (terms["jump_push_velocity"][lane]*.02 <= 6.*.25*.2).all()
    assert not terms["jump_release_energy"].any()
    assert not terms["jump_high_clearance"].any()
    assert not o.flown[lane].any()


def test_early_push_ends_crouch_without_affecting_non_jump_lanes():
    s, o, lane = setup()
    age = s.delay + .30
    tick(s, o, age=age, clear=0., force=300., vz=1.)
    wheel = torch.zeros(len(lane), 2, 3)
    terms = o.reward_terms(age, s.reference(age)["height"], torch.ones_like(age), wheel, .02)
    assert not terms["jump_height"][lane].any()
    assert not terms["jump_high_clearance"][~lane].any()
