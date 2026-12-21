"""Measured push, bilateral contraction and ordered landing credit."""
import pytest
import torch

from wheeled_tasks.wheelbipe_port.mixed_curriculum import validate
from wheeled_tasks.wheelbipe_port.training_profile import (
    REAL2SIM_V31_PROFILE, REAL2SIM_V32_PROFILE, configure_profile, specification,
)
from test_wheelbipe_active_jump_v29 import setup
from test_wheelbipe_foundation_profile import fake_cfg
from test_wheelbipe_jump_v8 import tick


def test_profile_and_lane_isolation():
    old, new = (specification(name) for name in (REAL2SIM_V31_PROFILE, REAL2SIM_V32_PROFILE))
    validate(new)
    for key in old.keys() - {"schema", "status", "base_profile", "changes", "jump", "real2sim"}:
        assert old[key] == new[key], key
    cfg = fake_cfg()
    configure_profile(cfg, REAL2SIM_V32_PROFILE)
    assert cfg.observation_space == 175
    assert specification(REAL2SIM_V32_PROFILE, 12500)["jump"]["active_sequence"]["stages"][-1]["update"] == 9000
    new["jump"]["active_sequence"]["stages"][1]["hold_share"] = 1.1
    with pytest.raises(ValueError):
        validate(new)


@pytest.mark.parametrize("case", ["coasting", "passive", "underweight", "interrupted", "late"])
def test_reject_unearned_gain(case):
    s, o, lane = setup(0, REAL2SIM_V32_PROFILE)
    for i in range(10):
        age = s.delay + (.46 if case == "late" else .19) + i * .005
        force = 190. if case == "underweight" else 600.
        if case == "interrupted" and i % 5 == 4:
            force = 0.
        tick(s, o, age=age, clear=0., force=force, vz=.9 if case == "coasting" else .1*i,
             motor=0. if case == "passive" else 30., speed=5.)
    v = o.sequence.values
    assert not v["interval_push_payment"][lane].any()
    assert not v["last_support"][lane].any()


def launch():
    s, o, lane = setup(15000, REAL2SIM_V32_PROFILE)
    v = o.sequence.values
    for i in range(14):
        tick(s, o, age=s.delay+.18+i*.005, clear=0., force=700., vz=.1*i, motor=30., speed=6.)
    assert (v["interval_push_payment"][lane] > 0.).all()
    assert torch.allclose(v["earned_speed"][lane], torch.full_like(v["earned_speed"][lane], 1.3))
    o.begin_interval()
    tick(s, o, age=s.delay+.25, clear=0., force=190., vz=1.28, motor=20., speed=4.)
    assert not v["interval_push_payment"][lane].any()
    for i in range(8):
        tick(s, o, age=s.delay+.26+i*.005, vz=1.2)
    assert o.flown[lane].all()
    assert torch.allclose(v["interval_release_bonus"][lane]*.65, v["held_release"][lane]*.35)
    o.begin_interval()
    return s, o, lane, v


@pytest.mark.parametrize("case", ["straight", "one_leg", "break", "late", "good"])
def test_apex_credit_requires_continuous_bilateral_hold(case):
    s, o, lane, v = launch()
    for i in range(18):
        length = .24
        if case == "one_leg":
            length = [.24, .38]
        if case == "straight" or (case == "break" and i == 9) or (case == "late" and i <= 8):
            length = .38
        tick(s, o, vz=.6 if i < 8 else -.1, length=length, com_z=.62, clear=.3)
    assert (v["hold_ready"][lane] == (case == "good")).all()
    assert torch.allclose(v["interval_release_bonus"][lane], v["held_release"][lane]*(case == "good"))
    if case in ("straight", "one_leg", "late"):
        assert (v["interval_milestones"][lane] < 0.).all()
    o.sequence.record_outcomes(o, lane, torch.zeros_like(lane))
    logs = o.sequence.metrics()
    assert logs["JumpSequence/jump/request_work_mean_J"] > 0.
    assert logs["JumpSequence/jump/request_peak_mean_bw"] > 3.
    o.reset(lane.nonzero().flatten())
    assert not v["held_release"][lane].any()
    assert not v["velocity_known"][lane].any()


@pytest.mark.parametrize("case", ["contact_only", "rebound", "fast", "good"])
def test_deployment_and_braking(case):
    s, o, lane, v = launch()
    for i in range(18):
        tick(s, o, vz=.6 if i < 8 else -.1, length=.24, com_z=.62, clear=.23)
    assert v["deploy"][lane].all()
    assert not o.extension_started[lane].any()
    tick(s, o, vz=-1., length=.24 if case == "contact_only" else .34)
    o.begin_interval()
    tick(s, o, vz=-1., length=.36, clear=0., force=500.)
    assert (v["lesson_extended"][lane] == (case != "contact_only")).all()
    o.begin_interval()
    for i in range(31):
        bounce = case == "rebound" and i in (5, 6, 7)
        tick(s, o, vz=-.4, length=.32, clear=.1 if bounce else 0., force=0. if bounce else 300.)
    assert not v["interval_milestones"][lane].any()
    tick(s, o, vz=-1.6 if case == "fast" else 0., length=.32, clear=0., force=300.)
    amount = v["interval_milestones"][lane]
    if case == "good":
        assert torch.allclose(amount, torch.full_like(amount, 1.2))
    elif case == "fast":
        assert ((amount > 0.) & (amount < .1)).all()
    else:
        assert not amount.any()
    o.begin_interval()
    tick(s, o, vz=0., length=.32, clear=0., force=300.)
    assert not v["interval_milestones"][lane].any()


def test_motor_work_after_passive_acceleration_cannot_unlock_speed():
    s, o, lane = setup(0, REAL2SIM_V32_PROFILE)
    for i in range(15):
        tick(s, o, age=s.delay+.18+i*.005, clear=0., force=650.,
             vz=min(.1*i, .7), motor=0. if i <= 7 else 30., speed=5.)
    v = o.sequence.values
    assert (v["push_work"][lane] > 0.).all()
    assert not v["earned_speed"][lane].any()
    assert not v["interval_push_payment"][lane].any()


def test_early_deployment_does_not_relax_formal_extension():
    s, o, lane, v = launch()
    for i in range(18):
        tick(s, o, vz=.6 if i < 8 else -.1, length=.24, com_z=.62, clear=.23)
    tick(s, o, vz=-.2, clear=.22, length=.34)
    assert v["lesson_extended"][lane].all()
    tick(s, o, vz=-1.2, clear=.11, length=.34)
    assert o.extension_started[lane].all()
    tick(s, o, vz=-1., length=.36, clear=0., force=500.)
    assert not v["extended"][lane].any()


def test_low_ballistic_rise_discount_and_peak_lock():
    s, o, lane = setup(0, REAL2SIM_V32_PROFILE)
    for i in range(9):
        tick(s, o, age=s.delay+.18+i*.005, clear=0., force=700., vz=.09*i, motor=30., speed=6.)
    amount = o.sequence.values["interval_push_payment"][lane]
    assert ((amount > .2) & (amount < .3)).all()
    o.begin_interval()
    for i in range(9):
        tick(s, o, age=s.delay+.23+i*.005, clear=0., force=700., vz=.09*i, motor=30., speed=6.)
    assert not o.sequence.values["interval_push_payment"][lane].any()
