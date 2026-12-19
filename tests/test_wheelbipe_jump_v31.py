"""Regression checks for pre-flight acquisition and independent physical counters."""
import pytest
import torch

from wheeled_tasks.wheelbipe_port.training_profile import (
    REAL2SIM_V30_PROFILE, REAL2SIM_V31_PROFILE, configure_profile, specification,
)
from test_wheelbipe_active_jump_v29 import setup
from test_wheelbipe_foundation_profile import fake_cfg
from test_wheelbipe_jump_v8 import rewards, tick


def test_v31_inherits_plant_spin_and_checks():
    cfg = fake_cfg()
    configure_profile(cfg, REAL2SIM_V31_PROFILE, course_updates=25000)
    assert cfg.observation_space == 175
    old, new = (specification(name) for name in (REAL2SIM_V30_PROFILE, REAL2SIM_V31_PROFILE))
    for key in ("real2sim", "spin_curriculum", "control", "phases", "tasks"):
        assert old[key] == new[key]
    for key in ("launch", "v30_guards"):
        assert old["jump"]["active_sequence"][key] == new["jump"]["active_sequence"][key]
    assert specification(REAL2SIM_V31_PROFILE, 12500)["jump"]["active_sequence"]["stages"][3]["update"] == 5750


@pytest.mark.parametrize("update,ratio", [(0, .175), (7000, .1375), (9500, .10)])
def test_acquisition_restores_supported_gain_only_once(update, ratio):
    paid = []
    for name in (REAL2SIM_V30_PROFILE, REAL2SIM_V31_PROFILE):
        s, o, lane = setup(update, name)
        o.begin_interval()
        tick(s, o, clear=0., force=300., vz=1.)
        paid.append(rewards(s, o)["jump_push_velocity"][lane].mean().item() * .02)
        o.begin_interval()
        tick(s, o, clear=0., force=300., vz=1.)
        assert not rewards(s, o)["jump_push_velocity"][lane].any()
    assert paid[1] == pytest.approx(6 * (1 - torch.exp(torch.tensor(-.25)).item()))
    assert paid[0] == pytest.approx(ratio * paid[1])


@pytest.mark.parametrize("ticks,accepted", [(1, False), (6, True)])
def test_physical_air_is_logged_even_when_support_rejected(ticks, accepted):
    s, o, lane = setup(18000, REAL2SIM_V31_PROFILE)
    for _ in range(ticks):
        tick(s, o, clear=0., force=300.)
    for _ in range(8):
        tick(s, o)
    assert (o.flown[lane] == accepted).all()
    o.sequence.record_outcomes(o, lane, torch.zeros_like(lane))
    logs = o.sequence.metrics()
    for key in ("air_candidate", "sustained_air", "flown"):
        expected = 0 if key == "flown" and not accepted else lane.sum()
        assert logs[f"JumpSequence/jump/{key}_episodes_total"] == expected
