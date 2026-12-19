"""Regression checks for pre-flight acquisition and independent physical counters."""
import math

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
    assert new["spin_curriculum"] == dict(old["spin_curriculum"], start_rad_s=math.pi)
    for key in ("real2sim", "control", "phases", "tasks"):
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


@pytest.mark.parametrize("budget", [25000, 12500])
@pytest.mark.parametrize("draw,fraction", [(0., .4), (1., 1.)])
def test_linear_spin_command_bounds_across_motion_phases(budget, draw, fraction):
    from wheeled_tasks.wheelbipe_port.mixed_curriculum import TaskSchedule
    from wheeled_tasks.wheelbipe_port.training_profile import phase_for_update

    spec = specification(REAL2SIM_V31_PROFILE, budget)
    s = TaskSchedule(100, "cpu", 107, spec)
    start, end = spec["spin_curriculum"]["ramp"]
    assert (start, end) == (7000 * budget // 25000, 19000 * budget // 25000)
    s.random = lambda n: torch.full((n,), draw)
    for u in [0, start-1, start, end, end+1, *(
            phase["start_update"] + delta for phase in spec["phases"]
            if start < phase["start_update"] < end for delta in (-1, 0, 1))]:
        phase = dict(phase_for_update(u, spec), completed_update=u)
        s.reset(torch.arange(100), u)
        s.next_sample.zero_()
        cmd, _ = s.update_commands(torch.zeros(100), phase)
        actual = cmd[s.mask("spin"), 2] * (30 / math.pi)
        limit = (phase["yaw_max_rad_s"] * 30 / math.pi if u < start
                 else min(150., 30. + 120. * (u-start) / (end-start)))
        assert actual.min() < 0 < actual.max()
        torch.testing.assert_close(actual.abs(), torch.full_like(actual, fraction * limit))
