import json
import math
from pathlib import Path

import torch

from wheeled_tasks.wheelbipe_port.body_ringing import BodyRingingObjectives


def test_frequency_and_support_phase_measurements():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root/"contracts/wheelbipe_oscillation_recovery_v1.json").read_text())["body_ringing"]
    term = BodyRingingObjectives(config, 5, .005, .02, "cpu")
    command = torch.zeros((5, 3))
    height = torch.full((5,), .305)
    force = torch.full((5, 2), 20.)
    ready = torch.tensor([True, True, True, False, True])
    force[4] = 0.
    for tick in range(800):
        if tick % 4 == 0:
            term.begin_interval(command, height)
        rates = torch.tensor([math.sin(math.tau*frequency*tick*.005)
                              for frequency in (7., 11., 1., 7., 7.)])
        term.observe(torch.stack((.5*rates, .03*rates, rates), dim=-1), force, ready)
        if tick % 4 == 3:
            term.record(torch.tensor([True, False, False, False, False]))
    cost = term.reward_terms()["chassis_pitch_ringing"]
    assert cost[:2].min() > .15
    assert cost[2] < .03
    assert torch.count_nonzero(cost[3:]) == 0
    stats = term.take_metrics()
    assert stats["BodyRinging/eligible_feedback_samples"] == 800-term.support_grace+1
    assert stats["BodyRinging/5.5-9Hz/pitch_rad_s_rms"] > 1.5*stats["BodyRinging/9-14Hz/pitch_rad_s_rms"]
    assert term.take_metrics()["BodyRinging/eligible_feedback_samples"] == 0


def test_step_discounts_first_frames_and_support_survives_single_dropout():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root/"contracts/wheelbipe_oscillation_recovery_v1.json").read_text())["body_ringing"]
    term = BodyRingingObjectives(config, 2, .005, .02, "cpu")
    cmd = torch.zeros((2, 3))
    h = torch.full((2,), .305)
    force = torch.full((2, 2), 20.)
    valid = torch.ones(2, dtype=torch.bool)
    for _ in range(25):
        term.begin_interval(cmd, h)
        for _ in range(4):
            term.observe(torch.zeros((2, 3)), force, valid)
    cmd[0, 0] = .8
    term.begin_interval(cmd, h)
    force[0, 0] = 0.
    term.observe(torch.ones((2, 3)), force, valid)
    cost = term.reward_terms()["chassis_pitch_ringing"]
    torch.testing.assert_close(cost[0], config["transition_scale"]*cost[1])
    assert (term.samples == 1).all()
    term.reset(torch.tensor([0]))
    term.begin_interval(cmd, h)
    force[0, 0] = 20.
    term.observe(torch.full((2, 3), 2.), force, valid)
    assert term.samples.tolist() == [0, 1]


def test_repeated_asymmetric_support_does_not_hide_ringing():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root/"contracts/wheelbipe_oscillation_recovery_v1.json").read_text())["body_ringing"]
    term = BodyRingingObjectives(config, 2, .005, .02, "cpu")
    cmd = torch.zeros((2, 3))
    h = torch.full((2,), .305)
    ready = torch.ones(2, dtype=torch.bool)
    force = torch.tensor([[20., 20.], [20., 0.]])
    rate = torch.ones((2, 3))
    term.begin_interval(cmd, h)
    term.observe(rate, force, ready)
    for tick in range(term.support_grace+5):
        force[0] = force.new_tensor([20., 0.] if tick%2 else [0., 20.])
        term.observe(rate, force, ready)
    assert term.samples.tolist() == [7, 0]
    term.begin_interval(cmd, h)
    term.observe(rate, force, torch.zeros_like(ready))
    for _ in range(term.support_grace+5):
        term.observe(rate, force, ready)
    assert term.samples.tolist() == [0, 0]
