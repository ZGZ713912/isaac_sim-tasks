"""Wheel-side electrical projection and changing RMCS budgets, without Isaac."""
import pytest
import torch

from wheeled_tasks.wheelbipe_port.mixed_curriculum import reward_names, validate
from wheeled_tasks.wheelbipe_port.training_profile import specification
from wheeled_tasks.wheelbipe_port.wheel_power import WheelPower, constrain


@pytest.fixture
def spec():
    return specification("foundation-jump-v37", 25000)


def test_contract(spec):
    validate(spec)
    assert "wheel_power_excess" in reward_names(spec)
    assert "wheel_power" not in specification("foundation-jump-v36")
    assert spec["wheel_power"]["referee_w"] == [45., 100.]
    for key, invalid in (("budget_fraction", 1.1), ("torque_loss", float("nan")),
                         ("penalty_weight", 0.), ("hard_ramp_fraction", [.9, .8]),
                         ("referee_w", [60., 30.]), ("boost_probability", -1.)):
        with pytest.raises(ValueError):
            validate(spec | {"wheel_power": spec["wheel_power"] | {key: invalid}})


def test_projection(spec):
    cfg = spec["wheel_power"]
    rng = torch.Generator().manual_seed(123)
    t = torch.rand(20000, 2, generator=rng)*9.-4.5
    w = torch.rand(t.shape, generator=rng)*180.-90.
    limit = torch.rand(len(t), generator=rng)*195.
    out, requested, power, floor, scale = constrain(t, w, limit, cfg, 1.)
    recomputed = (cfg["idle_power"] + cfg["speed_loss"]*w.square().sum(1)
                  + (cfg["torque_loss"]*out.square() + cfg["mechanical_factor"]*out*w).clamp_min(0.).sum(1))
    target = torch.maximum(floor, torch.minimum(requested, limit*cfg["budget_fraction"]))
    torch.testing.assert_close(power, recomputed)
    torch.testing.assert_close(power, target)
    assert ((0. <= scale) & (scale <= 1.)).all()
    assert (out.abs() <= t.abs()).all()
    assert (out[floor >= limit] == 0.).all()
    torch.testing.assert_close(out[:, 0]*t[:, 1], out[:, 1]*t[:, 0])


def test_stall_braking_and_invalid_budget(spec):
    cfg = spec["wheel_power"]
    t = torch.full((6, 2), 4.5)
    speed = torch.tensor([[0., 0.], [25., -25.], [-25., -25.], [0., 0.], [0., 0.], [0., 0.]])
    limit = torch.tensor([60., 60., 60., 0., float("nan"), float("inf")])
    out, requested, _, _, _ = constrain(t, speed, limit, cfg, 1.)
    assert 0. < out[0, 0] < 4.5
    assert requested[1] - requested[2] == pytest.approx(
        cfg["mechanical_factor"]*112.5 + cfg["torque_loss"]*4.5**2)
    torch.testing.assert_close(out[2], t[2])
    assert (out[3:] == 0.).all()


def test_ramp_and_delayed_effort(spec):
    power = WheelPower(spec, 2, "cpu", .005)
    power.referee.fill_(45.)
    t = torch.full((2, 2), 4.5)
    speed = torch.full_like(t, 20.)
    for update, expected in ((0, 0.), (18000, 0.), (19500, .5), (21000, 1.)):
        power.begin_interval(update, training=True)
        action = power.command(t, speed)
        assert power.strength == expected
        assert (power.cost > 0.).all()
        if not expected:
            torch.testing.assert_close(action, t)
        else:
            assert (action < t).all()
        power.delivered(t, speed)
    assert power.peak_controllable == 0.
    power.begin_interval(0, training=False)
    assert power.strength == 1.
    for _ in range(4):
        power.command(t*0., speed)
        power.delivered(t, speed)
    assert power.samples == 4 and power.peak_excess == 0.
    assert power.logs()["Port/wheel_power/limited_fraction"] == 1.


def test_shift_voltage_change_buffer_and_partial_reset(spec):
    spec["wheel_power"].update(boost_probability=1., boost_start_s=[0., 0.],
        boost_duration_s=[.1, .1], boost_voltage_v=[12.125, 12.125], change_s=[.1, .1])
    power = WheelPower(spec, 2, "cpu", .005)
    power.referee[:] = torch.tensor([55., 45.])
    power.buffer[1] = 15.
    t = torch.full((2, 2), 4.5)
    speed = torch.full_like(t, 20.)
    before = power.command(t, speed)
    torch.testing.assert_close(power.limit, torch.tensor([90., 45.]))
    power.delivered(before, speed)
    assert power.buffer[0] < 30. and power.buffer[1] > 15.
    power.age.fill_(.2)
    after = power.command(t, speed)
    assert (after < before).all()
    assert power.limit.max() <= 60.
    power.delivered(before, speed)
    assert power.peak_excess == 0.
    power.reset(torch.tensor([0]))
    assert power.age[0] == 0. and power.buffer[0] == 30.
    assert power.age[1] > .2 and power.buffer[1] < 30.


def test_empty_buffer_keeps_soft_exploration_but_blocks_hard_drive(spec):
    power = WheelPower(spec, 1, "cpu", .005)
    torque = torch.ones(1, 2)
    for update, factor in ((0, 1.), (19500, .5), (21000, 0.)):
        power.begin_interval(update, training=True)
        power.buffer.zero_()
        out = power.command(torque, torque)
        torch.testing.assert_close(out, torque * factor)
        assert power.cost[0] > 0.


def test_one_braking_wheel_cannot_subsidize_the_other(spec):
    cfg = spec["wheel_power"]
    speed = torch.tensor([[30., 30.], [30., 30.]])
    torque = torch.tensor([[4., 0.], [4., -4.]])
    result, request, power, _, scale = constrain(torque, speed, torch.full((2,), 65.), cfg, 1.)
    assert request[0] == request[1]
    assert 0. < scale[0] == scale[1] < 1.
    assert result[1, 0] == -result[1, 1]
    torch.testing.assert_close(power, torch.full((2,), 65.*cfg["budget_fraction"]))
