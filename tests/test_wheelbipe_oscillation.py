"""V11 frequency, controller-boundary and task-gating regressions."""
import cmath
import math

import pytest
import torch

from helpers import fake_cfg
from wheeled_tasks.wheelbipe_port.mixed_curriculum import TaskSchedule, reward_names
from wheeled_tasks.wheelbipe_port.oscillation import (
    FLAT_TASKS, REWARD_NAMES, OscillationObjectives, added_wheel_saturation,
    band_coefficients, oscillation_statistics, validate_oscillation,
)
from wheeled_tasks.wheelbipe_port.training_profile import configure_profile, specification


def objective(lanes):
    settings = specification("v37_baseline")["oscillation"]
    return OscillationObjectives(settings, torch.tensor(lanes, dtype=torch.bool), .005, .02, .5, 4.5)


def observe(observer, *, command=None, height=None, force=None, target=None, request=None, joints=None):
    count = len(observer.flat_lanes)
    command = torch.zeros(count, 3) if command is None else command
    height = torch.full((count,), .305) if height is None else height
    force = torch.full((count, 2), 50.) if force is None else force
    target = torch.zeros(count, 2) if target is None else target
    request = target*.5 if request is None else request
    joints = torch.zeros(count, 4) if joints is None else joints
    observer.begin_interval(command, height)
    for _ in range(4):
        observer.observe(joints, target, request, force, torch.ones(count, dtype=torch.bool))


def test_v11_enables_frequency_and_wheel_target_costs_without_reweighting_motion_or_jump():
    cfg = fake_cfg()
    configure_profile(cfg, "v37_baseline")
    spec = cfg.port_mixed_spec
    weights = spec["oscillation"]["reward_weights"]
    assert {name: cfg.rewards[name] for name in REWARD_NAMES} == weights
    assert set(REWARD_NAMES) <= set(reward_names(spec))
    assert cfg.rewards["motion_tracking"] == 2.
    assert cfg.rewards["step_down_leg_reach"] == spec["terrain_reward_weights"]["step_down_leg_reach"]
    assert (cfg.port_leg_kp, cfg.port_leg_kd, cfg.observation_space) == ((40.0, 45.0), (1.8, 1.8), 175)

    schedule = TaskSchedule(96, "cpu", 214, spec)
    lanes = torch.stack([schedule.mask(task) for task in FLAT_TASKS]).any(0)
    for task in (t for t in ("jump", "airborne", "slope", "step_down", "bump", "balls") if t in spec["tasks"]):
        assert schedule.mask(task).any()
        assert not (lanes & schedule.mask(task)).any()

    invalid = dict(spec["oscillation"], band_hz=[14, 105])
    with pytest.raises(ValueError, match="Nyquist"):
        validate_oscillation(invalid)


def test_band_response_and_physics_tick_measurement():
    b, a1, a2 = band_coefficients(6., 14., .005)

    def gain(frequency):
        z = cmath.exp(-2j*math.pi*frequency*.005)
        return abs(b*(1.-z*z)/(1.+a1*z+a2*z*z))

    assert gain(.25) < .025
    assert gain(6.) == pytest.approx(2.**-.5)
    assert gain(14.) == pytest.approx(2.**-.5)
    assert gain(10.) > .97

    observer = objective([True]*4)
    command, height = torch.zeros(4, 3), torch.full((4,), .305)
    wheels, force, enabled = torch.zeros(4, 2), torch.full((4, 2), 50.), torch.ones(4, dtype=torch.bool)
    frequencies = torch.tensor([.25, 10., 10., 0.])
    signs = torch.tensor([[1., 1., 1., 1.], [1., 1., 1., 1.], [1., -1., 1., -1.], [1., 1., 1., 1.]])
    pooled = torch.zeros_like(observer.interval_sums)
    for tick in range(100):
        observer.begin_interval(command, height)
        for offset in range(4):
            t = (4*tick+offset)*.005
            legs = (torch.sin((2*math.pi*t)*frequencies)[:, None]+2.)*signs
            observer.observe(legs, wheels, wheels, force, enabled)
        if tick >= 50:
            pooled += observer.interval_sums
    rms = oscillation_statistics(pooled)["leg_common_band_rms_rad_s"]
    assert rms[0] < .03
    lo, hi = specification("v37_baseline")["oscillation"]["band_hz"]
    b_obs, a1_obs, a2_obs = band_coefficients(lo, hi, .005)
    z10 = cmath.exp(-2j*math.pi*10.*.005)
    gain10 = abs(b_obs*(1.-z10*z10)/(1.+a1_obs*z10+a2_obs*z10*z10))
    assert float(rms[1]) == pytest.approx(gain10/math.sqrt(2), abs=.001)
    assert rms[2] == 0.
    assert rms[3] == pytest.approx(0., abs=1e-6)


def test_wheel_cost_pays_only_new_over_cap_request_in_its_direction():
    cap = 4.5
    old = torch.tensor([1., 8., 9., -9., 12., 4.])
    new = torch.tensor([4., 9., 6., 9., 12., -100.])
    torch.testing.assert_close(added_wheel_saturation(new, old, cap),
        torch.tensor([0., 1./cap, 0., 1., 0., 1.]))

    observer = objective([True])
    for _ in range(16):
        observe(observer)
    observer.begin_interval(torch.zeros(1, 3), torch.tensor([.305]))
    target, force, legs = torch.full((1, 2), -18.), torch.full((1, 2), 40.), torch.zeros(1, 4)
    observer.observe(legs, target, target*.5, force, torch.tensor([True]))
    # Feedback catches up on the remaining PD steps, while the policy target
    # stays fixed. The action-update comparison must still be counted once.
    for _ in range(3):
        observer.observe(legs, target, target*0., force, torch.tensor([True]))
    assert observer.reward_terms()["wheel_target_saturation"].item() == 1.
    stats = oscillation_statistics(observer.interval_sums[0])
    assert stats["eligible_physics_samples"].item() == 4.
    assert stats["eligible_policy_updates"].item() == 1.
    assert stats["wheel_near_cap_fraction"].item() == .25
    assert stats["large_wheel_step_fraction"].item() == 1.
    assert stats["new_target_saturation_fraction"].item() == 1.


def test_transient_support_and_per_lane_reset_do_not_pay_false_costs():
    observer = objective([True, True, False])
    support = torch.tensor([[50., 50.], [50., 0.], [50., 50.]])
    for _ in range(16):
        observe(observer, force=support)
    assert observer.interval_sums[:, 0].tolist() == [4., 0., 0.]
    # A single lost wheel after first support does not erase valid coverage.
    observe(observer, force=torch.zeros_like(support), target=torch.full((3, 2), 18.))
    assert observer.interval_sums[:, 0].tolist() == [4., 0., 0.]
    assert observer.reward_terms()["wheel_target_saturation"].tolist() == [1., 0., 0.]

    command = torch.zeros(3, 3)
    command[0, 0] = -.6  # Preserve fast braking/reversal after a command change.
    observe(observer, command=command, target=torch.full((3, 2), -18.))
    assert not observer.interval_sums.any()
    assert not any(value.any() for value in observer.reward_terms().values())

    observer.reset(torch.tensor([1]))
    for _ in range(16):
        observe(observer, command=command, target=torch.full((3, 2), 18.))
    assert observer.interval_sums[:, 0].tolist() == [4., 4., 0.]
    observer.reset(torch.tensor([0]))
    observe(observer, command=command, target=torch.full((3, 2), -18.))
    assert observer.interval_sums[:, 0].tolist() == [0., 4., 0.]
    assert observer.reward_terms()["wheel_target_saturation"].tolist() == [0., 1., 0.]


def test_tensorboard_metrics_pool_energy_and_exclude_invalid_lanes():
    observer = objective([True]*3)
    observer.interval_sums[:] = torch.tensor([
        [2., 2., 8., 1., 1., 1., .5],
        [4., 36., 16., 1., 2., 0., 0.],
        [4., 400., 16., 1., 1., 0., 0.],
    ])
    observer.record(torch.tensor([True, True, False]), torch.tensor([True, False, True]))
    logs = observer.take_metrics()
    assert logs["Port/oscillation/all/eligible_physics_samples"] == 6.
    assert logs["Port/oscillation/all/leg_common_band_rms_rad_s"] == pytest.approx(math.sqrt(38./6.))
    assert logs["Port/oscillation/all/large_wheel_step_fraction"] == pytest.approx(1./3.)
    assert logs["Port/oscillation/stand/leg_common_band_rms_rad_s"] == 1.
    assert logs["Port/oscillation/stand/new_target_saturation_fraction"] == .5
    assert not any(value.any() for value in observer.take_metrics().values())
