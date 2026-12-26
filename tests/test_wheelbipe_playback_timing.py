"""V32 CPU playback uses the same timing components as the learner."""
import numpy as np
import pytest
import torch

from wheeled_tasks.wheelbipe_port import real2sim
from wheeled_tasks.wheelbipe_port.playback_timing import PlaybackTiming, playback_spec


def test_playback_contract_guards():
    spec = playback_spec()
    with pytest.raises(ValueError):
        PlaybackTiming(spec, .001)
    spec["wheel_response"]["apply_aggregate_delay"] = True
    with pytest.raises(ValueError):
        PlaybackTiming(spec, .005)


def test_playback_order_fractional_delay_and_reset():
    spec = playback_spec()
    sim = PlaybackTiming(spec, .005)
    args = (spec, 1, "cpu", .005, 0.)
    legs = real2sim.LegFeedbackTiming(*args)
    wheels = real2sim.WheelGroundDynamics(*args)
    queue = real2sim.PolicyActionDelay(*args)
    for cycle in (1., -1.):
        sim.reset()
        for component in (legs, wheels, queue):
            component.reset(torch.arange(1))
        for k in range(20):
            u = torch.arange(1, 7, dtype=torch.float32)[None] * (.1 * cycle * (1 + k % 4))
            q, v = u[:, :4] / 10, -u
            obs, vel, pd, speed, *_ = sim.sense(
                (u / 10)[0].numpy(), v[0].numpy(), [1, 0, 0, 0], [0]*3, [0]*3, [0, 0, -1])
            np.testing.assert_allclose(obs[:4], legs.observe_position(q)[0])
            np.testing.assert_allclose(vel[:4], legs.observe(v[:, :4])[0])
            qp, vp = legs.update(q, v[:, :4])
            np.testing.assert_allclose(pd[:4], qp[0])
            np.testing.assert_allclose(speed[:4], vp[0])
            for commit, actual in ((False, vel), (True, speed)):
                w = wheels.feedback(v[:, 4:], commit=commit)
                np.testing.assert_allclose(actual[4:], real2sim.quantize_uniform(w, sim.quantum)[0])
            target = torch.cat(queue.apply(u[:, :4], u[:, 4:]), dim=1)
            np.testing.assert_allclose(sim.target(u[0].numpy()), target[0])
            motor = sim.actuate(u[0].numpy(), v[0].numpy())
            np.testing.assert_allclose(motor[:4], legs.actuate(u[:, :4])[0])
            np.testing.assert_allclose(motor[4:], wheels.apply(u[:, 4:])[0])
            active = torch.tensor(motor[[0, 1, 4, 2, 3, 5]], dtype=torch.float32)[None]
            out = sim.response.apply_torque(active, torch.zeros_like(active))
            torch.testing.assert_close(out, active)


def test_single_stage_probe_does_not_modify_training_spec():
    spec = playback_spec()
    sim = PlaybackTiming(spec, .005, board_gyro_ms=5.)
    assert spec["imu_ekf"]["gyro_filter_tau_ms"]["nominal"] == 0.
    sim.reset()
    sim.sense(np.zeros(6), np.zeros(6), [1, 0, 0, 0], [0]*3, [0]*3, [0, 0, -1])
    start = sim.imu.gyro_stages_buf[0].clone()
    for _ in range(4):
        sim.board_sample([1., 1., 1.])
    torch.testing.assert_close(sim.imu.gyro_stages_buf[0], 1. + (start - 1.) * (5/6)**4)


def test_v32_loaded_leg_phase_and_amplitude():
    spec = playback_spec()
    leg = real2sim.LegFeedbackTiming(spec, 1, "cpu", .005, 0.)
    t = torch.arange(600) * .005
    q = torch.sin(20 * torch.pi * t) / (20 * torch.pi)
    v = torch.cos(20 * torch.pi * t)
    samples = []
    for angle, speed in zip(q, v):
        pos, vel = angle.expand(1, 4), speed.expand(1, 4)
        peek = leg.observe(vel)
        qp, vp = leg.update(pos, vel)
        torch.testing.assert_close(peek, vp)
        samples.append([qp[0, 0].item(), vp[0, 0].item()])
    Q, V = np.fft.rfft(samples[200:], axis=0)[20]
    response = V / (20j * np.pi * Q)
    assert 4.5 < -np.angle(response) * 1000 / (20 * np.pi) < 5.
    assert .93 < abs(response) < .98


def test_v32_gyro_bypass_and_lever_recurrence():
    sim = PlaybackTiming(playback_spec(), .005)
    imu = sim.imu
    assert imu.lever_substeps == 5
    assert imu.gyro_lpf_alpha.item() == 1.
    assert imu.alpha_lpf_alpha.item() == pytest.approx(1 - (25/26)**5)
    torch.testing.assert_close(imu.r_nom, torch.tensor([[0.02744, -0.0089, -0.124]]))
    imu.gyro_noise.zero_()
    imu.bias_walk.zero_()
    for _ in range(2):
        sim.reset()
        for speed in (0., .1, .1):
            sim.sense(np.zeros(6), np.zeros(6), [1,0,0,0], [0]*3, [0,speed,0], [0,0,-1])
        assert imu.alpha_filt[0, 1].item() == pytest.approx(
            imu.prev_gyro_filt[0, 1].item() / .005 * (25/26)**5, rel=1.e-5)
