import json
from pathlib import Path

import numpy as np
import pytest
import torch

from wheeled_tasks.wheelbipe_port.auto_jump import FIELDS
from wheeled_tasks.wheelbipe_port.tof_array import (
    ToFConfig, ToFTransport, measured_ranges, register_tof_points, rolling_twist,
)
from wheeled_tasks.wheelbipe_port.tof_trigger import ToFJumpLatch, ToFTerrainNet, validate_tof_window


def test_zone_rays_and_metric_noise():
    config = ToFConfig()
    assert config.pitch_down_deg == 12.
    rays = config.rays()
    assert rays.shape == (8, 8, 3)
    np.testing.assert_allclose(np.linalg.norm(rays, axis=-1), 1., atol=1e-6)
    assert (rays[:, 0, 1] > 0.).all() and (rays[:, -1, 1] < 0.).all()
    assert (rays[0, :, 2] > rays[-1, :, 2]).all()
    assert config.pinhole_diagonal_fov_deg == pytest.approx(60.7223868)
    assert config.sha256 != ToFConfig(30.).sha256
    truth = torch.linspace(.1, 1.9, 4096)
    generator = torch.Generator().manual_seed(32)
    error = measured_ranges(truth, config, generator)-truth
    assert error.abs().max() <= .015001
    assert .008 < error.std().item() < .01
    outside = torch.tensor([.014, 2.001, torch.inf, torch.nan])
    assert torch.isinf(measured_ranges(outside, config, generator)).all()


def test_transport_delay_and_lane_reset():
    fifo = ToFTransport(2, "cpu", 50, ToFConfig())
    pose = torch.zeros(2, 7)
    available = torch.ones(2, dtype=torch.bool)
    for tick in range(15):
        fifo.sample(tick, torch.full((2, 8, 8), .2+tick*.01), pose, pose, available)
        assert not fifo.received.any()
    fifo.reset(torch.tensor([1]))
    fifo.sample(15, torch.full((2, 8, 8), .45), pose, pose, available)
    assert fifo.received.tolist() == [1, 0]
    assert fifo.first_delivery.tolist() == [15, -1]
    assert fifo.age(15)[0].item() == pytest.approx(.3)
    assert fifo.history[0, 0, 2, 2].item() == pytest.approx(.20)
    for tick in range(16, 31):
        fifo.sample(tick, torch.full((2, 8, 8), .5), pose, pose, available)
    assert fifo.first_delivery.tolist() == [15, 30]
    assert fifo.history[1, 0, 2, 2].item() == pytest.approx(.45)
    assert torch.isinf(fifo.history[1, 1:]).all()


def test_motion_compensation_uses_exposure_pose_and_current_heading():
    history = torch.tensor([[[[1.]], [[float("inf")]]]])
    rays = torch.tensor([[[1., 0., 0.]]])
    lens = torch.tensor([.267, 0., -.123])
    exposure = torch.tensor([[[0., 0., 0., .305, 0., 0., -1.],
                              [0., 0., 0., .305, 0., 0., -1.]]])
    odom = torch.tensor([[.5, 0., torch.pi/2]])
    gravity = torch.tensor([[0., 0., -1.]])
    xy, z, valid = register_tof_points(history, rays, lens, exposure, odom, gravity)
    torch.testing.assert_close(xy[0, 0, 0, 0], torch.tensor([-.267, -.767]))
    torch.testing.assert_close(z[0, 0, 0, 0], torch.tensor(.182))
    assert valid.flatten().tolist() == [True, False]


def test_rolling_twist_respects_the_opposite_wheel_signs():
    geometry = {"wheel_body_m": torch.tensor([[[0., .22, -.24], [0., -.22, -.24]]]),
                "wheel_body_velocity_m_s": torch.zeros(1, 2, 3), "knee_rate_deg_s": torch.zeros(1, 2)}
    hip_axes = torch.tensor([[0., 1., 0.], [0., -1., 0.]])
    wheel_axes = torch.tensor([[0., 1., 0.], [0., 1., 0.]])
    twist = rolling_twist(geometry, torch.tensor([[0., 0., -1.]]), torch.zeros(1, 3), hip_axes, wheel_axes,
                          torch.zeros(1, 4), torch.tensor([[30., -30.]]), torch.tensor([.06, .06]))
    torch.testing.assert_close(twist, torch.tensor([[1.8, 0., 0.]]))


def test_request_accepts_fixed_transport_age_without_using_stale_data():
    root = Path(__file__).resolve().parents[1]
    window = validate_tof_window(json.loads((root/"contracts/wheelbipe_tof_window_v100.json").read_text()))
    count = 4
    latch = ToFJumpLatch(count, "cpu")
    state = torch.zeros(count, len(FIELDS))
    state[:, :2] = 1.8
    state[:, 2] = .305
    state[:, 6] = -1.
    state[:, 13] = torch.tensor([1.8, 1.8, 1.8, 2.7])
    state[:, -1] = torch.tensor([.3, .34, float("inf"), .3])
    permit = torch.ones(count, dtype=torch.bool)
    args = (torch.full((count,), .99), torch.full((count,), .76), torch.full((count,), .20),
            state, permit, permit, window)
    assert latch.update(*args).tolist() == [True, False, False, False]
    assert not latch.update(*args).any()
    outputs = ToFTerrainNet()(torch.zeros(count, 15, 8, 8), state.nan_to_num(posinf=1.))
    assert all(output.shape == (count,) and output.isfinite().all() for output in outputs)
