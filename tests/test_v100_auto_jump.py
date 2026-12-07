import math

import pytest
import torch

from wheeled_tasks.wheelbipe_port.auto_jump import (
    COLS, FIELDS, HISTORY, ROWS, JumpLatch, TerrainTriggerNet, advance_depth_history, current_distance,
    riser_coordinates, support_geometry, validate_window,
)


@pytest.fixture
def window():
    return validate_window(dict(approach_speed_m_s=[.84, 1.06], reference_speed_m_s=.96,
        target_distance_m=.439, distance_per_m_s=.37, early_margin_m=.006, late_margin_m=.025,
        confidence=.8, timing_probability=.4, consecutive_ticks=2,
        requested_apex_m=.50, crossing_speed_m_s=1.46, crossing_start_s=0.))


def test_proprioception_and_metric_cue():
    pitch = .09
    g = torch.tensor([[math.sin(pitch), 0., -math.cos(pitch)]])
    centers = torch.tensor([[[0., .21, -.24], [0., -.21, -.24]]])
    gravity, heights, rate = support_geometry(g, centers, torch.zeros_like(centers), torch.zeros(1,3), .06)
    torch.testing.assert_close(heights, torch.full((1, 2), .24*math.cos(pitch)+.06))
    torch.testing.assert_close(rate, torch.zeros(1))
    state = torch.zeros(1, len(FIELDS))
    state[:, 2] = heights.mean(-1)
    state[:, 4:7] = gravity
    points = torch.zeros(1, HISTORY*4, ROWS, COLS)
    points[:, 1, 20:22, COLS//2-2:COLS//2+2] = 1.
    points[:, 2, 20:22, COLS//2-2:COLS//2+2] = .8
    points[:, 3, 20:22, COLS//2-2:COLS//2+2] = .7
    distance, pixels = riser_coordinates(points, state)
    assert pixels.item() == 8
    assert distance.item() == pytest.approx(.4, abs=.004)
    outputs = TerrainTriggerNet()(points, state)
    assert all(o.shape == (1,) and torch.isfinite(o).all() for o in outputs)


def test_request_requires_good_pose_and_fresh_depth_then_fires_once(window):
    latch = JumpLatch(3, "cpu")
    state = torch.zeros(3, len(FIELDS))
    state[:, :2] = 1.
    state[:, 2] = .305
    state[:, 6] = -1.
    state[:, 13] = .96
    state[:, -1] = torch.tensor([.005, .050, .005])
    state[2, 4] = .25
    distance = torch.tensor([.444, .444, .444])
    torch.testing.assert_close(current_distance(distance, state)[0], torch.tensor(.439))
    true = torch.ones(3, dtype=torch.bool)
    high = torch.full((3,), .95)
    call = lambda: latch.update(high, high, distance, state, true, true, window)
    assert call().tolist() == [False, False, False]
    assert call().tolist() == [True, False, False]
    assert call().tolist() == [False, False, False]
    latch.reset(torch.tensor([0]))
    assert call().tolist() == [False, False, False]


def test_depth_dropout_retains_measurement_but_old_depth_cannot_trigger(window):
    history = torch.tensor([[.43, .44, .45], [.40, .41, .42]])[:, :, None, None]
    next_sample = torch.tensor([.42, .39])[:, None, None]
    retained = advance_depth_history(history, next_sample, torch.tensor([False, True]))
    torch.testing.assert_close(retained[:, :, 0, 0], torch.tensor([[.43, .44, .45], [.39, .40, .41]]))

    state = torch.zeros(2, len(FIELDS))
    state[:, :2] = .9
    state[:, 2] = .305
    state[:, 6] = -1.
    state[:, 13] = .96
    state[:, -1] = torch.tensor([.01, .04])
    latch = JumpLatch(2, "cpu")
    confident, ready = torch.full((2,), .95), torch.ones(2, dtype=torch.bool)
    distance = .439 + .9*state[:, -1]
    assert not latch.update(confident, confident, distance, state, ready, ready, window).any()
    assert latch.update(confident, confident, distance, state, ready, ready, window).tolist() == [True, False]
