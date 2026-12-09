import torch

from wheeled_tasks.wheelbipe_port.step_jump_fsm import StepJumpFSM, estimate_step


def test_step_estimate_requires_riser_extent_and_returns_correct_turn_sign():
    y, z = torch.meshgrid(torch.linspace(-.3, .3, 7), torch.linspace(.06, .20, 4), indexing="ij")
    xy = torch.stack((.55+.2*y, y), -1).expand(3, -1, -1, -1).clone()
    heights = z.expand(3, -1, -1).clone()
    heights[1, :, -1] = .31
    xy[2, ..., 0] += 4.*heights[2]
    visible, distance, angle, _ = estimate_step(xy, heights, torch.ones_like(heights, dtype=torch.bool))
    assert visible.tolist() == [True, False, False]
    torch.testing.assert_close(distance[0], torch.tensor(.55))
    assert angle[0] < 0.


def test_jump_requires_distinct_frames_alignment_and_speed_and_latches_until_reset():
    fsm = StepJumpFSM(3, "cpu", .02)
    data = dict(visible=torch.ones(3, dtype=torch.bool), distance=torch.full((3,), .42),
                angle=torch.tensor([0., .2, 0.]), rise=torch.full((3,), .2),
                speed=torch.tensor([1., 1., .3]), gyro=torch.zeros(3), command=torch.ones(3),
                upright=torch.ones(3, dtype=torch.bool))
    for tick in (0, 0, 1):
        assert not fsm.update(frame=torch.full((3,), tick), **data).any()
    assert fsm.update(frame=torch.full((3,), 2), **data).tolist() == [True, False, False]
    assert fsm.yaw[1] > 0. and fsm.yaw[0] == 0.
    data["visible"].zero_()
    assert not fsm.update(frame=torch.full((3,), 3), **data).any()
    torch.testing.assert_close(fsm.slots[0, 4:], torch.tensor([1., .2, .02]))
    fsm.reset(torch.tensor([0]))
    assert not fsm.fired.any() and not fsm.slots[0].any()
