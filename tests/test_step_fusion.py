import torch
from wheeled_tasks.wheelbipe_port.step_fusion import (
    portrait_rays,
    depth_scene,
    metric_front,
    EdgeTracker,
    JumpWindow,
)


def test_native_raster_and_two_edges():
    rays = portrait_rays("cpu")
    assert rays.shape == (640 * 480, 3)
    origin = torch.tensor([[-0.95, 0.0, 0.53]])
    torch.manual_seed(28)
    for rise, double in [
        (0.20, True),
        (0.2, False),
        (0.05, False),
        (0.0, False),
        (0.6, False),
    ]:
        depth = depth_scene(origin, rays[None], torch.tensor([rise]), double)
        x, y = metric_front(
            depth, rays, torch.eye(3)[None], torch.zeros(1, 3), origin[:, 2]
        )
        assert bool(x.isfinite()) == (rise == 0.2)
        if rise == 0.2:
            assert abs(x.item() - 0.95) < 0.03
        assert bool(y.isfinite()) == double
        if double:
            assert abs(y.item() - 1.75) < 0.04


def test_memory_expires_and_no_single_frame_trigger():
    t = torch.ones(2)
    tr = EdgeTracker(t)
    for i in range(3):
        ready = tr.step(t * 0.02, 0.02, (t - 0.02 * i, t * torch.inf))
        assert bool(ready.all()) == (i == 2)
    assert tr.step(t * 0.1, 0.10).all()
    torch.testing.assert_close(tr.distance, t * 0.86)
    assert not tr.step(t * 0.3, 0.30).any()
    assert JumpWindow().choose(t * 1.5).shape == (2, 2)
