import numpy as np
import pytest

pytest.importorskip("warp")
from wheeled_tasks.wheelbipe_port.depth_camera import DepthCameraConfig, TerrainDepthCamera, triangle_mesh


def test_rotated_raster_preserves_fov_and_ray_length():
    cfg = DepthCameraConfig()
    rays = cfg.rays()
    assert rays.shape == (480, 848, 3)
    np.testing.assert_allclose(np.linalg.norm(rays, axis=-1), 1., atol=1e-7)
    center_row = rays[240]
    up_down = np.degrees(np.arctan2(center_row[:, 2], center_row[:, 0]))
    assert up_down[0] == pytest.approx(12.5, abs=.05)
    assert up_down[-1] == pytest.approx(-72.5, abs=.05)


def test_radial_range_noise_and_occlusion():
    cfg = DepthCameraConfig(width=11, height=9, position_m=(0., 0., 0.))

    def panel(x, lower_y=-1.):
        return triangle_mesh([(x, lower_y, -1.), (x, 1., -1.), (x, lower_y, 1.), (x, 1., 1.)],
                             [0, 1, 2, 1, 3, 2], "cpu")

    origin, rotation = np.zeros(3), np.eye(3)
    camera = TerrainDepthCamera(panel(.1, lower_y=.03), panel(.3), "cpu", cfg=cfg)
    camera.capture(origin, rotation)
    first, ideal = camera.depth()
    camera.capture(origin, rotation)
    second, _ = camera.depth()
    assert ideal[4, 5] == pytest.approx(.3 / np.cos(np.deg2rad(30.)))
    assert np.isinf(ideal[8, 5])
    valid = np.isfinite(first)
    assert np.all((first[valid] >= .07) & (first[valid] <= .50))
    assert np.all(np.abs(first[valid] / ideal[valid] - 1.) <= .020001)
    assert first[4, 5] != second[4, 5]
    for distance in (.01, .55):
        camera = TerrainDepthCamera(panel(.9), panel(distance), "cpu", cfg=cfg)
        camera.capture(origin, rotation)
        assert np.isinf(camera.depth()[0]).all()
