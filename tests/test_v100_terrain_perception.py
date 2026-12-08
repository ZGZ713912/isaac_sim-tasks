import numpy as np
import pytest
import torch

from wheeled_tasks.wheelbipe_port.terrain_perception import (
    ACTOR_DIM, FRAMES, PROPRIO_DIM, SPEC, TERRAINS, TOF_FRAME_DIM,
    Surface, TerrainActor, sensor_observation, surface_mesh,
)
from wheeled_tasks.wheelbipe_port.tof_array import ToFConfig


@pytest.mark.parametrize("kind", TERRAINS)
def test_surface_mesh_has_no_degenerate_faces(kind):
    low, high = SPEC["terrain"][kind]
    surface = Surface(kind, (low+high)/2.)
    for include_floor in (True, False):
        vertices, faces = surface_mesh(surface, include_floor=include_floor)
        a, b, c = vertices[faces].transpose(1, 0, 2)
        assert (np.linalg.norm(np.cross(b-a, c-a), axis=-1) > 1e-6).all()
        assert vertices[:, 2].max() == pytest.approx(surface.rise)
    if kind == "step_up":
        top = vertices[vertices[:, 2] == vertices[:, 2].max()]
        assert sorted(set(top[:, 0])) == pytest.approx([0., SPEC["deck_depth_m"]])


def test_delayed_tiles_masks_and_actor_backpropagation():
    cfg = ToFConfig()
    distances = torch.full((2, FRAMES, 8, 8), 1.)
    distances[0, 0, 0, 0] = torch.inf
    ticks = torch.tensor([[15, 14, 13, 12, 11], [13, 12, 11, 10, -1]])
    tile = sensor_observation(distances, torch.zeros(2, FRAMES, 8, 8, 2),
                              torch.zeros_like(distances), ticks, 30, cfg)
    frames = tile.reshape(2, FRAMES, TOF_FRAME_DIM)
    torch.testing.assert_close(frames[0, :, -2], torch.tensor([.30, .32, .34, .36, .38]))
    assert frames[0, 0, 0] == frames[0, 0, 64] == 0.
    assert frames[0, 0, 1] == .5 and frames[0, 0, 65] == 1.
    assert not frames[1].any()
    obs = torch.cat((torch.zeros(2, PROPRIO_DIM), tile), dim=-1)
    assert obs.shape == (2, ACTOR_DIM)
    actor = TerrainActor()
    action = actor(obs)
    assert action.shape == (2, 6) and action.isfinite().all()
    action.square().sum().backward()
    assert actor.spatial[0].weight.grad.abs().sum() > 0.
