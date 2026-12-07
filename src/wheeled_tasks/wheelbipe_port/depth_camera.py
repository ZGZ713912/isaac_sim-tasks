"""V100 pinhole depth camera with radial range and independent pixel noise."""
from dataclasses import dataclass
from math import radians, tan

import numpy as np
import warp as wp


@dataclass(frozen=True)
class DepthCameraConfig:
    # Sensor raster before rotating it on the mount.
    width: int = 848
    height: int = 480
    rate_hz: int = 90
    horizontal_fov_deg: float = 58.
    vertical_fov_deg: float = 85.
    pitch_down_deg: float = 30.
    near_m: float = .07
    far_m: float = .50
    relative_noise: float = .02
    position_m: tuple[float, float, float] = (.267, 0., -.123)

    def rays(self):
        """Native raster, rotated so its 848-pixel axis points up/down on the robot."""
        u = ((np.arange(self.width) + .5) * (2. / self.width) - 1.)
        v = ((np.arange(self.height) + .5) * (2. / self.height) - 1.)
        lateral, vertical = np.meshgrid(v * tan(radians(self.horizontal_fov_deg / 2)),
                                        -u * tan(radians(self.vertical_fov_deg / 2)), indexing="ij")
        pitch = radians(self.pitch_down_deg)
        axis = np.array([np.cos(pitch), 0., -np.sin(pitch)])
        up = np.array([np.sin(pitch), 0., np.cos(pitch)])
        rays = axis + lateral[..., None] * np.array([0., 1., 0.]) + vertical[..., None] * up
        return (rays / np.linalg.norm(rays, axis=-1, keepdims=True)).astype(np.float32)


def triangle_mesh(vertices, indices, device):
    return wp.Mesh(points=wp.array(vertices, dtype=wp.vec3, device=device),
                   indices=wp.array(np.asarray(indices, dtype=np.int32).ravel(), dtype=wp.int32, device=device))


@wp.kernel
def _measure(rays: wp.array(dtype=wp.vec3), body_mesh: wp.uint64, terrain_mesh: wp.uint64,
             lens: wp.vec3, base_position: wp.vec3, base_rotation: wp.mat33,
             near: float, far: float, noise: float, frame: int, seed: int,
             depth: wp.array(dtype=float), ideal: wp.array(dtype=float)):
    pixel = wp.tid()
    body_ray = rays[pixel]
    terrain_hit = wp.mesh_query_ray(terrain_mesh, base_position + base_rotation * lens,
                                    base_rotation * body_ray, far)
    depth[pixel] = wp.inf
    ideal[pixel] = wp.inf
    if terrain_hit.result and terrain_hit.t >= near:
        body_hit = wp.mesh_query_ray(body_mesh, lens, body_ray, terrain_hit.t)
        if not body_hit.result:
            ideal[pixel] = terrain_hit.t
            rng = wp.rand_init(seed ^ frame, pixel)
            measured = terrain_hit.t * (1.0 + wp.randf(rng, -noise, noise))
            if measured >= near and measured <= far:
                depth[pixel] = measured


class TerrainDepthCamera:
    def __init__(self, body_mesh, terrain_mesh, device, seed=100, cfg=DepthCameraConfig()):
        self.cfg = cfg
        self.device = device
        self.body_mesh, self.terrain_mesh = body_mesh, terrain_mesh
        self.rays_body = cfg.rays()
        self.rays_device = wp.array(self.rays_body.reshape(-1, 3), dtype=wp.vec3, device=device)
        self._depth = wp.empty(self.rays_device.size, dtype=float, device=device)
        self._ideal = wp.empty_like(self._depth)
        self.frame = 0
        self.seed = seed

    def capture(self, base_position, base_rotation):
        """Cast one frame at the provided root pose. Call at 1/rate_hz simulation seconds."""
        wp.launch(_measure, dim=self.rays_device.size, device=self.device,
                  inputs=[self.rays_device, self.body_mesh.id, self.terrain_mesh.id,
                          wp.vec3(*self.cfg.position_m), wp.vec3(*base_position),
                          wp.mat33(*base_rotation.ravel()), self.cfg.near_m, self.cfg.far_m,
                          self.cfg.relative_noise, self.frame, self.seed],
                  outputs=[self._depth, self._ideal])
        self.frame += 1

    def depth(self):
        """Measured and ideal radial depth, in metres, with +inf marking invalid pixels."""
        shape = self.cfg.height, self.cfg.width
        # Warp on CPU may expose a view of its reusable capture buffers.
        return self._depth.numpy().reshape(shape).copy(), self._ideal.numpy().reshape(shape).copy()

    def point_cloud(self, depth, base_position, base_rotation, stride):
        sampled = depth[::stride, ::stride]
        valid = np.isfinite(sampled)
        rays = self.rays_body[::stride, ::stride][valid]
        points_body = np.asarray(self.cfg.position_m) + sampled[valid, None] * rays
        return points_body @ base_rotation.T + base_position, sampled[valid]
