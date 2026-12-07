"""V100 depth frames from terrain geometry and articulated visual CAD in Isaac Sim."""
from contextlib import nullcontext

import numpy as np
import torch
import warp as wp

from .auto_jump import COLS, CONTRACT, HISTORY, ROWS, obstacle
from .depth_camera import DepthCameraConfig, triangle_mesh
from .model import BUNDLE

STL = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])


def native_pixel_centres(cfg):
    rows = ((np.arange(ROWS) + .5) * cfg.width/ROWS).astype(int)
    cols = ((np.arange(COLS) + .5) * cfg.height/COLS).astype(int)
    # Native right points down and native down points left once mounted.
    return rows, cfg.height-1-cols


def local_terrain(box):
    floor = [(-4., -3., 0.), (4., -3., 0.), (-4., 3., 0.), (4., 3., 0.)]
    triangles = [(0, 1, 2), (1, 3, 2)]
    if box is not None:
        center, size = np.asarray(box)
        corners = center+.5*size*np.array([[-1,-1,-1], [1,-1,-1], [-1,1,-1], [1,1,-1],
                                            [-1,-1,1], [1,-1,1], [-1,1,1], [1,1,1]])
        floor.extend(corners.tolist())
        for a, b, c, d in ((0,2,1,3), (4,5,6,7), (0,1,4,5), (1,3,5,7), (3,2,7,6), (2,0,6,4)):
            triangles.extend(((a+4,b+4,c+4), (b+4,d+4,c+4)))
    return np.array(floor, dtype=np.float32), np.array(triangles, dtype=np.int32)


@wp.kernel
def _depth_frame(rays: wp.array(dtype=wp.vec3), terrain_id: wp.array(dtype=wp.uint64),
                 cad_id: wp.array(dtype=wp.uint64), lens: wp.vec3,
                 base: wp.array(dtype=wp.vec3), attitude: wp.array(dtype=wp.quat),
                 positions: wp.array2d(dtype=wp.vec3), orientations: wp.array2d(dtype=wp.quat),
                 near: float, far: float, noise: float, seed: int, frame: int,
                 depth: wp.array2d(dtype=float), ideal: wp.array2d(dtype=float)):
    lane, pixel = wp.tid()
    origin = base[lane]+wp.quat_rotate(attitude[lane], lens)
    direction = wp.quat_rotate(attitude[lane], rays[pixel])
    depth[lane, pixel] = wp.inf
    ideal[lane, pixel] = wp.inf
    hit = wp.mesh_query_ray(terrain_id[lane], origin, direction, far)
    if hit.result and hit.t >= near:
        clear = bool(True)
        for part in range(cad_id.shape[0]):
            q = orientations[lane, part]
            ray_start = wp.quat_rotate_inv(q, origin-positions[lane, part])
            ray_vector = wp.quat_rotate_inv(q, direction)
            if wp.mesh_query_ray(cad_id[part], ray_start, ray_vector, hit.t).result:
                clear = False
                break
        if clear:
            ideal[lane, pixel] = hit.t
            rng = wp.rand_init(seed ^ frame, lane*rays.shape[0]+pixel)
            value = hit.t*(1.+wp.randf(rng, -noise, noise))
            if value >= near and value <= far:
                depth[lane, pixel] = value


class JumpDepthStream:
    def __init__(self, env, seed, *, dense=False, dropout=0.):
        self.cfg = DepthCameraConfig()
        self.dense = dense
        self.device = torch.device(env.device)
        self.count = env.num_envs
        self.seed, self.dropout = seed, dropout
        self.generator = torch.Generator(device=self.device).manual_seed(seed+60873)
        self.physics_hz = CONTRACT["physics_hz"]
        self.capture_period = self.cfg.rate_hz
        self.next_frame = 0
        self.captures = 0
        self.meshes = {}
        self.ids = []
        for case in env.cases:
            geometry = obstacle(case)
            if geometry not in self.meshes:
                self.meshes[geometry] = triangle_mesh(*local_terrain(geometry), env.device)
            self.ids.append(self.meshes[geometry].id)
        self.terrain = wp.array(self.ids, dtype=wp.uint64, device=env.device)
        self.parts = []
        self.cad_meshes = []
        for body in env.asset.spec["bodies"]:
            # Load the same authored visual STL and local origin as the USD.
            # Each mesh is intersected in its current link frame.
            vertices = np.fromfile(BUNDLE/body["mesh"], dtype=STL, offset=84)["vertices"].reshape(-1, 3)
            origin = np.asarray(body["mesh_origin"])
            points = np.ascontiguousarray(vertices @ origin[:3, :3].T+origin[:3, 3], dtype=np.float32)
            self.cad_meshes.append(triangle_mesh(points, np.arange(len(points), dtype=np.int32), env.device))
            self.parts.append(env.robot.cad_body_names.index(body["name"]))
        self.cad = wp.array([m.id for m in self.cad_meshes], dtype=wp.uint64, device=env.device)
        self.raster = self.cfg.rays()
        rows, cols = native_pixel_centres(self.cfg)
        self.rows = torch.as_tensor(rows, device=self.device)
        self.cols = torch.as_tensor(cols, device=self.device)
        calibration_grid = self.raster[np.ix_(cols, rows)].transpose(1, 0, 2).copy()
        self.grid_rays = torch.from_numpy(calibration_grid).to(self.device)
        if self.dense:
            active_rays = self.raster.reshape(-1, 3)
        else:
            active_rays = calibration_grid.reshape(-1, 3)
        self.rays = wp.array(active_rays, dtype=wp.vec3, device=env.device)
        shape = (self.count, len(active_rays))
        self.depth_buffer = torch.full(shape, torch.inf, device=self.device)
        self.ideal_buffer = torch.full_like(self.depth_buffer, torch.inf)
        self.output = wp.from_torch(self.depth_buffer)
        self.ideal = wp.from_torch(self.ideal_buffer)
        self.history = torch.full((self.count, HISTORY, ROWS, COLS), torch.inf, device=self.device)
        self.newest = torch.full((self.count,), -10_000, device=self.device, dtype=torch.long)
        self.received = torch.zeros_like(self.newest)
        self.position, self.rotation = None, None

    def reset(self, ids):
        self.history[ids] = torch.inf
        self.newest[ids] = -10_000
        self.received[ids] = 0

    def capture(self, stamp, env):
        # 200 Hz physical timestamps bracket the nominal 90 Hz exposures with
        # at most one tick of quantization. No render or GUI timing is involved.
        if stamp*self.capture_period < self.next_frame*self.physics_hz:
            return
        frame = self.next_frame
        self.next_frame += 1
        self.captures += 1
        root = env.robot.data.root_link_pose_w
        body = env.robot.data.body_link_pose_w[:, self.parts]
        base = (root[:, :3]-env.terrain.env_origins).contiguous()
        rotation = root[:, [4,5,6,3]].contiguous()
        positions = (body[..., :3]-env.terrain.env_origins[:, None]).contiguous()
        quat = body[..., [4,5,6,3]].contiguous()
        stream = (wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device)))
                  if self.device.type == "cuda" else nullcontext())
        with stream:
            wp.launch(_depth_frame, dim=self.depth_buffer.shape, device=env.device,
                      inputs=[self.rays, self.terrain, self.cad, wp.vec3(*self.cfg.position_m),
                              wp.from_torch(base, dtype=wp.vec3), wp.from_torch(rotation, dtype=wp.quat),
                              wp.from_torch(positions, dtype=wp.vec3), wp.from_torch(quat, dtype=wp.quat),
                              self.cfg.near_m, self.cfg.far_m, self.cfg.relative_noise, self.seed, frame],
                      outputs=[self.output, self.ideal])
        self.position = root[:, :3].clone()
        self.rotation = root[:, 3:].clone()
        if self.dense:
            native = self.depth_buffer.reshape(self.count, self.cfg.height, self.cfg.width)
            sampled = native[:, self.cols[:, None], self.rows].transpose(-1, -2).contiguous()
        else:
            sampled = self.depth_buffer.reshape(self.count, ROWS, COLS)
        available = torch.rand(self.count, device=self.device, generator=self.generator) >= self.dropout
        self.history[:, 1:] = self.history[:, :-1].clone()
        self.history[:, 0] = torch.where(available[:, None, None], sampled, torch.inf)
        self.newest = torch.where(available, stamp, self.newest)
        self.received += available.long()
        self.available = available

    def age(self, stamp):
        return ((stamp-self.newest).float()/self.physics_hz).clamp(0., 1.)

    def read(self, state):
        valid = torch.isfinite(self.history)
        d = self.history.masked_fill(~valid, 0.)
        points = d[..., None]*self.grid_rays+state.new_tensor(self.cfg.position_m)
        z = state[:, 2, None, None, None]-(points*state[:, None, None, None, 4:7]).sum(-1)
        image = torch.stack((d/self.cfg.far_m, valid.float(),
                             (points[..., 0]-self.cfg.position_m[0]).masked_fill(~valid, 0.)/.50,
                             z.masked_fill(~valid, 0.)/.25), dim=2)
        return image.flatten(1, 2), (self.received >= HISTORY) & (valid[:, 0].float().mean((1,2)) >= .015)

    def display_points(self, stride=12):
        """Place display markers on hit surfaces, with colors from the noisy measurement."""
        from isaaclab.utils.math import quat_apply

        if not self.dense or self.position is None:
            raise ValueError("The viewport requires a captured full-resolution frame")
        shape = (self.count, self.cfg.height, self.cfg.width)
        measured = self.depth_buffer.reshape(shape)[0, ::stride, ::stride]
        exact = self.ideal_buffer.reshape(shape)[0, ::stride, ::stride]
        valid = torch.isfinite(measured) & self.available[0]
        rays = torch.as_tensor(self.raster[::stride, ::stride], device=self.device)[valid]
        lens = rays.new_tensor(self.cfg.position_m)
        rotation = self.rotation[0].expand(len(rays), -1)
        direction = quat_apply(rotation, rays)
        points = self.position[0]+quat_apply(rotation, lens.expand_as(rays))+direction*(exact[valid][:, None]-.003)
        return points.cpu().numpy(), measured[valid].cpu().numpy()
