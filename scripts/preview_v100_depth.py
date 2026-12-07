#!/usr/bin/env python3
"""Preview the V100 terrain depth camera on the original v2.0.2 vehicle CAD."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
BUNDLE = ROOT / "model/wheel_leg_v2.0.2/friction_v1/isaac"
REPORT = ROOT / ".opencode/report/v100-depth-terrain"
STAND_HEIGHT = .305
WHEEL_RADIUS = .060
STEP_HEIGHT = .20
CLOUD_PALETTE = ((.93, .17, .10), (.98, .43, .09), (.98, .70, .09), (.75, .80, .14),
                 (.33, .77, .28), (.07, .71, .53), (.05, .68, .77), (.13, .54, .91),
                 (.23, .35, .94), (.40, .24, .90))


def cad_geometry(np):
    from full_robot_v202 import fk

    spec_bytes = (BUNDLE / "model_spec.json").read_bytes()
    spec = json.loads(spec_bytes)
    table = json.loads((ROOT / "model/wheelbipe_port_v202/reset_kinematics.json").read_text())
    if table["model_spec_sha256"] != hashlib.sha256(spec_bytes).hexdigest():
        raise ValueError("Standing pose table does not match the v2.0.2 vehicle")
    q = {}
    for side in table["sides"]:
        length = STAND_HEIGHT - WHEEL_RADIUS
        positions = np.asarray(table["positions"])
        for index in side["joint_columns"]:
            name = table["joint_names"][index]
            q[name] = np.interp(length, side["lengths_m"], positions[:, index])
        angle = np.interp(length, side["lengths_m"], side["angles_rad"])
        for name in side["active_pair"]:
            q[name] -= angle / side["axis_y_sign"]
    frames = fk(spec, q)
    stl = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    body_vertices = []
    for body in spec["bodies"]:
        triangles = np.fromfile(BUNDLE / body["mesh"], dtype=stl, offset=84)["vertices"].reshape(-1, 3)
        transform = frames[body["name"]] @ np.array(body["mesh_origin"])
        body_vertices.append(triangles @ transform[:3, :3].T + transform[:3, 3])
    return frames, np.ascontiguousarray(np.concatenate(body_vertices), dtype=np.float32)


def terrain_geometry(np, scenario, edge):
    z_after = {"flat": 0., "up": STEP_HEIGHT, "down": -STEP_HEIGHT}[scenario]
    profile = [(-3., 0.), (3., 0.)] if scenario == "flat" else [
        (-3., 0.), (edge, 0.), (edge, z_after), (3., z_after)]
    vertices = np.array([(x, y, z) for x, z in profile for y in (-1.5, 1.5)], dtype=np.float32)
    indices = np.array([(i, i+2, i+1, i+1, i+2, i+3)
                        for i in range(0, len(vertices)-2, 2)], dtype=np.int32).reshape(-1, 3)
    return vertices, indices, profile


def create_stage(stage, frames, vertices, triangles):
    from pxr import Gf, Sdf, UsdGeom, UsdLux, Vt

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    robot = UsdGeom.Xform.Define(stage, "/World/V100Robot")
    root_op = robot.AddTranslateOp()
    for name, matrix in frames.items():
        link = UsdGeom.Xform.Define(stage, f"/World/V100Robot/{name}")
        link.AddTransformOp().Set(Gf.Matrix4d(*matrix.T.ravel().tolist()))
        visual = stage.DefinePrim(f"{link.GetPath()}/Visual")
        visual.GetReferences().AddReference(str(BUNDLE / "robot.usda"), Sdf.Path(f"/Robot/{name}/Visual"))
    terrain = UsdGeom.Mesh.Define(stage, "/World/Terrain")
    terrain.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
    terrain.CreateFaceVertexCountsAttr([3] * len(triangles))
    terrain.CreateFaceVertexIndicesAttr(triangles.ravel().tolist())
    terrain.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    terrain.CreateDoubleSidedAttr(True)
    terrain.CreateDisplayColorAttr([(0.24, 0.27, 0.31)])
    light = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    light.CreateIntensityAttr(750.)
    cloud = UsdGeom.PointInstancer.Define(stage, "/World/DepthCloud")
    prototypes = []
    for i, rgb in enumerate(CLOUD_PALETTE):
        sphere = UsdGeom.Sphere.Define(stage, f"/World/DepthCloud/Palette/Color{i}")
        sphere.CreateRadiusAttr(.0024)
        sphere.CreateDisplayColorAttr([rgb])
        prototypes.append(sphere.GetPath())
    cloud.CreatePrototypesRel().SetTargets(prototypes)
    return root_op, cloud


def draw_cloud(cloud, camera, depth, ideal, base_position, base_rotation, stride, scenario, edge):
    import numpy as np
    from pxr import Vt

    # Anchor the display markers just outside the observed surface. The raw
    # point positions still carry the range noise and are saved separately.
    surface_depth = np.where(np.isfinite(depth), ideal, np.inf)
    points, _ = camera.point_cloud(surface_depth, base_position, base_rotation, stride)
    _, ranges = camera.point_cloud(depth, base_position, base_rotation, stride)
    wall = (np.abs(points[:, 0]-edge) < 1e-5) if scenario == "up" else np.zeros(len(points), dtype=bool)
    points[wall, 0] -= .0025
    points[~wall, 2] += .0025
    cfg = camera.cfg
    color_indices = np.clip(((ranges-cfg.near_m)/(cfg.far_m-cfg.near_m)*len(CLOUD_PALETTE)).astype(np.int32),
                            0, len(CLOUD_PALETTE)-1)
    cloud.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    cloud.GetProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(color_indices))


def write_figure(out, points, ranges, depth, palette, profile, lens, cfg):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, Normalize

    cmap = ListedColormap(palette)
    norm = Normalize(cfg.near_m*100, cfg.far_m*100)
    fig, (top, side, raster) = plt.subplots(1, 3, figsize=(12.6, 4.), layout="constrained")
    x = (points[:, 0] - lens[0])*100
    top.scatter(x, points[:, 1]*100, c=ranges*100, cmap=cmap, norm=norm, s=4)
    side.scatter(x, points[:, 2]*100, c=ranges*100, cmap=cmap, norm=norm, s=4, zorder=4)
    for axis in (top, side):
        axis.set(xlim=(-3, 52), xlabel="Forward of lens (cm)", aspect="equal")
        axis.grid(alpha=.22)
    top.set(title="Top view", ylabel="Lateral (cm)", ylim=(-31, 31))
    side.set(title="Side view", ylabel="Height (cm)", ylim=(-23, 27))
    side.plot([(p[0] - lens[0])*100 for p in profile], [p[1]*100 for p in profile], color=".47", lw=1.)
    side.scatter([0], [lens[2]*100], c="#162532", s=22, zorder=5)
    if len(profile) > 2:
        top.axvline((profile[1][0]-lens[0])*100, color=".47", lw=1.)
    image = raster.imshow(np.ma.masked_invalid(np.rot90(depth, k=-1)*100), cmap=cmap, norm=norm,
                          interpolation="nearest")
    raster.set(title="Depth image (rotated)", xticks=[], yticks=[], facecolor="#eeeeee")
    fig.colorbar(image, ax=raster, label="Measured radial range (cm)", shrink=.8)
    fig.suptitle("V100 terrain depth   |   848 × 480   ·   90 Hz   ·   58° H × 85° V   ·   ±2%")
    fig.savefig(out / "coverage.png", dpi=160)
    plt.close(fig)


def run(args, app):
    import numpy as np
    try:
        from pxr import Gf, Usd, UsdGeom
    except ModuleNotFoundError as error:
        raise RuntimeError("Offline USD export requires a Python environment with pxr available outside Kit") from error
    from wheeled_tasks.wheelbipe_port.depth_camera import DepthCameraConfig, TerrainDepthCamera, triangle_mesh

    cfg = DepthCameraConfig()
    frames, body = cad_geometry(np)
    edge = cfg.position_m[0] + args.distance
    vertices, triangles, profile = terrain_geometry(np, args.scenario, edge)
    camera = TerrainDepthCamera(triangle_mesh(body, np.arange(len(body), dtype=np.int32), args.device),
                                triangle_mesh(vertices, triangles, args.device), args.device, args.seed, cfg)
    args.output.mkdir(parents=True, exist_ok=False)
    if app is None:
        stage = Usd.Stage.CreateInMemory()
    else:
        import omni.usd
        stage = omni.usd.get_context().get_stage()
    stage.SetTimeCodesPerSecond(cfg.rate_hz)
    root, cloud = create_stage(stage, frames, vertices, triangles)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    base_rotation = np.eye(3, dtype=np.float32)
    base_position = np.array([0., 0., STAND_HEIGHT], dtype=np.float32)
    lens_offset = np.array(cfg.position_m, dtype=np.float32)
    sensor_prim = UsdGeom.Camera.Define(stage, "/World/V100Robot/base_link/DepthCamera")
    sensor_prim.AddTranslateOp().Set(Gf.Vec3d(*cfg.position_m))
    # USD's local camera looks along -Z. Roll it with the native 848-pixel axis pointing down.
    pitch = np.deg2rad(cfg.pitch_down_deg)
    camera_pose = np.eye(4)
    camera_pose[:3, :3] = [[-np.sin(pitch), 0., -np.cos(pitch)],
                          [0., -1., 0.], [-np.cos(pitch), 0., np.sin(pitch)]]
    sensor_prim.AddTransformOp().Set(Gf.Matrix4d(*camera_pose.T.ravel().tolist()))
    sensor_prim.CreateFocalLengthAttr(10.)
    sensor_prim.CreateHorizontalApertureAttr(20.*np.tan(np.deg2rad(cfg.vertical_fov_deg / 2.)))
    sensor_prim.CreateVerticalApertureAttr(20.*np.tan(np.deg2rad(cfg.horizontal_fov_deg / 2.)))
    # Camera prim shows the optics in the stage. Warp applies the radial cuts.
    sensor_prim.CreateClippingRangeAttr(Gf.Vec2f(.01, 1.))
    if app is not None and not args.headless:
        from isaacsim.core.utils.viewports import set_camera_view
        set_camera_view(eye=[1.05, -1.05, .76], target=[.32, 0., .12])

    elapsed_frames = 0
    safety_stop = max(0., edge - float(body[:, 0].max()) - .025)
    started = time.perf_counter()
    while (args.frames == 0 or elapsed_frames < args.frames) and (app is None or app.is_running()):
        # Approach scenario is a kinematic sensor fixture driven by simulated time.
        base_position[0] = min(args.speed * elapsed_frames / cfg.rate_hz, safety_stop)
        camera.capture(base_position, base_rotation)
        elapsed_frames += 1
        if app is not None and elapsed_frames % 3 == 1:
            depth, ideal = camera.depth()
            root.Set(Gf.Vec3d(*base_position.tolist()))
            draw_cloud(cloud, camera, depth, ideal, base_position, base_rotation, args.stride, args.scenario, edge)
            app.update()
        if app is not None and not args.headless:
            time.sleep(max(0., started + elapsed_frames/cfg.rate_hz - time.perf_counter()))
    if not elapsed_frames:
        raise RuntimeError("No V100 sensor frames were captured")

    depth, ideal = camera.depth()
    loop_seconds = time.perf_counter()-started
    points, ranges = camera.point_cloud(depth, base_position, base_rotation, args.stride)
    root.Set(Gf.Vec3d(*base_position.tolist()))
    draw_cloud(cloud, camera, depth, ideal, base_position, base_rotation, args.stride, args.scenario, edge)
    if not stage.GetRootLayer().Export(str(args.output / "scene.usda")):
        raise RuntimeError("Could not export V100 depth stage")
    np.savez_compressed(args.output / "depth.npz", measured_m=depth, ideal_m=ideal,
                        points_world_m=points, point_ranges_m=ranges)
    write_figure(args.output, points, ranges, depth, CLOUD_PALETTE, profile, base_position+lens_offset, cfg)
    valid = np.isfinite(depth)
    receipt = {"camera": asdict(cfg), "scenario": args.scenario, "seed": args.seed,
               "simulated_capture_frames": elapsed_frames, "simulated_capture_span_s": (elapsed_frames-1)/cfg.rate_hz,
               "wall_capture_fps_including_preview": elapsed_frames / loop_seconds,
               "native_raster_shape": list(depth.shape), "valid_pixels": int(valid.sum()),
               "displayed_points": len(points), "cad_triangles": len(body)//3,
               "max_abs_relative_error": float(np.max(np.abs(depth[valid]/ideal[valid]-1.), initial=0.)),
               "depth_range_m": [float(depth[valid].min()), float(depth[valid].max())] if valid.any() else None,
               "final_lens_to_edge_horizontal_m": (None if args.scenario == "flat"
                                                   else edge-float(base_position[0]+cfg.position_m[0])),
               "scene_file": "scene.usda"}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps(receipt, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("flat", "up", "down"), default="up")
    parser.add_argument("--distance", type=float, help="Initial horizontal distance from lens to the step [m]")
    parser.add_argument("--speed", type=float, default=0., help="Kinematic approach speed [m/s]")
    parser.add_argument("--stride", type=int, default=8, help="Visual point subsampling per image axis")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--frames", type=int, help="Number of 90 Hz frames. Omit for continuous GUI or 90 offline frames")
    parser.add_argument("--headless", action="store_true", help="Export the USD and plots without opening Kit")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--python", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.distance = args.distance if args.distance is not None else (.10 if args.scenario == "down" else .22)
    args.frames = args.frames if args.frames is not None else (90 if args.headless else 0)
    args.output = (args.output or REPORT / datetime.now().strftime("%Y%m%d-%H%M%S-%f")).resolve()
    if not (.026 <= args.distance <= 2.5 and 0. <= args.speed <= 3. and args.stride > 0
            and args.frames >= 0 and (not args.headless or args.frames > 0) and 0 <= args.seed < 2**31):
        parser.error("Provide a valid distance, speed, stride, frame count and signed 32-bit seed")
    if args.output.exists():
        parser.error("Output directory already exists")
    if args.headless:
        run(args, None)
        return
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(dict(headless=False, device=args.device, enable_cameras=False))
    try:
        run(args, launcher.app)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
