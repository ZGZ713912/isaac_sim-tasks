"""MuJoCo terrain/arena builder: large 160x160m grid ground, spacious separated sectors for friction zones, 20/40cm steps, continuous up/down slopes with side drop-offs, 5cm wood strips, and continuous cobblestones."""
from __future__ import annotations

import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np

# 7-segment bitmask: top, top-right, bottom-right, bottom, bottom-left, top-left, middle
_SEGMENTS = {
    "0": (1, 1, 1, 1, 1, 1, 0),
    "1": (0, 1, 1, 0, 0, 0, 0),
    "2": (1, 1, 0, 1, 1, 0, 1),
    "3": (1, 1, 1, 1, 0, 0, 1),
    "4": (0, 1, 1, 0, 0, 1, 1),
    "5": (1, 0, 1, 1, 0, 1, 1),
    "6": (1, 0, 1, 1, 1, 1, 1),
    "7": (1, 1, 1, 0, 0, 0, 0),
    "8": (1, 1, 1, 1, 1, 1, 1),
    "9": (1, 1, 1, 1, 0, 1, 1),
}


def add_arena_assets(mj: ET.Element) -> None:
    asset = mj.find("asset")
    if asset is None:
        asset = ET.SubElement(mj, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="grid_tex",
        type="2d",
        builtin="checker",
        width="512",
        height="512",
        rgb1="0.20 0.23 0.27",
        rgb2="0.26 0.30 0.35",
        mark="edge",
        markrgb="0.58 0.66 0.76",
    )
    ET.SubElement(
        asset,
        "material",
        name="grid_mat",
        texture="grid_tex",
        texrepeat="2 2",
        texuniform="true",
        reflectance="0.08",
    )


def _add_box(
    world: ET.Element,
    name: str,
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    rgba: str,
    *,
    euler: tuple[float, float, float] | None = None,
    friction: str = "0.4 0.005 0.0001",
    priority: int = 1,
    visual_only: bool = False,
) -> None:
    attrs = {
        "name": name,
        "type": "box",
        "pos": f"{pos[0]:.6g} {pos[1]:.6g} {pos[2]:.6g}",
        "size": f"{size[0]:.6g} {size[1]:.6g} {size[2]:.6g}",
        "rgba": rgba,
    }
    if visual_only:
        attrs["contype"] = "0"
        attrs["conaffinity"] = "0"
    else:
        attrs["contype"] = "1"
        attrs["conaffinity"] = "2"
        attrs["friction"] = friction
        attrs["priority"] = str(priority)
    if euler is not None:
        attrs["euler"] = f"{euler[0]:.6g} {euler[1]:.6g} {euler[2]:.6g}"
    ET.SubElement(world, "geom", **attrs)


def _paint_number_on_ground(
    world: ET.Element,
    prefix: str,
    text: str,
    origin: tuple[float, float, float],
    *,
    digit_w: float = 0.28,
    digit_h: float = 0.50,
    stroke: float = 0.055,
) -> None:
    """Paint crisp non-colliding white 7-segment numbers flat on a friction pad."""
    cx0, cy0, z0 = origin
    spacing = digit_w * 1.45
    total_w = sum(0.14 if ch == "." else spacing for ch in text)
    cur_x = cx0 - 0.5 * total_w
    hw, hh = 0.5 * digit_w, 0.5 * digit_h
    hs = 0.5 * stroke
    for idx, ch in enumerate(text):
        if ch == ".":
            _add_box(
                world,
                f"{prefix}_dot_{idx}",
                (cur_x + 0.05, cy0 - hh + hs, z0),
                (hs, hs, 0.0008),
                "0.96 0.96 0.96 1",
                visual_only=True,
            )
            cur_x += 0.16
            continue
        segs = _SEGMENTS.get(ch)
        if not segs:
            cur_x += spacing
            continue
        cx = cur_x + hw
        geom_specs = [
            (0.0, +hh, hw, hs),
            (+hw, +0.5 * hh, hs, 0.5 * hh),
            (+hw, -0.5 * hh, hs, 0.5 * hh),
            (0.0, -hh, hw, hs),
            (-hw, -0.5 * hh, hs, 0.5 * hh),
            (-hw, +0.5 * hh, hs, 0.5 * hh),
            (0.0, 0.0, hw, hs),
        ]
        for s_idx, (active, (dx, dy, sx, sy)) in enumerate(zip(segs, geom_specs)):
            if active:
                _add_box(
                    world,
                    f"{prefix}_d{idx}_s{s_idx}",
                    (cx + dx, cy0 + dy, z0),
                    (sx, sy, 0.0008),
                    "0.96 0.96 0.96 1",
                    visual_only=True,
                )
        cur_x += spacing


def _write_cobblestone_hfield(
    path: Path,
    *,
    rx: float,
    ry: float,
    cobble_radius: float,
    seed: int,
    nrow: int = 100,
    ncol: int = 180,
) -> None:
    """Generate a continuous rounded-dome cobblestone heightfield with smooth edge taper to 0."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(-rx, rx, ncol, dtype=np.float64)
    ys = np.linspace(-ry, ry, nrow, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    z = np.zeros_like(gx)

    step = cobble_radius * 1.35
    cx_vals = np.arange(-rx + step * 0.5, rx - step * 0.4, step)
    cy_vals = np.arange(-ry + step * 0.5, ry - step * 0.4, step)
    for j, cy0 in enumerate(cy_vals):
        for cx0 in cx_vals:
            cx = cx0 + (0.45 * step if (j % 2) else 0.0) + float(rng.uniform(-0.22, 0.22)) * step
            cy = cy0 + float(rng.uniform(-0.22, 0.22)) * step
            rad = cobble_radius * float(rng.uniform(0.75, 1.20))
            amp = float(rng.uniform(0.55, 1.0))
            d2 = (gx - cx) ** 2 + (gy - cy) ** 2
            dome = amp * np.sqrt(np.maximum(0.0, 1.0 - d2 / (rad * rad)))
            z = np.maximum(z, dome)

    tx = np.clip((rx - np.abs(gx)) / max(0.30, cobble_radius * 1.5), 0.0, 1.0)
    ty = np.clip((ry - np.abs(gy)) / max(0.30, cobble_radius * 1.5), 0.0, 1.0)
    taper = 0.5 * (1.0 - np.cos(np.pi * np.minimum(tx, ty)))
    z = (z * taper).astype(np.float32)
    zmax = float(np.max(z))
    if zmax > 1e-6:
        z /= zmax

    path.write_bytes(struct.pack("<ii", nrow, ncol) + z.tobytes())


def populate_world_terrain(
    mj: ET.Element,
    world: ET.Element,
    *,
    scene: str,
    ground_friction: str,
    assets_dir: Path | None = None,
) -> None:
    add_arena_assets(mj)
    asset = mj.find("asset")
    # Large 160m x 160m grid-textured base ground (priority=1 -> exact 0.40 friction)
    ET.SubElement(
        world,
        "geom",
        name="ground",
        type="plane",
        size="80 80 0.1",
        material="grid_mat",
        contype="1",
        conaffinity="2",
        friction=ground_friction,
        priority="1",
    )
    if scene == "flat":
        return

    # 1. Spacious Multi-Friction Color Zones (+Y sector, y = +8.5, each 6.0m x 5.0m)
    friction_zones = [
        ("zone_low_fric_022", (-7.5, 8.5, 0.001), (3.0, 2.5, 0.001), "0.88 0.16 0.16 1", "0.22 0.002 0.0001", "0.22"),
        ("zone_med_fric_045", (0.0, 8.5, 0.001), (3.0, 2.5, 0.001), "0.90 0.68 0.15 1", "0.45 0.005 0.0001", "0.45"),
        ("zone_high_fric_110", (7.5, 8.5, 0.001), (3.0, 2.5, 0.001), "0.16 0.72 0.36 1", "1.10 0.008 0.0002", "1.10"),
    ]
    for zname, pos, sz, rgba, fric, label in friction_zones:
        _add_box(world, zname, pos, sz, rgba, friction=fric, priority=1)
        _paint_number_on_ground(world, f"lbl_{zname}", label, (pos[0], pos[1] - sz[1] + 0.45, 0.0025))

    # 2. Spacious 20cm & 40cm Steps (+X sector, same friction as main ground)
    # 20cm step platform (4m x 4m)
    _add_box(world, "step_20cm", (8.0, 4.5, 0.10), (2.0, 2.0, 0.10), "0.35 0.55 0.85 1", friction=ground_friction)
    # 40cm step platform (4m x 4m)
    _add_box(world, "step_40cm", (8.0, -4.5, 0.20), (2.0, 2.0, 0.20), "0.28 0.42 0.78 1", friction=ground_friction)
    # Two-tier 20cm -> 40cm staircase (centered at y=0, well separated)
    _add_box(world, "stair_20cm", (15.5, 0.0, 0.10), (2.0, 2.2, 0.10), "0.42 0.62 0.88 1", friction=ground_friction)
    _add_box(world, "stair_40cm", (19.5, 0.0, 0.20), (2.0, 2.2, 0.20), "0.24 0.40 0.72 1", friction=ground_friction)

    # 3. Continuous Up-Ramp -> Flat Top -> Down-Ramp Slopes (-X sector, same friction as main ground)
    # 6.0 m lateral spacing leaves wide open air on both left & right sides to drop/fly off!
    slopes = [
        ("slope_10deg", -6.0, -6.0, 10.0, "0.45 0.75 0.65 1"),
        ("slope_18deg", -6.0, 0.0, 18.0, "0.35 0.65 0.75 1"),
        ("slope_25deg", -6.0, 6.0, 25.0, "0.55 0.50 0.82 1"),
    ]
    for sname, x0, yc, deg, rgba in slopes:
        ang = math.radians(deg)
        ramp_len = 2.6
        top_half_len = 1.4
        half_w = 1.0
        half_t = 0.03
        # Up ramp (rising toward -X)
        cx_up = x0 - 0.5 * ramp_len * math.cos(ang) - half_t * math.sin(ang)
        cz_up = 0.5 * ramp_len * math.sin(ang) - half_t * math.cos(ang)
        _add_box(
            world,
            f"{sname}_up",
            (cx_up, yc, cz_up),
            (0.5 * ramp_len, half_w, half_t),
            rgba,
            euler=(0.0, ang, 0.0),
            friction=ground_friction,
        )
        # Flat top plateau (open left/right edges for dropping off!)
        top_x_start = x0 - ramp_len * math.cos(ang)
        top_z = ramp_len * math.sin(ang)
        top_cx = top_x_start - top_half_len
        _add_box(
            world,
            f"{sname}_top",
            (top_cx, yc, top_z - half_t),
            (top_half_len, half_w, half_t),
            rgba,
            friction=ground_friction,
        )
        # Continuous down ramp (descending back to z=0 toward -X)
        top_x_end = top_x_start - 2.0 * top_half_len
        cx_dn = top_x_end - 0.5 * ramp_len * math.cos(ang) + half_t * math.sin(ang)
        cz_dn = 0.5 * ramp_len * math.sin(ang) - half_t * math.cos(ang)
        _add_box(
            world,
            f"{sname}_down",
            (cx_dn, yc, cz_dn),
            (0.5 * ramp_len, half_w, half_t),
            rgba,
            euler=(0.0, -ang, 0.0),
            friction=ground_friction,
        )

    # 4. 5cm Wooden Hurdle Strips (+X/+Y clear lane at x=12..22, y=-9.5, slightly higher friction 0.55)
    for k in range(6):
        wx = 10.0 + k * 2.0
        _add_box(
            world,
            f"wood_strip_5cm_{k}",
            (wx, -9.5, 0.025),
            (0.06, 2.0, 0.025),
            "0.68 0.46 0.24 1",
            friction="0.55 0.005 0.0001",
            priority=1,
        )

    # 5. Spacious Continuous Cobblestone Patches (-Y sector, same friction as main ground)
    if assets_dir is not None:
        cobble_specs = [
            ("cobble_small", (0.0, -7.5, 0.0), 4.5, 1.5, 0.04, 0.15, "0.65 0.66 0.52 1", 101),
            ("cobble_medium", (0.0, -12.0, 0.0), 4.5, 1.5, 0.08, 0.24, "0.58 0.56 0.46 1", 202),
            ("cobble_large", (0.0, -16.5, 0.0), 4.5, 1.5, 0.13, 0.32, "0.50 0.46 0.40 1", 303),
        ]
        for cname, pos, rx, ry, height_m, radius_m, rgba, seed in cobble_specs:
            hfile = assets_dir / f"{cname}.bin"
            _write_cobblestone_hfield(hfile, rx=rx, ry=ry, cobble_radius=radius_m, seed=seed)
            ET.SubElement(
                asset,
                "hfield",
                name=cname,
                file=f"assets/{cname}.bin",
                size=f"{rx:.6g} {ry:.6g} {height_m:.6g} 0.01",
            )
            ET.SubElement(
                world,
                "geom",
                name=cname,
                type="hfield",
                hfield=cname,
                pos=f"{pos[0]:.6g} {pos[1]:.6g} {pos[2]:.6g}",
                rgba=rgba,
                contype="1",
                conaffinity="2",
                friction=ground_friction,
                priority="1",
            )
