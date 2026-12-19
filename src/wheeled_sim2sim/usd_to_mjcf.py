"""Generic full-vehicle USD -> MuJoCo MJCF converter with closed-chain formulation options.

Supports:
  - `connect6`: 6 spherical loop constraints (<equality><connect>) isomorphic to USD topology.
  - `tendon4`: 4 linkage loop constraints + <tendon><spatial> gas springs (eliminating spring bodies/slides).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from .arena import populate_world_terrain

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_ROOT = ROOT / ".codex" / "artifacts" / "mujoco_models"

SPRING_BODIES = frozenset({"LLL_link1", "LLL_link2", "RRR_link1", "RRR_link2"})
SPRING_JOINTS = frozenset({"LLL_joint2", "RRR_joint2", "L_spring_slide", "R_spring_slide"})
SPRING_CONSTRAINTS = frozenset({"L_spring_upper_mount", "R_spring_upper_mount"})


@dataclass(frozen=True)
class MjcfBuildResult:
    xml_path: Path
    meta_path: Path
    formulation: str
    usd_path: Path
    cache_dir: Path
    spring_free_length_m: dict[str, float]
    gimbal_joints: tuple[str, ...]


def _quat_wxyz_from_gf(q) -> np.ndarray:
    im = q.GetImaginary()
    return np.array([float(q.GetReal()), float(im[0]), float(im[1]), float(im[2])], dtype=np.float64)


def _mat4_from_pos_quat(pos: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_wxyz / np.linalg.norm(quat_wxyz)
    R = np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = pos
    return T


def _quat_wxyz_from_rot(R: np.ndarray) -> np.ndarray:
    tr = float(np.trace(R))
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def _mat4_from_gf(m: Gf.Matrix4d) -> np.ndarray:
    # USD GfMatrix4d uses row-vector multiplication (v * M), so transpose to column-vector convention.
    return np.array([[float(m[j][i]) for j in range(4)] for i in range(4)], dtype=np.float64)


def _fmt(arr) -> str:
    return " ".join(f"{float(v):.12g}" for v in arr)


def _axis_vec(axis_token: str) -> np.ndarray:
    if axis_token == "X":
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if axis_token == "Y":
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _axis_align_quat(axis_token: str) -> np.ndarray:
    if axis_token == "X":
        # Rotate +Z to +X: +90 deg around Y
        return np.array([np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0], dtype=np.float64)
    if axis_token == "Y":
        # Rotate +Z to +Y: -90 deg around X
        return np.array([np.sqrt(0.5), -np.sqrt(0.5), 0.0, 0.0], dtype=np.float64)
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _write_obj(path: Path, points: np.ndarray, counts: np.ndarray, indices: np.ndarray) -> None:
    lines = [f"v {float(p[0]):.9g} {float(p[1]):.9g} {float(p[2]):.9g}\n" for p in points]
    offset = 0
    for c in counts:
        c = int(c)
        poly = indices[offset:offset + c]
        offset += c
        for i in range(1, c - 1):
            lines.append(f"f {int(poly[0]) + 1} {int(poly[i]) + 1} {int(poly[i + 1]) + 1}\n")
    path.write_text("".join(lines), encoding="utf-8")


def _usd_cache_key(usd_path: Path, formulation: str, solref: str, solimp: str, ground_friction: str, scene: str) -> str:
    stage = Usd.Stage.Open(str(usd_path))
    h = hashlib.sha256()
    h.update(f"v9|{formulation}|{solref}|{solimp}|{ground_friction}|{scene}|".encode())
    for layer in stage.GetLayerStack():
        rp = Path(layer.realPath)
        if rp.is_file():
            h.update(rp.read_bytes())
    return h.hexdigest()[:16]


def convert_usd_to_mjcf(
    usd_path: str | Path,
    *,
    formulation: str = "connect6",
    cache_root: str | Path = DEFAULT_CACHE_ROOT,
    solref: str = "0.002 1",
    solimp: str = "0.95 0.99 0.001",
    ground_friction: str = "0.4 0.005 0.0001",
    scene: str = "flat",
    force_rebuild: bool = False,
) -> MjcfBuildResult:
    if formulation not in ("connect6", "tendon4"):
        raise ValueError(f"Unsupported closed-chain formulation: {formulation}")
    usd_path = Path(usd_path).resolve(strict=True)
    key = _usd_cache_key(usd_path, formulation, solref, solimp, ground_friction, scene)
    cache_dir = Path(cache_root).resolve() / f"{usd_path.parent.name}_{formulation}_{scene}_{key}"
    xml_path = cache_dir / "robot.xml"
    meta_path = cache_dir / "mjcf_meta.json"
    if xml_path.is_file() and meta_path.is_file() and not force_rebuild:
        meta = json.loads(meta_path.read_text())
        return MjcfBuildResult(
            xml_path=xml_path,
            meta_path=meta_path,
            formulation=formulation,
            usd_path=usd_path,
            cache_dir=cache_dir,
            spring_free_length_m=meta["spring_free_length_m"],
            gimbal_joints=tuple(meta["gimbal_joints"]),
        )

    assets_dir = cache_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.Open(str(usd_path))
    xform_cache = UsdGeom.XformCache()

    bodies: dict[str, dict] = {}
    tree_joints: list[dict] = []
    loop_constraints: list[dict] = []
    all_joints_by_name: dict[str, dict] = {}

    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            name = prim.GetName()
            mass_api = UsdPhysics.MassAPI(prim)
            mass = float(mass_api.GetMassAttr().Get() or 1e-3)
            com = mass_api.GetCenterOfMassAttr().Get()
            com_arr = np.array([float(com[0]), float(com[1]), float(com[2])]) if com is not None else np.zeros(3)
            diag = mass_api.GetDiagonalInertiaAttr().Get()
            diag_arr = np.array([max(1e-9, float(diag[i])) for i in range(3)]) if diag is not None else np.full(3, 1e-6)
            pa = mass_api.GetPrincipalAxesAttr().Get()
            pa_quat = _quat_wxyz_from_gf(pa) if pa is not None else np.array([1.0, 0.0, 0.0, 0.0])
            T_w_b = _mat4_from_gf(xform_cache.GetLocalToWorldTransform(prim))
            bodies[prim.GetPath().pathString] = {
                "name": name,
                "path": prim.GetPath().pathString,
                "prim": prim,
                "mass": mass,
                "com": com_arr,
                "diaginertia": diag_arr,
                "principal_axes": pa_quat,
                "T_w_b": T_w_b,
                "children_joints": [],
                "geoms": [],
            }

        elif prim.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(prim)
            b0_targets = j.GetBody0Rel().GetTargets()
            b1_targets = j.GetBody1Rel().GetTargets()
            if not b0_targets or not b1_targets:
                continue
            b0_path = str(b0_targets[0])
            b1_path = str(b1_targets[0])
            p0 = j.GetLocalPos0Attr().Get()
            p1 = j.GetLocalPos1Attr().Get()
            r0 = j.GetLocalRot0Attr().Get()
            r1 = j.GetLocalRot1Attr().Get()
            pos0 = np.array([float(p0[0]), float(p0[1]), float(p0[2])]) if p0 is not None else np.zeros(3)
            pos1 = np.array([float(p1[0]), float(p1[1]), float(p1[2])]) if p1 is not None else np.zeros(3)
            rot0 = _quat_wxyz_from_gf(r0) if r0 is not None else np.array([1.0, 0.0, 0.0, 0.0])
            rot1 = _quat_wxyz_from_gf(r1) if r1 is not None else np.array([1.0, 0.0, 0.0, 0.0])
            excl = bool(prim.GetAttribute("physics:excludeFromArticulation").Get())
            jtype = prim.GetTypeName()
            info = {
                "name": prim.GetName(),
                "type": jtype,
                "b0": b0_path,
                "b1": b1_path,
                "pos0": pos0,
                "pos1": pos1,
                "rot0": rot0,
                "rot1": rot1,
                "exclude": excl,
            }
            if jtype in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint"):
                axis_tok = str(prim.GetAttribute("physics:axis").Get() or "Z")
                lo = prim.GetAttribute("physics:lowerLimit").Get()
                hi = prim.GetAttribute("physics:upperLimit").Get()
                scale = np.pi / 180.0 if jtype == "PhysicsRevoluteJoint" else 1.0
                lo_v = float(lo) * scale if lo is not None and np.isfinite(lo) else -np.inf
                hi_v = float(hi) * scale if hi is not None and np.isfinite(hi) else np.inf
                info["axis_token"] = axis_tok
                info["range"] = (lo_v, hi_v) if (np.isfinite(lo_v) and np.isfinite(hi_v)) else None
            all_joints_by_name[info["name"]] = info
            if excl:
                loop_constraints.append(info)
            else:
                tree_joints.append(info)

    for jinfo in tree_joints:
        if jinfo["b0"] in bodies and jinfo["b1"] in bodies:
            bodies[jinfo["b0"]]["children_joints"].append(jinfo)

    # Extract visual & collision geoms for each rigid body
    mesh_assets: list[tuple[str, str]] = []
    for bpath, bdata in bodies.items():
        if formulation == "tendon4" and bdata["name"] in SPRING_BODIES:
            continue
        T_w_b_inv = np.linalg.inv(bdata["T_w_b"])
        stack = list(bdata["prim"].GetChildren())
        while stack:
            p = stack.pop(0)
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            stack = list(p.GetChildren()) + stack
            is_col = p.HasAPI(UsdPhysics.CollisionAPI)
            if is_col and p.GetAttribute("physics:collisionEnabled").Get() is False:
                continue
            T_w_p = _mat4_from_gf(xform_cache.GetLocalToWorldTransform(p))
            T_b_p = T_w_b_inv @ T_w_p
            gpos = T_b_p[:3, 3]
            gquat = _quat_wxyz_from_rot(T_b_p[:3, :3])

            if is_col and p.IsA(UsdGeom.Cylinder):
                cyl = UsdGeom.Cylinder(p)
                r = float(cyl.GetRadiusAttr().Get())
                h = float(cyl.GetHeightAttr().Get())
                ax = str(cyl.GetAxisAttr().Get() or "Z")
                T_align = _mat4_from_pos_quat(np.zeros(3), _axis_align_quat(ax))
                q_final = _quat_wxyz_from_rot((T_b_p @ T_align)[:3, :3])
                bdata["geoms"].append({
                    "kind": "cylinder",
                    "name": f"{bdata['name']}_{p.GetName()}",
                    "size": f"{r:.12g} {0.5 * h:.12g}",
                    "pos": gpos,
                    "quat": q_final,
                    "collision": True,
                })
            elif is_col and p.IsA(UsdGeom.Cube):
                sz = float(UsdGeom.Cube(p).GetSizeAttr().Get() or 1.0) * 0.5
                bdata["geoms"].append({
                    "kind": "box",
                    "name": f"{bdata['name']}_{p.GetName()}",
                    "size": f"{sz:.12g} {sz:.12g} {sz:.12g}",
                    "pos": gpos,
                    "quat": gquat,
                    "collision": True,
                })
            elif is_col and p.IsA(UsdGeom.Sphere):
                r = float(UsdGeom.Sphere(p).GetRadiusAttr().Get() or 0.05)
                bdata["geoms"].append({
                    "kind": "sphere",
                    "name": f"{bdata['name']}_{p.GetName()}",
                    "size": f"{r:.12g}",
                    "pos": gpos,
                    "quat": gquat,
                    "collision": True,
                })
            elif p.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(p)
                pts = mesh.GetPointsAttr().Get()
                cnts = mesh.GetFaceVertexCountsAttr().Get()
                idxs = mesh.GetFaceVertexIndicesAttr().Get()
                if pts is None or cnts is None or idxs is None or len(pts) == 0:
                    continue
                tag = "col" if is_col else "vis"
                mname = f"{bdata['name']}_{p.GetName()}_{tag}"
                obj_file = assets_dir / f"{mname}.obj"
                _write_obj(obj_file, np.asarray(pts, dtype=np.float64), np.asarray(cnts), np.asarray(idxs))
                mesh_assets.append((mname, f"assets/{mname}.obj"))
                bdata["geoms"].append({
                    "kind": "mesh",
                    "name": mname,
                    "mesh": mname,
                    "pos": gpos,
                    "quat": gquat,
                    "collision": is_col,
                })

    # Compute tendon4 pin-to-pin free length at q_slide=0
    spring_free_length_m: dict[str, float] = {}
    for side in ("L", "R"):
        up_name = f"{side}_spring_upper_mount"
        lo_name = f"{side * 3}_joint2"
        if up_name in all_joints_by_name and lo_name in all_joints_by_name:
            up_j = all_joints_by_name[up_name]
            lo_j = all_joints_by_name[lo_name]
            w_up = bodies[up_j["b0"]]["T_w_b"][:3, :3] @ up_j["pos0"] + bodies[up_j["b0"]]["T_w_b"][:3, 3]
            w_lo = bodies[lo_j["b0"]]["T_w_b"][:3, :3] @ lo_j["pos0"] + bodies[lo_j["b0"]]["T_w_b"][:3, 3]
            # Add the slide joint's nominal USD offset along its world axis to recover q_slide=0 free length
            slide_name = f"{side}_spring_slide"
            slide_offset = 0.0
            if slide_name in all_joints_by_name:
                sj = all_joints_by_name[slide_name]
                w_p0 = bodies[sj["b0"]]["T_w_b"][:3, :3] @ sj["pos0"] + bodies[sj["b0"]]["T_w_b"][:3, 3]
                w_p1 = bodies[sj["b1"]]["T_w_b"][:3, :3] @ sj["pos1"] + bodies[sj["b1"]]["T_w_b"][:3, 3]
                slide_offset = float(np.linalg.norm(w_p0 - w_p1))
            spring_free_length_m[side] = float(np.linalg.norm(w_up - w_lo)) + slide_offset

    # Build MJCF XML
    mj = ET.Element("mujoco", model=f"{usd_path.parent.name}_{formulation}")
    ET.SubElement(mj, "compiler", angle="radian", autolimits="true", inertiafromgeom="false", fusestatic="false")
    opt = ET.SubElement(
        mj,
        "option",
        timestep="0.0005",
        gravity="0 0 -9.81",
        integrator="implicitfast",
        solver="Newton",
        iterations="100",
        tolerance="1e-10",
        jacobian="dense",
    )
    ET.SubElement(opt, "flag", energy="enable")
    vis = ET.SubElement(mj, "visual")
    ET.SubElement(vis, "global", offwidth="1290", offheight="1290")
    ET.SubElement(vis, "map", znear="0.005")
    default = ET.SubElement(mj, "default")
    ET.SubElement(default, "joint", damping="0.002", armature="0", solreflimit="0.002 1", solimplimit="0.99 0.999 0.001")
    ET.SubElement(default, "geom", friction="0.5 0.005 0.0001", solref="0.004 1", solimp="0.95 0.99 0.001")

    asset = ET.SubElement(mj, "asset")
    for mname, rel in mesh_assets:
        ET.SubElement(asset, "mesh", name=mname, file=rel)

    world = ET.SubElement(mj, "worldbody")
    populate_world_terrain(mj, world, scene=scene, ground_friction=ground_friction, assets_dir=assets_dir)

    root_bpath = next((p for p, d in bodies.items() if d["name"] == "base_link"), next(iter(bodies)))
    gimbal_joints: list[str] = []

    def emit_body(parent_el: ET.Element, bpath: str, j_from_parent: dict | None) -> None:
        bd = bodies[bpath]
        if j_from_parent is None:
            pos = bd["T_w_b"][:3, 3]
            quat = _quat_wxyz_from_rot(bd["T_w_b"][:3, :3])
        else:
            T_b0_J0 = _mat4_from_pos_quat(j_from_parent["pos0"], j_from_parent["rot0"])
            T_b1_J1 = _mat4_from_pos_quat(j_from_parent["pos1"], j_from_parent["rot1"])
            T_b0_b1 = T_b0_J0 @ np.linalg.inv(T_b1_J1)
            pos = T_b0_b1[:3, 3]
            quat = _quat_wxyz_from_rot(T_b0_b1[:3, :3])

        bel = ET.SubElement(parent_el, "body", name=bd["name"], pos=_fmt(pos), quat=_fmt(quat))
        if j_from_parent is None:
            ET.SubElement(bel, "freejoint", name="floating_base")
        elif j_from_parent["type"] != "PhysicsFixedJoint":
            jname = j_from_parent["name"]
            if jname in ("M_joint1", "M_joint2"):
                gimbal_joints.append(jname)
            jtype_mj = "slide" if j_from_parent["type"] == "PhysicsPrismaticJoint" else "hinge"
            R_j1 = _mat4_from_pos_quat(np.zeros(3), j_from_parent["rot1"])[:3, :3]
            axis_local = R_j1 @ _axis_vec(j_from_parent["axis_token"])
            j_attrs = {
                "name": jname,
                "type": jtype_mj,
                "pos": _fmt(j_from_parent["pos1"]),
                "axis": _fmt(axis_local),
                "damping": "0" if jname in ("L_joint1", "R_joint1", "L_joint3", "R_joint3") else "0.002",
            }
            if j_from_parent["range"] is not None:
                j_attrs["limited"] = "true"
                j_attrs["range"] = _fmt(j_from_parent["range"])
            else:
                j_attrs["limited"] = "false"
            ET.SubElement(bel, "joint", **j_attrs)

        ET.SubElement(
            bel,
            "inertial",
            pos=_fmt(bd["com"]),
            quat=_fmt(bd["principal_axes"]),
            mass=f"{bd['mass']:.12g}",
            diaginertia=_fmt(bd["diaginertia"]),
        )

        for g in bd["geoms"]:
            if g["collision"]:
                attrs = {
                    "name": g["name"],
                    "type": g["kind"],
                    "pos": _fmt(g["pos"]),
                    "quat": _fmt(g["quat"]),
                    "contype": "2",
                    "conaffinity": "1",
                    "group": "3",
                    "rgba": "0.5 0.5 0.5 0",
                    "density": "0",
                }
                if g["kind"] == "mesh":
                    attrs["mesh"] = g["mesh"]
                else:
                    attrs["size"] = g["size"]
                ET.SubElement(bel, "geom", **attrs)
            else:
                ET.SubElement(
                    bel,
                    "geom",
                    name=g["name"],
                    type="mesh",
                    mesh=g["mesh"],
                    pos=_fmt(g["pos"]),
                    quat=_fmt(g["quat"]),
                    rgba="0.65 0.68 0.72 1",
                    contype="0",
                    conaffinity="0",
                    group="2",
                    density="0",
                )

        if formulation == "tendon4":
            for side in ("L", "R"):
                if bd["name"] == f"{side}_link1":
                    up_j = all_joints_by_name[f"{side}_spring_upper_mount"]
                    ET.SubElement(bel, "site", name=f"{side}_spring_upper", pos=_fmt(up_j["pos0"]), size="0.005")
                elif bd["name"] == f"{side}_link2":
                    lo_j = all_joints_by_name[f"{side * 3}_joint2"]
                    ET.SubElement(bel, "site", name=f"{side}_spring_lower", pos=_fmt(lo_j["pos0"]), size="0.005")

        if bd["name"] == "M_link2":
            # 68(H,Z) x 25(X) x 19(Y) mm vertical depth camera mounted flush in M_link2 +Y side recess,
            # pitched 20 deg downward (+20 deg around +Y axis).
            ET.SubElement(
                bel,
                "geom",
                name="mlink2_depth_cam_body",
                type="box",
                pos="0.0975 0.0427 0.035",
                euler="0 0.3490658504 0",
                size="0.0125 0.0095 0.034",
                rgba="0.90 0.18 0.18 1",
                contype="0",
                conaffinity="0",
                group="2",
                density="0",
            )
            ET.SubElement(
                bel,
                "camera",
                name="mlink2_depth_cam",
                mode="fixed",
                pos="0.1092 0.0427 0.03072",
                xyaxes="0 -1 0 0.3420201 0 0.9396926",
                fovy="67.9",
                resolution="800 1290",
            )

        for cj in bd["children_joints"]:
            if formulation == "tendon4" and (
                cj["name"] in SPRING_JOINTS or bodies[cj["b1"]]["name"] in SPRING_BODIES
            ):
                continue
            emit_body(bel, cj["b1"], cj)

    emit_body(world, root_bpath, None)

    # Equality constraints
    eq = ET.SubElement(mj, "equality")
    for lc in loop_constraints:
        if formulation == "tendon4" and lc["name"] in SPRING_CONSTRAINTS:
            continue
        b1_name = bodies[lc["b0"]]["name"]
        b2_name = bodies[lc["b1"]]["name"]
        ET.SubElement(
            eq,
            "connect",
            name=lc["name"],
            body1=b1_name,
            body2=b2_name,
            anchor=_fmt(lc["pos0"]),
            solref=solref,
            solimp=solimp,
        )

    if formulation == "tendon4":
        ten = ET.SubElement(mj, "tendon")
        for side in ("L", "R"):
            sp = ET.SubElement(ten, "spatial", name=f"{side}_gas_spring", width="0.008", rgba="0.2 0.5 0.8 1")
            ET.SubElement(sp, "site", site=f"{side}_spring_upper")
            ET.SubElement(sp, "site", site=f"{side}_spring_lower")

    ET.indent(mj, space="  ")
    xml_path.write_text(ET.tostring(mj, encoding="unicode", xml_declaration=True) + "\n", encoding="utf-8")
    meta = {
        "usd_path": str(usd_path),
        "formulation": formulation,
        "spring_free_length_m": spring_free_length_m,
        "gimbal_joints": gimbal_joints,
        "solref": solref,
        "solimp": solimp,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return MjcfBuildResult(
        xml_path=xml_path,
        meta_path=meta_path,
        formulation=formulation,
        usd_path=usd_path,
        cache_dir=cache_dir,
        spring_free_length_m=spring_free_length_m,
        gimbal_joints=tuple(gimbal_joints),
    )
