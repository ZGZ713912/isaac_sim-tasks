"""Build a simulator-only collision variant from V3.2 CAD without changing V31 dynamics."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

BUNDLE = Path(__file__).resolve().parents[1] / "model/wheel_leg_v2.0.2/friction_v1/isaac"
STL = np.dtype([("normal", "<3f4"), ("tri", "<9f4"), ("attr", "<u2")])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clipped(tri, axis, plane, sign):
    """Clip each crossing triangle exactly and triangulate the resulting polygons."""
    inside = sign * (tri[:, :, axis] - plane) >= 0
    n = inside.sum(1)
    parts = [tri[n == 3]]
    for count in (1, 2):
        sel = n == count
        if not sel.any():
            continue
        k = (inside[sel] == (count == 1)).argmax(1)
        a, b, c = (tri[sel, (k + j) % 3] for j in range(3))
        def cut(x):
            return a + (x - a) * ((plane - a[:, axis]) / (x[:, axis] - a[:, axis]))[:, None]
        p, q = cut(b), cut(c)
        if count == 1:
            parts.append(np.stack([a, p, q], 1))
        else:
            parts.extend([np.stack([b, c, p], 1), np.stack([p, c, q], 1)])
    return np.concatenate(parts)


def hulls(tri, limit):
    pts = tri.reshape(-1, 3)
    size = np.ptp(pts, axis=0)
    axis = np.argmax(size / limit)
    if size[axis] > limit[axis]:
        plane = pts[:, axis].min() + size[axis] * .5
        for sign in (-1, 1):
            yield from hulls(clipped(tri, axis, plane, sign), limit)
        return
    pts = np.unique(pts.round(7), axis=0)
    if len(pts) < 4 or np.linalg.matrix_rank(pts - pts[0], tol=1e-6) < 3:
        return
    shape = ConvexHull(pts)
    if shape.volume < 1e-10:
        return
    pts = pts[shape.vertices]
    # Select the most underrepresented support point until the PhysX vertex budget.
    anchors = np.unique(np.r_[pts.argmin(0), pts.argmax(0)])
    if len(pts) > 64:
        indices = list(anchors)
        for axis in np.linalg.svd(pts-pts.mean(0), full_matrices=False)[2]:
            indices.extend([(pts @ axis).argmax(), (pts @ axis).argmin()])
        indices = list(set(indices))
        while len(indices) < 64:
            eq = ConvexHull(pts[indices]).equations
            error = (pts @ eq[:, :3].T + eq[:, 3]).max(1)
            if error.max() < .0002:
                break
            indices.append(error.argmax())
        pts = pts[indices]
    shape = ConvexHull(pts)
    f = shape.simplices.copy()
    a, b, c = pts[f].transpose(1, 0, 2)
    flip = (np.cross(b-a, c-a)*shape.equations[:, :3]).sum(1) < 0
    f[flip] = f[flip, ::-1]
    err = np.maximum(0., (tri.reshape(-1,3) @ shape.equations[:, :3].T
                          + shape.equations[:, 3]).max())
    yield pts, f, float(err)


def mesh(i, pts, faces):
    points = ", ".join("(%g, %g, %g)" % tuple(x) for x in pts)
    return f'''        def Mesh "TerrainCollision_{i:03}" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxConvexHullCollisionAPI"]
        )
        {{
            int[] faceVertexCounts = {[3] * len(faces)}
            int[] faceVertexIndices = {faces.ravel().tolist()}
            uniform token physics:approximation = "convexHull"
            bool physics:collisionEnabled = 1
            custom int physxConvexHullCollision:hullVertexLimit = 64
            point3f[] points = [{points}]
            uniform token subdivisionScheme = "none"
            token visibility = "invisible"
        }}
'''


def build(urdf, output):
    root = ElementTree.parse(urdf)
    text = (BUNDLE / 'robot.usda').read_text()
    source = re.compile(r'        def Mesh "(?:Source)?Collision_\d+".*?\n        }\n', re.S)
    assert len(source.findall(text)) == 78
    info = {}
    occluded = []
    for link in root.findall("link"):
        name = link.get("name")
        if name in ("L_link3", "R_link3"):
            continue
        path = urdf.parents[1] / "meshes" / (name + ".STL")
        if sha(path) != sha(BUNDLE / "meshes" / (name + ".stl")):
            raise ValueError(f"Unexpected V3.2 mesh {name}")
        orig = link.find("collision/origin")
        rot = Rotation.from_euler("xyz", np.fromstring(orig.get("rpy"), sep=" "))
        data = np.fromfile(path, dtype=STL, offset=84)["tri"]
        tri = (rot.apply(data.reshape(-1, 3)) + np.fromstring(orig.get("xyz"), sep=" ")).reshape(-1, 3, 3)
        if name == "M_link2":
            # Static obstruction on the pitch link moves rigidly with the camera.
            import trimesh
            obj = trimesh.Trimesh(tri.reshape(-1, 3), np.arange(tri.size//3).reshape(-1, 3), process=False)
            u, v = np.meshgrid((1-(np.arange(48)+.5)/24)*np.tan(np.deg2rad(45.3/2)),
                               (1-(np.arange(64)+.5)/32)*np.tan(np.deg2rad(67.9/2)))
            rays = Rotation.from_euler("y", 20, degrees=True).apply(
                np.stack((np.ones_like(u), u, v), -1).reshape(-1, 3))
            lens = np.array([.109200492883, .042700172082, .030720127547])
            for i in range(0, len(rays), 32):
                hit = obj.ray.intersects_any(np.tile(lens, (32, 1)), rays[i:i+32])
                occluded.extend((i+np.flatnonzero(hit)).tolist())
        limit = {"base_link": [.09,.09,.14], "M_link1": [.1,.1,.1], "M_link2": [.09,.09,.1]}.get(
            name, [.075]*3)
        pieces = list(hulls(tri, np.asarray(limit)))
        if not pieces:
            raise ValueError(f"Empty body {name}")
        pts = np.concatenate([p for p, _, _ in pieces])
        info[name] = dict(parts=len(pieces), bounds=[pts.min(0).tolist(), pts.max(0).tolist()],
                          source_sha256=sha(path), max_plane_error_m=max(e for _, _, e in pieces))
        start = text.index(f'    def Xform "{name}"')
        end = text.index('\n    }', start)
        old = text[start:end+1]
        if not source.search(old):
            raise ValueError(name)
        replacement = ''.join(mesh(i, p, f) for i, (p, f, _) in enumerate(pieces))
        text = text[:start] + source.sub('', old) + replacement + text[end+1:]
    assert len(info) == 19 and 'SourceCollision_' not in text
    output.mkdir(parents=True, exist_ok=False)
    (output / "meshes").symlink_to(BUNDLE / "meshes", target_is_directory=True)
    robot = output / "robot.usda"
    robot.write_text(text)
    report = dict(occluded=occluded, bodies=info, v31_sha256=sha(BUNDLE / 'robot.usda'), usd_sha256=sha(robot),
                  urdf_sha256=sha(urdf), hulls=sum(item['parts'] for item in info.values()))
    (output / "geometry.json").write_text(json.dumps(report, indent=2))
    print(report['hulls'], report['usd_sha256'])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("urdf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.urdf, args.output)
