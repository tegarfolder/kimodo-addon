"""Ground paths: Blender curves the character follows.

Kimodo's ground plane is (x, z) with Y up; in the rig's space that is (x, -y).
"""

from __future__ import annotations

import functools
import json

import bpy
import numpy as np
from mathutils import Vector

from . import nla

WALK_SPEED = 1.2  # m/s, used for the length of a new path


class PathError(RuntimeError):
    pass


def curve_points(obj):
    """World-space points along the curve's first spline."""
    if obj is None or obj.type != 'CURVE':
        raise PathError("Pick a curve for the path (or click New Path)")
    obj.update_from_editmode()
    # Convert a plain copy: bevels would turn the line into a tube.
    data = obj.data.copy()
    temp = None
    try:
        while len(data.splines) > 1:
            data.splines.remove(data.splines[-1])
        if not data.splines:
            raise PathError(f"The path '{obj.name}' has no points")
        data.bevel_mode = 'ROUND'
        data.bevel_depth = data.extrude = data.offset = 0.0
        data.bevel_factor_start, data.bevel_factor_end = 0.0, 1.0
        data.resolution_u = max(data.resolution_u, 24)
        data.splines[0].resolution_u = max(data.splines[0].resolution_u, 24)
        cyclic = data.splines[0].use_cyclic_u
        temp = bpy.data.objects.new("kimodo_path_tmp", data)
        mesh = temp.to_mesh()
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        temp.to_mesh_clear()
    finally:
        if temp is not None:
            bpy.data.objects.remove(temp)
        bpy.data.curves.remove(data)
    pts = co.reshape(-1, 3).astype(np.float64)
    if len(pts) < 2:
        raise PathError(f"The path '{obj.name}' needs at least two points")
    if cyclic:
        pts = np.concatenate([pts, pts[:1]])
    m = np.array(obj.matrix_world)
    return pts @ m[:3, :3].T + m[:3, 3]


def point_at(obj, fraction):
    """World position and direction at a fraction (0 to 1) of the path's length."""
    pts = curve_points(obj)
    pts[:, 2] = 0.0
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    at = min(max(fraction, 0.0), 1.0) * s[-1]
    i = min(max(int(np.searchsorted(s, at)) - 1, 0), len(seg) - 1)
    d = pts[i + 1] - pts[i]
    return pts[i] + d * ((at - s[i]) / max(seg[i], 1e-9)), d


def approx_length(obj):
    """Path length in meters without creating data, so panels can show it."""
    if obj is None or obj.type != 'CURVE' or not obj.data.splines:
        return 0.0
    return obj.data.splines[0].calc_length() * obj.matrix_world.median_scale


def pace(speed):
    for limit, name in ((0.3, "very slow"), (1.8, "walk"), (3.0, "jog"), (7.0, "run")):
        if speed < limit:
            return name
    return "too fast"


def payload(rig, obj, face):
    """The path in the rig's own space, as the server expects it."""
    inv = np.array(rig.matrix_world.inverted())
    pts = curve_points(obj) @ inv[:3, :3].T + inv[:3, 3]
    if len(pts) > 4000:
        pts = pts[np.linspace(0, len(pts) - 1, 4000).astype(int)]
    return {"points": [[round(float(p[0]), 4), round(float(-p[1]), 4)] for p in pts], "face": bool(face)}


def character_start(rig, tail):
    """World position and facing of the character where the next clip starts."""
    pos, fwd = Vector((0.0, 0.0, 0.0)), Vector((0.0, -1.0, 0.0))
    if tail:
        x, _, z = tail["smooth_root_pos"][-3:]
        c, s = tail["global_root_heading"][-2:]
        pos, fwd = Vector((x, -z, 0.0)), Vector((s, -c, 0.0))
    m = rig.matrix_world
    return m @ pos, (m.to_3x3() @ fwd).normalized()


def previous_tail(rig, start):
    """(tail, strip name) of the clip that ends before `start`, or (None, "")."""
    prev = nla.previous_strip(rig, start)
    if prev is None or prev.action is None or nla.TAIL_KEY not in prev.action:
        return None, ""
    try:
        return json.loads(prev.action[nla.TAIL_KEY]), prev.name
    except (TypeError, ValueError):
        return None, ""


@functools.lru_cache(maxsize=32)
def _hips_height(raw):
    try:
        tail = json.loads(raw)
        return float(tail["posed_joints"][-3 * int(tail["joints"]) + 1])  # the hips are the first joint
    except (TypeError, ValueError, KeyError, IndexError):
        return None


def start_height(rig, start):
    """Height of the hips where the next clip continues, or None. Cheap enough for panels."""
    prev = nla.previous_strip(rig, start)
    raw = prev.action.get(nla.TAIL_KEY) if prev is not None and prev.action is not None else None
    return _hips_height(raw) if isinstance(raw, str) else None


def new_path(context, start, forward, length):
    """A straight three-point Bezier curve from the character forward, ready to bend."""
    data = bpy.data.curves.new("Kimodo_Path", 'CURVE')
    data.dimensions = '2D'  # keeps every point on the floor, however it is moved
    data.fill_mode = 'NONE'
    data.resolution_u = 24
    spline = data.splines.new('BEZIER')
    spline.bezier_points.add(2)
    for i, bp in enumerate(spline.bezier_points):
        bp.co = forward * (length * i / 2)
        bp.handle_left_type = bp.handle_right_type = 'AUTO'
    obj = bpy.data.objects.new("Kimodo_Path", data)
    obj.location = start
    obj.show_in_front = True
    obj.lock_location[2] = True
    obj.lock_rotation[0] = obj.lock_rotation[1] = True
    context.collection.objects.link(obj)
    for other in context.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    return obj
