"""Build the character's body mesh sent by the server and bind it to the rig."""

from __future__ import annotations

import base64

import bpy
import numpy as np

from .bvh import AXIS_BVH_TO_BLENDER

BODY_FLAG = "kimodo_body"


class BodyError(RuntimeError):
    pass


def find_body(rig):
    return next((c for c in rig.children if c.type == 'MESH' and c.get(BODY_FLAG)), None)


def _array(data, key, dtype, width=None):
    try:
        a = np.frombuffer(base64.b64decode(data[key]), dtype=dtype)
        return a.reshape(-1, width) if width else a
    except (KeyError, TypeError, ValueError) as exc:
        raise BodyError(f"The server sent a broken body mesh ({key}: {exc})")


def _material():
    mat = bpy.data.materials.get("Kimodo Body")
    if mat is None:
        mat = bpy.data.materials.new("Kimodo Body")
        mat.diffuse_color = (0.55, 0.6, 0.68, 1.0)
        mat.roughness = 0.6
        mat.use_nodes = True
        node = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if node is not None:
            node.inputs["Base Color"].default_value = mat.diffuse_color
            node.inputs["Roughness"].default_value = 0.6
    return mat


def build_body(rig, data):
    """data: the 'body' part of a /rig answer, in meters, posed like the rig's rest pose."""
    verts = _array(data, "vertices", "<f4", 3) @ AXIS_BVH_TO_BLENDER.T
    faces = _array(data, "faces", "<i4", 3)
    wv, wj = _array(data, "weight_vertex", "<i4"), _array(data, "weight_joint", "<i4")
    ww = _array(data, "weight_value", "<f4")
    joints = list(data.get("joints", []))
    if not len(verts) or not len(faces) or not len(wv) == len(wj) == len(ww):
        raise BodyError("The server sent a broken body mesh")
    if faces.min() < 0 or faces.max() >= len(verts) or wv.min() < 0 or wv.max() >= len(verts) \
            or wj.min() < 0 or wj.max() >= len(joints):
        raise BodyError("The server sent a body mesh with invalid indices")
    used = [joints[j] for j in np.unique(wj)]
    lost = [n for n in used if n not in rig.data.bones]
    if lost:
        raise BodyError(f"The body does not fit this rig: no bone for {', '.join(lost[:3])}. Spawn a new rig")

    name = str(data.get("name", "Kimodo Body"))
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    mesh.update(calc_edges=True)
    mesh.validate()
    mesh.materials.append(_material())

    obj = bpy.data.objects.new(name, mesh)
    for col in rig.users_collection:
        col.objects.link(obj)
    order = np.argsort(wj, kind="stable")
    wv, wj, ww = wv[order], wj[order], ww[order]
    for j in np.unique(wj):
        group = obj.vertex_groups.new(name=joints[j])
        a, b = np.searchsorted(wj, [j, j + 1])
        for v, w in zip(wv[a:b].tolist(), ww[a:b].tolist()):
            group.add((v,), w, 'REPLACE')

    obj.parent = rig
    mod = obj.modifiers.new("Kimodo Rig", 'ARMATURE')
    mod.object = rig
    obj[BODY_FLAG] = True
    return obj
