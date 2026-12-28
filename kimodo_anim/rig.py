"""Build a Blender armature from a BVH hierarchy (the Kimodo skeleton)."""

from __future__ import annotations

import bpy
import numpy as np
from mathutils import Vector

from .bvh import AXIS_BVH_TO_BLENDER

RIG_FLAG = "kimodo_rig"


def is_kimodo_rig(obj):
    return obj is not None and obj.type == 'ARMATURE' and bool(obj.get(RIG_FLAG))


def auto_scale(bvh):
    """Kimodo exports meters; fall back to centimeters if the skeleton is huge."""
    rest = bvh.rest_positions()
    height = float(rest[:, 1].max() - rest[:, 1].min()) if len(rest) else 0.0
    return 0.01 if height > 10.0 else 1.0


def _normalized(v, fallback):
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else np.asarray(fallback, dtype=np.float64)


def _bone_tails(bvh, heads, scale):
    """Pick a tail per joint: toward the child that best continues the chain."""
    up = np.array([0.0, 0.0, 1.0])
    tails = np.zeros_like(heads)
    connect = [False] * len(heads)
    for i, joint in enumerate(bvh.joints):
        p = joint.parent
        incoming = heads[i] - heads[p] if p >= 0 else up
        hint = _normalized(incoming, up)
        if joint.children and all(bvh.has_position_channels(c) for c in joint.children):
            # Wrapper joint (Kimodo's "Root" above "Hips"): its child moves freely, so draw a
            # short bone on the ground pointing forward instead of one reaching up to the child.
            tails[i] = heads[i] + np.array([0.0, -0.25, 0.0])
            continue
        candidates = [c for c in joint.children if np.linalg.norm(heads[c] - heads[i]) > 1e-4]
        if candidates:
            best = max(candidates, key=lambda c: float(np.dot(_normalized(heads[c] - heads[i], hint), hint)))
            tails[i] = heads[best]
            # Blender ignores location keys on connected bones, so joints that move stay free.
            connect[best] = not bvh.has_position_channels(best)
            continue
        if joint.end_site is not None:
            end = AXIS_BVH_TO_BLENDER @ (np.asarray(joint.end_site) * scale)
            if np.linalg.norm(end) > 1e-4:
                tails[i] = heads[i] + end
                continue
        length = 0.5 * np.linalg.norm(incoming) if p >= 0 else 0.1
        tails[i] = heads[i] + hint * max(length, 0.03)
    return tails, connect


def build_rig(context, bvh, name="Kimodo_Rig", scale=1.0, location=(0.0, 0.0, 0.0)):
    """Create an armature whose bones match the BVH joints (names and rest pose)."""
    heads = (bvh.rest_positions() * scale) @ AXIS_BVH_TO_BLENDER.T
    tails, connect = _bone_tails(bvh, heads, scale)

    arm = bpy.data.armatures.new(name)
    arm.display_type = 'OCTAHEDRAL'
    obj = bpy.data.objects.new(name, arm)
    obj.location = location
    obj.show_in_front = True
    context.collection.objects.link(obj)

    for other in context.selected_objects:
        other.select_set(False)
    context.view_layer.objects.active = obj
    obj.select_set(True)

    bpy.ops.object.mode_set(mode='EDIT')
    try:
        edit_bones = []
        for i, joint in enumerate(bvh.joints):
            eb = arm.edit_bones.new(joint.name)
            eb.head = Vector(heads[i])
            tail = tails[i]
            if np.linalg.norm(tail - heads[i]) < 1e-4:
                tail = heads[i] + np.array([0.0, 0.0, 0.05])
            eb.tail = Vector(tail)
            eb.roll = 0.0
            if joint.parent >= 0:
                eb.parent = edit_bones[joint.parent]
                eb.use_connect = connect[i] and np.allclose(edit_bones[joint.parent].tail, eb.head, atol=1e-5)
            edit_bones.append(eb)
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')

    for pb in obj.pose.bones:
        pb.rotation_mode = 'QUATERNION'
        try:
            if pb.name.lower().startswith("left"):
                pb.bone.color.palette = 'THEME04'
            elif pb.name.lower().startswith("right"):
                pb.bone.color.palette = 'THEME01'
        except AttributeError:
            pass

    obj[RIG_FLAG] = True
    obj["kimodo_scale"] = float(scale)
    obj["kimodo_joint_count"] = len(bvh.joints)
    return obj


def reset_pose(obj):
    for pb in obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
