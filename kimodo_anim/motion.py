"""Turn a BVH clip into a Blender Action for a rig with matching bone names.

For every joint the BVH gives a world-space motion D = (posed transform) * (rest
transform)^-1. With B the bone's rest matrix in armature space and Dp the motion
of the nearest driven parent bone, the pose-bone basis is

    basis = B^-1 * Dp^-1 * D * B

which reproduces the BVH joint positions and orientations exactly, whatever
the bone rolls of the rig are.
"""

from __future__ import annotations

import bpy
import numpy as np

from .bvh import AXIS_BVH_TO_BLENDER, make_quaternions_continuous, matrices_to_quaternions

SLOT_NAME = "Kimodo"


class MotionError(RuntimeError):
    pass


def _bone_matrix(bone):
    m = np.array(bone.matrix_local, dtype=np.float64)
    return m[:3, :3], m[:3, 3]


def compute_bone_curves(rig, bvh, scale=1.0):
    """Return {bone_name: (quats (T,4), locs (T,3) or None)} and a list of BVH joints without a bone."""
    C = AXIS_BVH_TO_BLENDER
    grot, gpos = bvh.evaluate()
    rest = bvh.rest_positions()

    # World motion of each joint, expressed in Blender armature space.
    d_rot = np.einsum("ab,tjbc,dc->tjad", C, grot, C)
    d_trans = scale * np.einsum("ab,tjb->tja", C, gpos - np.einsum("tjab,jb->tja", grot, rest))

    joint_index = {j.name: i for i, j in enumerate(bvh.joints)}
    bones = rig.data.bones
    matched = [b for b in bones if b.name in joint_index]
    if not matched:
        raise MotionError("None of the rig's bones match the motion's joints. Spawn a new Kimodo rig.")
    missing = [j.name for j in bvh.joints if j.name not in bones]

    curves = {}
    T = bvh.num_frames
    for bone in matched:
        j = joint_index[bone.name]
        parent = bone.parent
        while parent is not None and parent.name not in joint_index:
            parent = parent.parent
        dj_r, dj_t = d_rot[:, j], d_trans[:, j]
        if parent is None:
            rel_r, rel_t = dj_r, dj_t
        else:
            p = joint_index[parent.name]
            dp_rt = np.swapaxes(d_rot[:, p], -1, -2)
            rel_r = dp_rt @ dj_r
            rel_t = np.einsum("tab,tb->ta", dp_rt, dj_t - d_trans[:, p])

        b_r, b_t = _bone_matrix(bone)
        basis_r = b_r.T @ rel_r @ b_r
        basis_t = np.einsum("ab,tb->ta", b_r.T, np.einsum("tab,b->ta", rel_r, b_t) + rel_t - b_t)

        quats = make_quaternions_continuous(matrices_to_quaternions(basis_r))
        keep_loc = parent is None or bvh.has_position_channels(j) or np.abs(basis_t).max() > 1e-4
        curves[bone.name] = (quats, basis_t if keep_loc else None)
    return curves, missing, T


def _new_action(name):
    action = bpy.data.actions.new(name)
    try:
        action.id_root = 'OBJECT'
    except (AttributeError, TypeError):
        pass
    if hasattr(action, "slots"):  # Blender 4.4+ layered actions
        slot = action.slots.new('OBJECT', SLOT_NAME)
        try:
            from bpy_extras.anim_utils import action_ensure_channelbag_for_slot
            fcurves = action_ensure_channelbag_for_slot(action, slot).fcurves
        except ImportError:
            layer = action.layers.new("Layer")
            strip = layer.strips.new(type='KEYFRAME')
            fcurves = strip.channelbag(slot, ensure=True).fcurves
        return action, slot, fcurves
    return action, None, action.fcurves


def _new_fcurve(fcurves, path, index, group):
    try:
        return fcurves.new(path, index=index, group_name=group)
    except TypeError:
        return fcurves.new(path, index=index, action_group=group)


def _write_curve(fcurves, path, index, group, frames, values):
    fc = _new_fcurve(fcurves, path, index, group)
    kp = fc.keyframe_points
    kp.add(len(frames))
    co = np.empty(2 * len(frames), dtype=np.float32)
    co[0::2] = frames
    co[1::2] = values
    kp.foreach_set("co", co)
    fc.update()
    return fc


def build_action(rig, bvh, name, scale=1.0, frame_start=1.0, scene_fps=None):
    """Create an Action with quaternion (and root location) keys for every matched bone."""
    curves, missing, T = compute_bone_curves(rig, bvh, scale)
    step = (scene_fps / bvh.fps) if scene_fps else 1.0
    frames = frame_start + np.arange(T, dtype=np.float64) * step

    action, slot, fcurves = _new_action(name)
    esc = bpy.utils.escape_identifier
    for bone_name, (quats, locs) in curves.items():
        base = f'pose.bones["{esc(bone_name)}"]'
        for i in range(4):
            _write_curve(fcurves, f"{base}.rotation_quaternion", i, bone_name, frames, quats[:, i])
        if locs is not None:
            for i in range(3):
                _write_curve(fcurves, f"{base}.location", i, bone_name, frames, locs[:, i])

    for pb in rig.pose.bones:
        if pb.name in curves:
            pb.rotation_mode = 'QUATERNION'
    return action, slot, {"frames": T, "missing": missing, "frame_end": float(frames[-1])}


def action_slot(action):
    """The slot to use when this action is put on a rig (Blender 4.4+), else None."""
    slots = getattr(action, "slots", None)
    if not slots:
        return None
    for s in slots:
        if getattr(s, "name_display", "") == SLOT_NAME:
            return s
    return slots[0]
