"""Shared motion helpers for the Kimodo server: rotations, FK, BVH writing and
the "tail" payload used to continue one clip from the end of another.

Kimodo convention: Y up, +Z forward (the character faces +Z), +X is the
character's left, units are meters.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Rotations
# ---------------------------------------------------------------------------

def _stack_rot(rows):
    return np.stack([np.stack(r, axis=-1) for r in rows], axis=-2)


def rot_x(angle):
    a = np.asarray(angle, dtype=np.float64)
    c, s, z, o = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return _stack_rot([(o, z, z), (z, c, -s), (z, s, c)])


def rot_y(angle):
    a = np.asarray(angle, dtype=np.float64)
    c, s, z, o = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return _stack_rot([(c, z, s), (z, o, z), (-s, z, c)])


def rot_z(angle):
    a = np.asarray(angle, dtype=np.float64)
    c, s, z, o = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return _stack_rot([(c, -s, z), (s, c, z), (z, z, o)])


def rotmat_to_euler_zyx(rot):
    """Decompose R = Rz @ Ry @ Rx. Returns degrees ordered (z, y, x)."""
    r = np.asarray(rot, dtype=np.float64)
    sy = np.clip(-r[..., 2, 0], -1.0, 1.0)
    y = np.arcsin(sy)
    ok = np.cos(y) > 1e-6
    x = np.where(ok, np.arctan2(r[..., 2, 1], r[..., 2, 2]), np.arctan2(-r[..., 1, 2], r[..., 1, 1]))
    z = np.where(ok, np.arctan2(r[..., 1, 0], r[..., 0, 0]), 0.0)
    return np.degrees(np.stack([z, y, x], axis=-1))


def heading_from_root_rot(root_rot):
    """Facing angle around +Y: 0 = facing +Z, positive turns toward +X."""
    fwd = np.asarray(root_rot)[..., :, 2]
    return np.arctan2(fwd[..., 0], fwd[..., 2])


# ---------------------------------------------------------------------------
# Forward kinematics
# ---------------------------------------------------------------------------

def forward_kinematics(parents, offsets, local_rot, root_pos):
    """local_rot (T,J,3,3) relative to a world-aligned rest pose.

    Returns global rotations (T,J,3,3) and global positions (T,J,3).
    """
    local_rot = np.asarray(local_rot, dtype=np.float64)
    T, J = local_rot.shape[:2]
    grot = np.empty_like(local_rot)
    gpos = np.empty((T, J, 3), dtype=np.float64)
    for j in range(J):
        p = parents[j]
        if p < 0:
            grot[:, j] = local_rot[:, j]
            gpos[:, j] = root_pos
        else:
            grot[:, j] = grot[:, p] @ local_rot[:, j]
            gpos[:, j] = gpos[:, p] + np.einsum("tab,b->ta", grot[:, p], offsets[j])
    return grot, gpos


# ---------------------------------------------------------------------------
# BVH
# ---------------------------------------------------------------------------

def write_bvh(names, parents, offsets, local_rot, root_pos, fps, end_sites=None):
    """Write a BVH file (text).

    names/parents describe the hierarchy (parents[j] < j, root has -1).
    offsets (J,3): joint offset from its parent; for the root, its rest position.
    local_rot (T,J,3,3) relative to a rest pose where every joint frame is
    world aligned. root_pos (T,3) is the absolute root position per frame.
    """
    offsets = np.asarray(offsets, dtype=np.float64)
    local_rot = np.asarray(local_rot, dtype=np.float64)
    root_pos = np.asarray(root_pos, dtype=np.float64)
    J = len(names)
    children = [[] for _ in range(J)]
    for j, p in enumerate(parents):
        if p >= 0:
            children[p].append(j)

    lines = ["HIERARCHY"]
    order = []

    def emit(j, depth):
        ind = "\t" * depth
        lines.append(f"{ind}{'ROOT' if parents[j] < 0 else 'JOINT'} {names[j]}")
        lines.append(f"{ind}{{")
        o = offsets[j]
        lines.append(f"{ind}\tOFFSET {o[0]:.6f} {o[1]:.6f} {o[2]:.6f}")
        if parents[j] < 0:
            lines.append(f"{ind}\tCHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation")
        else:
            lines.append(f"{ind}\tCHANNELS 3 Zrotation Yrotation Xrotation")
        order.append(j)
        if children[j]:
            for c in children[j]:
                emit(c, depth + 1)
        else:
            e = end_sites[j] if end_sites is not None and end_sites[j] is not None else (0.0, 0.05, 0.0)
            lines.append(f"{ind}\tEnd Site")
            lines.append(f"{ind}\t{{")
            lines.append(f"{ind}\t\tOFFSET {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}")
            lines.append(f"{ind}\t}}")
        lines.append(f"{ind}}}")

    roots = [j for j, p in enumerate(parents) if p < 0]
    if len(roots) != 1:
        raise ValueError("BVH export needs exactly one root joint")
    emit(roots[0], 0)

    euler = rotmat_to_euler_zyx(local_rot)
    T = local_rot.shape[0]
    lines.append("MOTION")
    lines.append(f"Frames: {T}")
    lines.append(f"Frame Time: {1.0 / float(fps):.8f}")
    for t in range(T):
        vals = []
        for j in order:
            if parents[j] < 0:
                vals.extend(root_pos[t])
            vals.extend(euler[t, j])
        lines.append(" ".join(f"{v:.5f}" for v in vals))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Tail payload (continuation data stored on each generated Blender action)
# ---------------------------------------------------------------------------

def make_tail(engine, skeleton, fps, posed_joints, global_rot_mats, smooth_root_pos,
              global_root_heading, n):
    pj = np.asarray(posed_joints, dtype=np.float64)
    T, J = pj.shape[:2]
    n = int(max(1, min(n, T)))
    if global_root_heading is None:
        ang = heading_from_root_rot(np.asarray(global_rot_mats)[:, 0])
        global_root_heading = np.stack([np.cos(ang), np.sin(ang)], axis=-1)

    def pack(a):
        return np.round(np.asarray(a, dtype=np.float64)[-n:], 5).reshape(-1).tolist()

    return {
        "engine": engine,
        "skeleton": skeleton,
        "fps": float(fps),
        "n": n,
        "joints": int(J),
        "posed_joints": pack(pj),
        "global_rot_mats": pack(global_rot_mats),
        "smooth_root_pos": pack(smooth_root_pos),
        "global_root_heading": pack(global_root_heading),
    }


class TailError(ValueError):
    pass


def parse_tail(tail, skeleton):
    """Return (arrays or None, warning or None)."""
    if not tail:
        return None, None
    if not isinstance(tail, dict):
        raise TailError("'tail' must be an object")
    if tail.get("skeleton") != skeleton:
        return None, (
            f"Ignored continuation data made for skeleton '{tail.get('skeleton')}' "
            f"(this server uses '{skeleton}'). Spawn a new rig from this server."
        )
    try:
        n = int(tail["n"])
        J = int(tail["joints"])
    except (KeyError, TypeError, ValueError):
        raise TailError("'tail' is missing 'n' or 'joints'")
    if not (1 <= n <= 120 and 1 <= J <= 512):
        raise TailError("'tail' has an invalid size")

    def arr(key, shape):
        if key not in tail:
            raise TailError(f"'tail.{key}' is missing")
        a = np.asarray(tail[key], dtype=np.float32)
        if a.size != int(np.prod(shape)):
            raise TailError(f"'tail.{key}' has {a.size} values, expected {int(np.prod(shape))}")
        return a.reshape(shape)

    return {
        "n": n,
        "joints": J,
        "posed_joints": arr("posed_joints", (n, J, 3)),
        "global_rot_mats": arr("global_rot_mats", (n, J, 3, 3)),
        "smooth_root_pos": arr("smooth_root_pos", (n, 3)),
        "global_root_heading": arr("global_root_heading", (n, 2)),
    }, None
