"""Pose keyframes and hand/foot targets: poses the character must reach at given frames.

A request carries {"joints": [names], "poses": [{"frame", "limbs", "root", "rot"}]}.
"rot" holds one global quaternion (w, x, y, z) per joint, relative to the rig's rest pose, and
"root" the hips position in meters. "limbs" is null for the whole body, or a list from LIMBS.
"""

from __future__ import annotations

import numpy as np

LIMBS = ("LeftHand", "RightHand", "LeftFoot", "RightFoot")
MAX_POSES = 20  # Kimodo is trained on fewer than 20 constrained frames
MAX_SPEED = 7.0  # m/s


class TargetError(ValueError):
    pass


def quats_to_matrices(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def parse_targets(raw, num_frames):
    """Validate the request part. Returns None, or a dict sorted by frame."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("poses"), list) \
            or not isinstance(raw.get("joints"), list):
        raise TargetError("'targets' must be an object with 'joints' and 'poses' lists")
    joints, poses = [str(j) for j in raw["joints"]], raw["poses"]
    if not poses:
        return None
    if len(poses) > MAX_POSES:
        raise TargetError(f"Too many targets in one clip ({len(poses)}, the limit is {MAX_POSES})")
    out = []
    for p in poses:
        try:
            frame = int(p["frame"])
            limbs = None if p.get("limbs") is None else [str(x) for x in p["limbs"]]
            root = np.array(p["root"], dtype=np.float64)
            rot = np.array(p["rot"], dtype=np.float64)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise TargetError(f"Broken target: {exc}")
        if not 0 <= frame < num_frames:
            raise TargetError(f"Target frame {frame} is outside the clip (0 to {num_frames - 1})")
        if limbs is not None and (not limbs or any(x not in LIMBS for x in limbs)):
            raise TargetError(f"'limbs' must be null or name some of {', '.join(LIMBS)}")
        if root.shape != (3,) or rot.shape != (len(joints), 4) or not np.isfinite(root).all() \
                or not np.isfinite(rot).all() or (np.linalg.norm(rot, axis=1) < 1e-6).any():
            raise TargetError("A target needs a 'root' position and one 'rot' quaternion per joint")
        out.append((frame, limbs, root, quats_to_matrices(rot)))
    out.sort(key=lambda t: t[0])
    frames = [t[0] for t in out]
    if len(set(frames)) != len(frames):
        raise TargetError("Two targets are on the same frame. Move one, or use one target for both limbs")
    return {"joints": joints, "frames": np.array(frames), "limbs": [t[1] for t in out],
            "root": np.stack([t[2] for t in out]), "grot": np.stack([t[3] for t in out])}


def target_locals(targets, names, parents):
    """(K, J, 3, 3) rotations relative to the parent joint, in the skeleton's joint order."""
    missing = [n for n in names if n not in targets["joints"]]
    if missing:
        raise TargetError(f"The targets have no rotation for {', '.join(missing[:3])}. Were they made for another rig?")
    grot = targets["grot"][:, [targets["joints"].index(n) for n in names]]
    return np.stack([grot[:, j] if p < 0 else np.swapaxes(grot[:, p], -1, -2) @ grot[:, j]
                     for j, p in enumerate(parents)], axis=1)


def bend_to(xz, frames, goals):
    """Shift a per-frame ground track so that it passes `goals` at `frames`, smoothly in between.

    The first and last frame keep their place unless they have a goal of their own.
    """
    n = len(xz)
    keys = {0: np.zeros(2), n - 1: np.zeros(2)}
    keys.update({int(f): g - xz[f] for f, g in zip(frames, goals)})
    order = sorted(keys)
    out = xz.copy()
    for a, b in zip(order[:-1], order[1:]):
        u = np.linspace(0.0, 1.0, b - a + 1)[:, None]
        out[a:b + 1] = xz[a:b + 1] + keys[a] + (keys[b] - keys[a]) * u * u * (3 - 2 * u)
    return out


def reach_warnings(targets, start_xz, fps):
    """Targets nobody could reach in time. start_xz is where the clip begins."""
    out, at, where = [], -1, start_xz
    for f, goal in zip(targets["frames"], targets["root"][:, [0, 2]]):
        dist, secs = float(np.linalg.norm(goal - where)), (f - at) / fps
        if dist > 0.15 and dist / secs > MAX_SPEED:
            out.append(f"The target at {f / fps:.1f} s is {dist:.1f} m away with only {secs:.1f} s to get there")
        at, where = f, goal
    return out
