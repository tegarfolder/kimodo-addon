"""Small BVH reader + forward kinematics (numpy only, no bpy).

BVH conventions used here (same as Blender's importer):
  * channels are applied in the order listed: "Zrotation Yrotation Xrotation"
    means R = Rz @ Ry @ Rx (degrees);
  * position channels hold the joint's absolute local position (the OFFSET is
    the rest position), so the root's position channels are world positions.
"""

from __future__ import annotations

import numpy as np

# Kimodo / BVH space is Y up, +Z forward. Blender is Z up and characters face -Y.
# Maps (x, y, z) -> (x, -z, y).
AXIS_BVH_TO_BLENDER = np.array([[1.0, 0.0, 0.0],
                                [0.0, 0.0, -1.0],
                                [0.0, 1.0, 0.0]])


class BVHError(ValueError):
    pass


class Joint:
    __slots__ = ("name", "parent", "offset", "channels", "end_site", "children", "chan_index")

    def __init__(self, name, parent):
        self.name = name
        self.parent = parent
        self.offset = np.zeros(3)
        self.channels = []
        self.end_site = None
        self.children = []
        self.chan_index = 0


class BVH:
    def __init__(self, joints, frames, frame_time):
        self.joints = joints
        self.frames = frames          # (T, C) float64
        self.frame_time = frame_time  # seconds

    @property
    def names(self):
        return [j.name for j in self.joints]

    @property
    def parents(self):
        return [j.parent for j in self.joints]

    @property
    def num_frames(self):
        return int(self.frames.shape[0])

    @property
    def fps(self):
        return 1.0 / self.frame_time if self.frame_time > 0 else 30.0

    def rest_positions(self):
        pos = np.zeros((len(self.joints), 3))
        for i, j in enumerate(self.joints):
            pos[i] = j.offset if j.parent < 0 else pos[j.parent] + j.offset
        return pos

    def has_position_channels(self, index):
        return any(c.endswith("position") for c in self.joints[index].channels)

    def evaluate(self):
        """Global rotations (T,J,3,3) and positions (T,J,3) for every frame."""
        T, J = self.num_frames, len(self.joints)
        grot = np.empty((T, J, 3, 3))
        gpos = np.empty((T, J, 3))
        for i, j in enumerate(self.joints):
            rot = np.broadcast_to(np.eye(3), (T, 3, 3)).copy()
            trans = np.broadcast_to(j.offset, (T, 3)).copy()
            for k, ch in enumerate(j.channels):
                v = self.frames[:, j.chan_index + k]
                if ch.endswith("rotation"):
                    rot = rot @ _axis_rot(ch[0], np.radians(v))
                elif ch.endswith("position"):
                    trans[:, "XYZ".index(ch[0])] = v
            if j.parent < 0:
                grot[:, i] = rot
                gpos[:, i] = trans
            else:
                p = j.parent
                grot[:, i] = grot[:, p] @ rot
                gpos[:, i] = gpos[:, p] + np.einsum("tab,tb->ta", grot[:, p], trans)
        return grot, gpos


def _axis_rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    if axis == "X":
        rows = ((o, z, z), (z, c, -s), (z, s, c))
    elif axis == "Y":
        rows = ((c, z, s), (z, o, z), (-s, z, c))
    else:
        rows = ((c, -s, z), (s, c, z), (z, z, o))
    return np.stack([np.stack(r, axis=-1) for r in rows], axis=-2)


_VALID_CHANNELS = {f"{a}{k}" for a in "XYZ" for k in ("position", "rotation")}


def parse_bvh(text):
    tokens = text.split()
    pos = 0

    def take():
        nonlocal pos
        if pos >= len(tokens):
            raise BVHError("Unexpected end of BVH data")
        tok = tokens[pos]
        pos += 1
        return tok

    def expect(word):
        tok = take()
        if tok != word:
            raise BVHError(f"Expected '{word}' but found '{tok}'")

    def floats(n):
        try:
            return np.array([float(take()) for _ in range(n)])
        except ValueError as exc:
            raise BVHError(f"Bad number in BVH: {exc}")

    expect("HIERARCHY")
    joints = []
    num_channels = 0

    def parse_joint(parent):
        nonlocal num_channels
        name = take()
        joint = Joint(name, parent)
        index = len(joints)
        joints.append(joint)
        if parent >= 0:
            joints[parent].children.append(index)
        expect("{")
        while True:
            tok = take()
            if tok == "OFFSET":
                joint.offset = floats(3)
            elif tok == "CHANNELS":
                n = int(take())
                joint.channels = [take() for _ in range(n)]
                bad = [c for c in joint.channels if c not in _VALID_CHANNELS]
                if bad:
                    raise BVHError(f"Unsupported BVH channel(s) {bad} on joint '{name}'")
                joint.chan_index = num_channels
                num_channels += n
            elif tok == "JOINT":
                parse_joint(index)
            elif tok == "End":
                expect("Site")
                expect("{")
                expect("OFFSET")
                joint.end_site = floats(3)
                expect("}")
            elif tok == "}":
                return
            else:
                raise BVHError(f"Unexpected token '{tok}' in joint '{name}'")

    expect("ROOT")
    parse_joint(-1)
    if pos < len(tokens) and tokens[pos] == "ROOT":
        raise BVHError("BVH files with several root joints are not supported")

    expect("MOTION")
    expect("Frames:")
    num_frames = int(take())
    expect("Frame")
    expect("Time:")
    frame_time = float(take())
    values = tokens[pos:pos + num_frames * num_channels]
    if len(values) < num_frames * num_channels:
        raise BVHError(f"BVH declares {num_frames} frames but contains fewer values")
    frames = np.array(values, dtype=np.float64).reshape(num_frames, num_channels) if num_channels else \
        np.zeros((num_frames, 0))
    if num_frames < 1:
        raise BVHError("BVH has no frames")
    return BVH(joints, frames, frame_time)


def matrices_to_quaternions(m):
    """(...,3,3) rotation matrices -> (...,4) quaternions (w, x, y, z)."""
    m = np.asarray(m, dtype=np.float64)
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    t = np.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22,
                  1 - m00 + m11 - m22, 1 - m00 - m11 + m22], axis=-1)
    cands = np.stack([
        np.stack([t[..., 0], m21 - m12, m02 - m20, m10 - m01], axis=-1),
        np.stack([m21 - m12, t[..., 1], m10 + m01, m02 + m20], axis=-1),
        np.stack([m02 - m20, m10 + m01, t[..., 2], m21 + m12], axis=-1),
        np.stack([m10 - m01, m02 + m20, m21 + m12, t[..., 3]], axis=-1),
    ], axis=-2)
    k = np.argmax(t, axis=-1)
    q = np.take_along_axis(cands, k[..., None, None], axis=-2)[..., 0, :]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return q


def make_quaternions_continuous(q):
    """Flip signs along axis 0 (time) so consecutive quaternions stay close."""
    q = np.array(q, dtype=np.float64)
    if q.shape[0] < 2:
        return q
    dots = np.sum(q[1:] * q[:-1], axis=-1)
    signs = np.where(dots < 0.0, -1.0, 1.0)
    flips = np.concatenate([np.ones((1,) + signs.shape[1:]), np.cumprod(signs, axis=0)], axis=0)
    return q * flips[..., None]
