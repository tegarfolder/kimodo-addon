"""Body meshes for the rig, posed to match its rest pose.

A mesh is a dict of numpy arrays in meters, Y up: vertices (V,3), faces (F,3),
joints (names) and weights as (vertex, joint index, weight) arrays.
"""

from __future__ import annotations

import base64
import os

import numpy as np

SMPLX_FILE = "SMPLX_NEUTRAL.npz"


class BodyUnavailable(RuntimeError):
    pass


def encode(mesh):
    def b64(a, dtype):
        return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")

    return {
        "name": mesh["name"],
        "joints": list(mesh["joints"]),
        "vertices": b64(mesh["vertices"], "<f4"),
        "faces": b64(mesh["faces"], "<i4"),
        "weight_vertex": b64(mesh["weight_vertex"], "<i4"),
        "weight_joint": b64(mesh["weight_joint"], "<i4"),
        "weight_value": b64(mesh["weight_value"], "<f4"),
    }


def repose(vertices, weights, bind, target):
    """Skin vertices from the bind pose into the rig's rest pose.

    bind, target: (J,4,4) joint transforms; weights: dense (V,J).
    """
    m = np.einsum("vj,jab->vab", weights, target @ np.linalg.inv(bind))
    return np.einsum("vab,vb->va", m, np.concatenate([vertices, np.ones((len(vertices), 1))], axis=1))[:, :3]


def _transforms(rot, pos):
    m = np.tile(np.eye(4), (len(pos), 1, 1))
    m[:, :3, :3] = rot
    m[:, :3, 3] = pos
    return m


def _package(name, joints, vertices, faces, dense):
    dense = np.where(dense < 1e-4, 0.0, dense)
    dense = dense / dense.sum(axis=1, keepdims=True)
    vi, ji = np.nonzero(dense)
    return {"name": name, "joints": joints, "vertices": vertices, "faces": faces,
            "weight_vertex": vi, "weight_joint": ji, "weight_value": dense[vi, ji]}


def soma_body(names, rest_rot, rest_pos, asset_dir):
    """Kimodo's own SOMA body (Apache-2.0, ships in the kimodo package)."""
    path = os.path.join(asset_dir, "somaskel77", "skin_standard.npz")
    if not os.path.isfile(path):
        raise BodyUnavailable(f"Kimodo's body mesh is missing: {path}")
    with np.load(path, allow_pickle=False) as z:
        joints = [str(n) for n in z["rig_joint_names"]]
        verts, faces = z["bind_vertices"].astype(np.float64), z["faces"]
        bind = z["bind_rig_transform"].astype(np.float64)
        idx, w = z["lbs_indices"], z["lbs_weights"].astype(np.float64)
    if joints != list(names):
        raise BodyUnavailable("Kimodo's body mesh does not match its skeleton")
    dense = np.zeros((len(verts), len(joints)))
    np.add.at(dense, (np.arange(len(verts))[:, None], idx), w)
    dense /= dense.sum(axis=1, keepdims=True)
    verts = repose(verts, dense, bind, _transforms(rest_rot, rest_pos))
    return _package("SOMA Body", joints, verts, faces, dense)


def _axis_angle(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    x, y, z = v / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def find_smplx_file(models_dir, asset_dir):
    for folder in (models_dir, os.path.join(asset_dir, "smplx22")):
        path = os.path.join(folder, SMPLX_FILE)
        if os.path.isfile(path):
            return path
    raise BodyUnavailable(
        f"The SMPL-X body needs {SMPLX_FILE}, which only the SMPL-X site may give out. Sign in at "
        f"https://smpl-x.is.tue.mpg.de, download 'SMPL-X with removed head bun (NPZ)' and put "
        f"{SMPLX_FILE} in {models_dir}")


def smplx_body(names, rest_pos, models_dir, asset_dir):
    """SMPL-X body in Kimodo's body shape, with fingers and face following wrists and head."""
    path = find_smplx_file(models_dir, asset_dir)
    n = len(names)  # SMPL-X lists its 22 body joints first, in Kimodo's order
    try:
        with np.load(path, allow_pickle=False) as z:  # plain arrays only: never unpickle a download
            verts = z["v_template"].astype(np.float64)
            shapes, faces = z["shapedirs"].astype(np.float64), z["f"].astype(np.int64)
            weights, reg = z["weights"].astype(np.float64), z["J_regressor"].astype(np.float64)
            parents = z["kintree_table"][0].astype(np.int64)
    except (KeyError, ValueError, OSError) as exc:
        raise BodyUnavailable(f"Cannot read {path}: {exc}")
    parents[(parents < 0) | (parents > 1000)] = -1
    if weights.shape[1] != 55 or n != 22:
        raise BodyUnavailable(f"{path} is not an SMPL-X model with 55 joints")

    beta_file = os.path.join(asset_dir, "smplx22", "beta.npy")
    if os.path.isfile(beta_file):
        beta = np.load(beta_file).astype(np.float64).ravel()[:shapes.shape[2]]
        verts = verts + shapes[:, :, :len(beta)] @ beta
    rest = reg @ verts

    # Bend the fingers into SMPL-X's relaxed hand: joints 25-54 are the 30 finger joints.
    rot = np.tile(np.eye(3), (55, 1, 1))
    hands_file = os.path.join(asset_dir, "smplx22", "mean_hands.npy")
    if os.path.isfile(hands_file):
        for j, v in enumerate(np.load(hands_file).reshape(-1, 3)[:30]):
            rot[25 + j] = _axis_angle(v.astype(np.float64))
    grot, gpos = np.empty((55, 3, 3)), np.empty((55, 3))
    for j, p in enumerate(parents):
        if p < 0:
            grot[j], gpos[j] = rot[j], rest[j]
        else:
            grot[j] = grot[p] @ rot[j]
            gpos[j] = gpos[p] + grot[p] @ (rest[j] - rest[p])
    verts = repose(verts, weights, _transforms(np.eye(3), rest), _transforms(grot, gpos))

    dense = weights[:, :n].copy()
    for j in range(n, 55):
        p = j
        while p >= n:
            p = parents[p]
        dense[:, p] += weights[:, j]
    verts = verts + (rest_pos[0] - rest[0])
    return _package("SMPL-X Body", list(names), verts, faces, dense)


def block_body(names, parents, rest_pos):
    """A box per bone: the mock server's stand-in body."""
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (0, 1)], dtype=np.float64)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    verts, faces, owner = [], [], []
    for j, p in enumerate(parents):
        if p < 0:
            continue
        a, d = rest_pos[p], rest_pos[j] - rest_pos[p]
        length = np.linalg.norm(d)
        if length < 0.03:
            continue
        z = d / length
        x = np.cross(z, [0.0, 0.0, 1.0] if abs(z[2]) < 0.9 else [0.0, 1.0, 0.0])
        x /= np.linalg.norm(x)
        r = min(0.06, 0.3 * length)
        base = len(verts)
        verts += list(a + corners @ np.stack([x * r, np.cross(z, x) * r, d]))
        faces += [(base + q[0], base + q[i], base + q[i + 1]) for q in quads for i in (1, 2)]
        owner += [p] * 8
    dense = np.zeros((len(verts), len(names)))
    dense[np.arange(len(verts)), owner] = 1.0
    return _package("Mock Body", list(names), np.array(verts), np.array(faces), dense)
