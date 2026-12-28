"""Path following, pose and limb targets, body meshes and SMPL-X support of the server engine (needs the GPU).

    server/.venv/Scripts/python.exe -W ignore tests/test_engine_features.py soma
        real SOMA motion model with blank text: path accuracy, body mesh against Kimodo's skinning
    server/.venv/Scripts/python.exe -W ignore tests/test_engine_features.py targets
        same model: pose keyframes and hand/foot targets, alone, continued and along a path
    server/.venv/Scripts/python.exe -W ignore tests/test_engine_features.py smplx
        tiny random SMPL-X stand-in: runs the whole SMPL-X code path without the gated files.
        Its motion is noise, so this does not test motion quality.
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "server")]
FAILED = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
    if not cond:
        FAILED.append(msg)


def tail_arrays(tail):
    n, J = tail["n"], tail["joints"]
    return (np.array(tail["posed_joints"]).reshape(n, J, 3),
            np.array(tail["global_rot_mats"]).reshape(n, J, 3, 3))


def lbs(verts, dense, rest_rot, rest_pos, rot, pos):
    from body_mesh import _transforms
    m = np.einsum("vj,jab->vab", dense, _transforms(rot, pos) @ np.linalg.inv(_transforms(rest_rot, rest_pos)))
    return np.einsum("vab,vb->va", m, np.concatenate([verts, np.ones((len(verts), 1))], 1))[:, :3]


def dense_weights(mesh):
    d = np.zeros((len(mesh["vertices"]), len(mesh["joints"])))
    d[mesh["weight_vertex"], mesh["weight_joint"]] = mesh["weight_value"]
    return d


def curve(points):
    from path_utils import parse_path
    return parse_path({"points": [list(map(float, p)) for p in points], "face": True})


def test_soma():
    import blank_text  # noqa: F401  (replaces the text encoder)
    import body_mesh
    import kimodo
    from kimodo_engine import KimodoEngine
    eng = KimodoEngine(model=blank_text.MOTION_MODEL)
    cfg = [2.0, 2.0]

    print("paths")
    a = np.linspace(0, np.pi, 60)
    arc = np.stack([1.5 - 1.5 * np.cos(a) + 3.0, 1.5 * np.sin(a) - 2.0], 1)  # half circle, away from the origin
    for face in (True, False):
        r = eng.generate("t", 120, 5, 100, cfg, True, 5, None, {**curve(arc), "face": face})
        check(r["path"]["mean_error"] < 0.08 and not r["warnings"], f"half circle, face={face}: {r['path']}")
    first = eng.generate("t", 90, 6, 100, cfg, True, 5, None, curve([(0, 0), (0, 3)]))
    check(first["path"]["mean_error"] < 0.08, f"straight line: {first['path']}")
    end = tail_arrays(first["tail"])[0][-1, 0]
    turn = curve([(end[0], end[2]), (end[0], end[2] + 1), (end[0] + 2.5, end[2] + 2)])
    nxt = eng.generate("t", 90, 7, 100, cfg, True, 5, first["tail"], turn)
    check(nxt["path"]["mean_error"] < 0.10 and not nxt["warnings"], f"continued with a corner: {nxt['path']}")
    pose0 = blank_text.first_frame(_bvh(), nxt["bvh"], eng.out_names)
    gap = np.linalg.norm(pose0 - tail_arrays(first["tail"])[0][-1], axis=1).mean()
    check(gap < 0.08, f"continued pose starts where the last clip ended ({gap * 100:.1f} cm)")

    print("body")
    assets = os.path.join(os.path.dirname(kimodo.__file__), "assets", "skeletons")
    z = np.load(os.path.join(assets, "somaskel77", "skin_standard.npz"))
    pos, rot = tail_arrays(eng.generate("t", 90, 8, 100, cfg, False, 90, None)["tail"])
    for rest in ("tpose", "seed"):
        eng.standard_tpose = rest == "tpose"
        rr, rp = eng._rest_pose()
        mesh = body_mesh.soma_body(eng.out_names, rr, rp, assets)
        dense, v, bind = dense_weights(mesh), mesh["vertices"], z["bind_rig_transform"].astype(float)
        err = []
        for f in (0, 45, 89):
            want = lbs(z["bind_vertices"], dense, bind[:, :3, :3], bind[:, :3, 3], rot[f], pos[f])
            err.append(np.linalg.norm(want - lbs(v, dense, rr, rp, rot[f], pos[f]), axis=1))
        err = np.concatenate(err) * 1000
        check(err.mean() < 5, f"rest {rest}: body matches Kimodo's own skinning "
                              f"(mean {err.mean():.1f} mm, 99% {np.percentile(err, 99):.1f} mm, max {err.max():.1f} mm)")
        bvh = _bvh().parse_bvh(eng.rig_bvh())
        off = np.abs(bvh.rest_positions()[[bvh.names.index(n) for n in eng.out_names]] * 0.01 - rp).max()
        check(off < 1e-4, f"rest {rest}: body is fitted to the spawned rig's joints")
        if rest == "tpose":  # NVIDIA's seed rest pose lies on its side
            check(abs(v[:, 1].min()) < 0.03 and 1.6 < np.ptp(v[:, 1]) < 1.9,
                  f"feet on the ground, {np.ptp(v[:, 1]):.2f} m tall, {np.ptp(v[:, 0]):.2f} m wide")


def pose_from(bvh, frame, clip_frame, limbs, move=(0.0, 0.0), scale=0.01):
    """A target as the add-on sends it: BVH joint rotations plus the hips position in meters."""
    grot, gpos = bvh.evaluate()
    keep = [i for i, n in enumerate(bvh.names) if n != "Root"]
    root = gpos[frame, keep[0]] * scale + [move[0], 0, move[1]]
    return ([bvh.names[i] for i in keep],
            {"frame": clip_frame, "limbs": limbs, "root": root.tolist(), "rot": _bvh().matrices_to_quaternions(grot[frame, keep]).tolist()})


def test_targets():
    import blank_text
    from kimodo_engine import KimodoEngine
    from target_utils import parse_targets
    eng = KimodoEngine(model=blank_text.MOTION_MODEL)
    cfg, B = [2.0, 2.0], _bvh()

    def run(label, targets, limit, n=90, tail=None, path=None, clean=True):
        joints = targets[0][0]
        t = parse_targets({"joints": joints, "poses": [p for _, p in targets]}, n)
        r = eng.generate("t", n, 11, 100, cfg, clean, 5, tail, path, t)
        errs = [x["error"] for x in r["targets"]]
        check(max(errs) < limit, f"{label}: off by {', '.join(f'{e * 100:.1f}' for e in errs)} cm {r['warnings'] or ''}")
        # Check the report itself against the BVH that Blender gets.
        b = B.parse_bvh(r["bvh"])
        got = b.evaluate()[1][targets[0][1]["frame"], b.names.index("Hips")] * 0.01
        gap = np.linalg.norm(got - targets[0][1]["root"])
        check(gap < 0.12, f"   hips {gap * 100:.1f} cm from the target in the BVH")
        return r

    for rest in ("tpose", "seed"):
        eng.standard_tpose = rest == "tpose"
        src = B.parse_bvh(eng.generate("t", 90, 3, 100, cfg, True, 5, None)["bvh"])
        run(f"{rest}: whole pose", [pose_from(src, 80, 60, None, (0.4, 0.8))], 0.06)
        if rest == "seed":
            break
        run("whole pose without clean-up", [pose_from(src, 80, 60, None, (0.4, 0.8))], 0.15, clean=False)
        run("starts in a pose elsewhere", [pose_from(src, 40, 0, None, (2, 1)), pose_from(src, 80, 70, None, (2, 2))], 0.06)
        for limbs in (["RightHand"], ["LeftHand", "RightHand"], ["LeftFoot"]):
            run("+".join(limbs), [pose_from(src, 80, 60, limbs, (0.2, 0.6))], 0.06)
        first = eng.generate("t", 60, 5, 100, cfg, True, 5, None)
        end = tail_arrays(first["tail"])[0][-1, 0]
        hips = src.evaluate()[1][80, 1] * 0.01
        move = (end[0] - hips[0], end[2] - hips[2] + 0.7)
        run("continued, pose then hand", [pose_from(src, 80, 30, None, move), pose_from(src, 50, 80, ["LeftHand"], move)],
            0.06, tail=first["tail"])
        r = run("on a path", [pose_from(src, 80, 45, None, (1.3 - hips[0], 1.5 - hips[2]))], 0.06,
                path=curve([(0, 0), (1.5, 1.5), (0, 3)]))
        check(r["path"]["mean_error"] < 0.1, f"   still follows the path {r['path']}")
        far = pose_from(src, 80, 20, None, (0, 30))
        r = eng.generate("t", 60, 1, 5, cfg, False, 5, None, None, parse_targets({"joints": far[0], "poses": [far[1]]}, 60))
        check(any("m away" in w for w in r["warnings"]), f"unreachable target explained: {r['warnings']}")


def _bvh():
    import importlib.util
    spec = importlib.util.spec_from_file_location("bvh", os.path.join(os.path.dirname(HERE), "kimodo_anim", "bvh.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["bvh"] = m
    spec.loader.exec_module(m)
    return m


def make_smplx_standin(root):
    """A small random model and a fake body file with the real file layouts."""
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from safetensors.torch import save_file
    import model_files
    from kimodo.skeleton import SMPLXSkeleton22

    folder = os.path.join(root, "Kimodo-SMPLX-RP-v1")
    for part, dim in (("body", 22 * 12 + 4), ("global_root", 5), ("local_root", 4)):
        d = os.path.join(folder, "stats", "motion", part)
        os.makedirs(d)
        np.save(os.path.join(d, "mean.npy"), np.zeros(dim, np.float32))
        np.save(os.path.join(d, "std.npy"), np.ones(dim, np.float32))
    text = open(os.path.join(model_files.HERE, "models", model_files.DEFAULT_MOTION_MODEL, "config.yaml")).read()
    for a, b in (("SOMASkeleton30", "SMPLXSkeleton22"), ("latent_dim: 1024", "latent_dim: 64"),
                 ("ff_size: 2048", "ff_size: 64"), ("num_layers: 16", "num_layers: 1")):
        assert a in text, a
        text = text.replace(a, b)
    with open(os.path.join(folder, "config.yaml"), "w") as f:
        f.write(text)
    conf = OmegaConf.create({**OmegaConf.create(text), "checkpoint_dir": folder})
    den = OmegaConf.to_container(conf, resolve=True)["denoiser"]
    den.pop("ckpt_path")
    save_file({k: v.contiguous().clone() for k, v in instantiate(den).state_dict().items()},
              os.path.join(folder, "model.safetensors"))
    open(os.path.join(folder, ".complete"), "w").close()

    body = SMPLXSkeleton22().neutral_joints.cpu().numpy().reshape(-1, 3)
    joints = np.concatenate([body, np.tile(body[15], (3, 1)), np.tile(body[20], (15, 1)), np.tile(body[21], (15, 1))])
    parents = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 15, 15, 15]
                       + [q for w, b in ((20, 25), (21, 40)) for k in range(5) for q in (w, b + 3 * k, b + 3 * k + 1)])
    verts = np.repeat(joints, 4, axis=0)
    weights = np.repeat(np.eye(55), 4, axis=0)
    np.savez(os.path.join(root, "SMPLX_NEUTRAL.npz"), v_template=verts, shapedirs=np.zeros((len(verts), 3, 400)),
             f=np.arange(len(verts) // 3 * 3).reshape(-1, 3), weights=weights, J_regressor=weights.T / 4,
             kintree_table=np.stack([parents.astype(np.uint32), np.arange(55, dtype=np.uint32)]))


def test_smplx():
    root = tempfile.mkdtemp(prefix="kimodo_smplx_")
    import blank_text
    make_smplx_standin(root)
    os.environ["KIMODO_MODELS_DIR"] = root
    os.environ["CHECKPOINT_DIR"] = root
    import kimodo_server
    import model_files
    from kimodo_engine import KimodoEngine

    print("switching models")
    app = kimodo_server.App(KimodoEngine(model=blank_text.MOTION_MODEL.replace("SOMA-RP-v1.2", "SMPLX-RP-v1")))
    soma_missing = model_files.find_motion_model("kimodo-soma-rp")
    check(app.health()["skeleton"] == "smplx22" and soma_missing is None, "stand-in loads as smplx22")

    rig = app.rig("smplx", body=True)
    bvh = _bvh().parse_bvh(rig["bvh"])
    rest = bvh.rest_positions()
    check(len(bvh.joints) == 22 and abs(rest[:, 1].min()) < 1e-3 and 1.4 < np.ptp(rest[:, 1]) < 1.9,
          f"22 joints standing on the ground, {np.ptp(rest[:, 1]):.2f} m to the head joint")
    check("body" in rig, f"body is sent ({rig.get('body_error')})")
    mesh = app.engine.body_mesh()
    order = [bvh.names.index(n) for n in app.engine.out_names]  # BVH lists joints depth first
    centers = mesh["vertices"].reshape(55, 4, 3).mean(1)[:22]
    check(np.abs(centers - rest[order]).max() < 0.01, "body lines up with the rig")
    check(mesh["weight_joint"].max() < 22, "finger and face weights moved to body joints")

    print("generating (noise)")
    p = {"points": [[1, 1], [1, 4]]}
    body = {"prompt": "A person walks", "duration": 2, "steps": 10, "model": "smplx", "seed": 1}
    r1 = app.generate({**body, "path": p})
    r2 = app.generate({**body, "tail": r1["tail"], "path": p})
    for r in (r1, r2):
        b = _bvh().parse_bvh(r["bvh"])
        check(b.num_frames == 60 and np.isfinite(b.frames).all() and r["path"] is not None,
              f"60 finite frames, warnings {r['warnings']}")
    b = _bvh().parse_bvh(r1["bvh"])
    want = tail_arrays(r1["tail"])[0][-1]
    check(np.abs(b.evaluate()[1][-1][order] - want).max() < 1e-3, "BVH gives the same joints as Kimodo")
    joints, pose = pose_from(b, 30, 30, None, scale=1.0)
    r3 = app.generate({**body, "targets": {"joints": joints, "poses": [pose, {**pose, "frame": 50, "limbs": ["LeftHand"]}]}})
    check(len(r3["targets"]) == 2, f"targets run on SMPL-X {r3['targets']}")

    os.remove(os.path.join(root, "SMPLX_NEUTRAL.npz"))
    check("smpl-x.is.tue.mpg.de" in app.rig("smplx", body=True).get("body_error", ""), "missing body file explained")


if __name__ == "__main__":
    {"soma": test_soma, "targets": test_targets, "smplx": test_smplx}[sys.argv[1]]()
    print("RESULT:", "PASS" if not FAILED else f"FAIL {FAILED}")
    sys.exit(bool(FAILED))
