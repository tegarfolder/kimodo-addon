"""NVIDIA Kimodo engine for the motion server.

Wraps kimodo's Python API (https://github.com/nv-tlabs/kimodo):

    from kimodo import load_model
    model = load_model("kimodo-soma-rp", device="cuda")
    out = model(prompts="A person jumps", num_frames=150, num_denoising_steps=100)

Clips are exported with kimodo's own BVH exporter (SOMA skeletons). To continue
a clip from where the previous one ended, the server rebuilds the same
continuity constraints kimodo uses internally for multi-prompt generation:
the previous clip's last frames become full-body + end-effector constraints
on the first frames of the new clip, which are then dropped from the result.
"""

from __future__ import annotations

import os
import random
import re

import numpy as np

import body_mesh
from motion_utils import heading_from_root_rot, make_tail, parse_tail, write_bvh
from path_utils import path_report, path_warnings, plan_path
from target_utils import bend_to, reach_warnings, target_locals

_EE_JOINTS = ["LeftHand", "RightHand", "LeftFoot", "RightFoot"]


def _to_numpy(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)


def _joint_names(skel):
    pairs = getattr(skel, "bone_order_names_with_parents", None)
    if pairs:
        return [str(n) for n, _ in pairs]
    names = getattr(skel, "bone_order_names", None)
    if names:
        return [str(n) for n in names]
    raise RuntimeError("Cannot read joint names from the kimodo skeleton")


def _joint_parents(skel, names):
    pairs = getattr(skel, "bone_order_names_with_parents", None)
    if pairs:
        return [names.index(p) if p is not None else -1 for _, p in pairs]
    parents = _to_numpy(getattr(skel, "joint_parents", None))
    if parents is None:
        raise RuntimeError("Cannot read joint parents from the kimodo skeleton")
    return [int(p) for p in parents]


class KimodoEngine:
    name = "kimodo"

    def __init__(self, model="kimodo-soma-rp", device="cuda", standard_tpose=True,
                 text_encoder_fp32=False, text_encoder=None):
        import torch
        from kimodo import load_model

        self.torch = torch
        self.device = device
        self.model, resolved = load_model(
            model, device=device, return_resolved_name=True, text_encoder_fp32=text_encoder_fp32,
            **({} if text_encoder is None else {"text_encoder": text_encoder})
        )
        self.model_name = str(resolved)
        self.fps = float(self.model.fps)
        self.skel_in = self.model.skeleton
        self.skel_out = getattr(self.model, "output_skeleton", None) or self.skel_in
        self.skeleton_name = str(getattr(self.skel_out, "name", "unknown"))
        self.standard_tpose = bool(standard_tpose)

        self.out_names = _joint_names(self.skel_out)
        self.in_names = _joint_names(self.skel_in)
        if self.in_names == self.out_names:
            self._subset = None
        elif all(n in self.out_names for n in self.in_names):
            self._subset = [self.out_names.index(n) for n in self.in_names]
        else:
            self._subset = False  # cannot map output joints back to model joints

        try:
            from kimodo.exports.bvh import motion_to_bvh
        except ImportError:
            motion_to_bvh = None
        self._motion_to_bvh = motion_to_bvh
        self._native_bvh = motion_to_bvh is not None and "soma" in self.skeleton_name.lower()

    # -- BVH ------------------------------------------------------------------

    def _to_bvh(self, local_rot, root_pos):
        if self._native_bvh:
            kwargs = dict(skeleton=self.skel_out, fps=self.fps, standard_tpose=self.standard_tpose)
            try:
                text = self._motion_to_bvh(local_rot, root_pos, **kwargs)
            except (TypeError, AttributeError):
                t = self.torch
                text = self._motion_to_bvh(t.from_numpy(np.ascontiguousarray(local_rot)),
                                           t.from_numpy(np.ascontiguousarray(root_pos)), **kwargs)
            return text.decode("utf-8") if isinstance(text, (bytes, bytearray)) else str(text)
        return self._generic_bvh(local_rot, root_pos)

    def _generic_bvh(self, local_rot, root_pos):
        """Fallback for non-SOMA skeletons: assumes local rotations are relative
        to the skeleton's neutral pose with world-aligned joint frames."""
        neutral = _to_numpy(getattr(self.skel_out, "neutral_joints", None))
        if neutral is None:
            raise RuntimeError(f"BVH export is not available for skeleton '{self.skeleton_name}'")
        neutral = neutral.reshape(-1, 3)
        parents = _joint_parents(self.skel_out, self.out_names)
        offsets = np.array([neutral[j] - neutral[p] if p >= 0 else (0.0, self._hip_height(), 0.0)
                            for j, p in enumerate(parents)])
        ends = [None if j in parents else tuple(0.1 * o / max(np.linalg.norm(o), 1e-6))
                for j, o in enumerate(offsets)]
        return write_bvh(self.out_names, parents, offsets, local_rot, root_pos, self.fps, ends)

    def _hip_height(self):
        """Hip height that puts the lowest joint of the rest pose on the ground."""
        neutral = _to_numpy(self.skel_out.neutral_joints).reshape(-1, 3)
        return float(neutral[0, 1] - neutral[:, 1].min())

    def rig_bvh(self):
        T, J = 2, len(self.out_names)
        local = np.broadcast_to(np.eye(3, dtype=np.float32), (T, J, 3, 3)).copy()
        root = np.zeros((T, 3), dtype=np.float32)
        root[:, 1] = self._hip_height()
        return self._to_bvh(local, root)

    # -- Body mesh --------------------------------------------------------------

    def _rest_pose(self):
        """Joint rotations and positions (meters) of the spawned rig's rest pose."""
        skel, J = self.skel_out, len(self.out_names)
        hips = re.search(r"\b%s\s*\{\s*OFFSET\s+(\S+)\s+(\S+)\s+(\S+)" % re.escape(self.out_names[0]),
                         self.rig_bvh())
        hips = np.array([float(v) for v in hips.groups()]) * (0.01 if self._native_bvh else 1.0)
        local = np.tile(np.eye(3, dtype=np.float32), (J, 1, 1))
        if self._native_bvh and not self.standard_tpose:
            t = self.torch.as_tensor(local[None], device=skel.neutral_joints.device)
            local = _to_numpy(skel.to_standard_tpose(t)[0])[0]
        neutral = _to_numpy(skel.neutral_joints).reshape(-1, 3)
        rot, pos = np.empty((J, 3, 3)), np.empty((J, 3))
        for j, p in enumerate(_joint_parents(skel, self.out_names)):
            if p < 0:
                rot[j], pos[j] = local[j], hips
            else:
                rot[j] = rot[p] @ local[j]
                pos[j] = pos[p] + rot[p] @ (neutral[j] - neutral[p])
        return rot, pos

    def body_mesh(self):
        import kimodo
        import model_files
        assets = os.path.join(os.path.dirname(kimodo.__file__), "assets", "skeletons")
        rot, pos = self._rest_pose()
        if self.skeleton_name == "somaskel77":
            return body_mesh.soma_body(self.out_names, rot, pos, assets)
        if self.skeleton_name == "smplx22":
            return body_mesh.smplx_body(self.out_names, pos, model_files.models_dir(), assets)
        raise body_mesh.BodyUnavailable(f"There is no body mesh for skeleton '{self.skeleton_name}'")

    # -- Generation -----------------------------------------------------------

    def _seed(self, seed):
        try:
            from kimodo.tools import seed_everything
            seed_everything(seed)
            return
        except Exception:
            pass
        random.seed(seed)
        np.random.seed(seed % (2**32))
        self.torch.manual_seed(seed)

    def _tensor(self, a):
        return self.torch.as_tensor(np.ascontiguousarray(a), dtype=self.torch.float32, device=self.device)

    def _heading(self, posed_joints_t, tail, first_index):
        try:
            import kimodo.model.kimodo_model as km
            angle = km.compute_heading_angle(posed_joints_t[None], self.skel_in)[:, 0]
            return float(_to_numpy(angle).reshape(-1)[0])
        except Exception:
            c, s = tail["global_root_heading"][first_index]
            return float(np.arctan2(s, c))

    def _continuation(self, tail, n_req):
        """Constraints that pin the first frames of the new clip to the previous clip's end."""
        from kimodo.constraints import EndEffectorConstraintSet, FullBodyConstraintSet

        if self._subset is False:
            raise RuntimeError("output skeleton cannot be mapped to the model skeleton")
        n = int(min(tail["n"], n_req))
        pj = tail["posed_joints"][-n:].astype(np.float32)
        gr = tail["global_rot_mats"][-n:].astype(np.float32)
        srp = tail["smooth_root_pos"][-n:].astype(np.float32)
        offset = np.array([srp[0, 0], 0.0, srp[0, 2]], dtype=np.float32)
        pj = pj - offset
        root2d = (srp - offset)[:, [0, 2]]
        if self._subset is not None:
            pj = pj[:, self._subset]
            gr = gr[:, self._subset]

        torch = self.torch
        idx = torch.arange(n)
        pj_t, gr_t, r2_t = self._tensor(pj), self._tensor(gr), self._tensor(root2d)
        constraints = [FullBodyConstraintSet(self.skel_in, idx, pj_t, gr_t, r2_t)]
        try:
            constraints.append(EndEffectorConstraintSet(self.skel_in, idx, pj_t, gr_t, r2_t,
                                                        joint_names=_EE_JOINTS))
        except Exception:
            pass
        heading = self._heading(pj_t, tail, first_index=tail["n"] - n)
        return constraints, heading, offset, n

    def _path_constraint(self, plan, face, offset, n_tr, skip=()):
        """Pin the root to the path on every frame after the overlap with the previous clip.

        skip: frames that have a target, which sets the root itself.
        """
        from kimodo.constraints import Root2DConstraintSet
        keep = np.setdiff1d(np.arange(len(plan["xz"])), skip)
        heading = None
        if face:
            angle = plan["angle"][keep]
            heading = self._tensor(np.stack([np.cos(angle), np.sin(angle)], axis=-1))
        return Root2DConstraintSet(self.skel_in, self.torch.as_tensor(keep + n_tr),
                                   self._tensor(plan["xz"][keep] - offset[[0, 2]]), global_root_heading=heading)

    def _target_pose(self, targets):
        """Global joint rotations and positions (K, J, ...) of the targets, with Kimodo's bone lengths."""
        skel = self.skel_out
        local = target_locals(targets, self.out_names, _joint_parents(skel, self.out_names))
        local = self.torch.as_tensor(local, dtype=self.torch.float32, device=skel.neutral_joints.device)
        if self._native_bvh and not self.standard_tpose:
            local = skel.to_standard_tpose(local)[0]
        root = self.torch.as_tensor(targets["root"], dtype=local.dtype, device=local.device)
        rot, pos = skel.fk(local, root)[:2]
        return _to_numpy(rot), _to_numpy(pos)

    def _target_constraints(self, targets, rot, pos, offset, n_tr):
        from kimodo import constraints as kc
        if self._subset is False:
            raise RuntimeError("output skeleton cannot be mapped to the model skeleton")
        if self._subset is not None:
            rot, pos = rot[:, self._subset], pos[:, self._subset]
        rot_t, pos_t = self._tensor(rot), self._tensor(pos - offset)
        frames = self.torch.as_tensor(targets["frames"] + n_tr)
        limbs = targets["limbs"]
        full = [k for k, x in enumerate(limbs) if x is None]
        out = []
        if full:
            out.append(kc.FullBodyConstraintSet(self.skel_in, frames[full], pos_t[full], rot_t[full]))
            # Full-body constraints carry positions only; this adds how hands and feet are turned.
            out.append(kc.EndEffectorConstraintSet(self.skel_in, frames[full], pos_t[full], rot_t[full], None,
                                                   joint_names=_EE_JOINTS))
        for limb in _EE_JOINTS:  # one class per limb: kimodo's clean-up tells them apart by class
            ks = [k for k, x in enumerate(limbs) if x and limb in x]
            if ks:
                cls = getattr(kc, limb + "ConstraintSet")
                out.append(cls(self.skel_in, frames[ks], pos_t[ks], rot_t[ks], None))
        return out

    def _target_report(self, targets, want, got):
        """Mean distance in meters between wanted and generated joints, per target."""
        report = []
        for k, (f, limbs) in enumerate(zip(targets["frames"], targets["limbs"])):
            names = self.in_names if limbs is None else self.skel_in.expand_joint_names(limbs)[1]
            j = [self.out_names.index(n) for n in names]
            err = np.linalg.norm(want[k, j] - got[f, j], axis=1).mean()
            report.append({"frame": int(f), "limbs": limbs, "error": round(float(err), 4)})
        return report

    def generate(self, prompt, num_frames, seed, steps, cfg, post_process, transition_frames, tail,
                 path=None, targets=None, check=lambda: None):
        """check: called at every denoising step; it raises to stop the generation."""
        from tqdm.auto import tqdm
        torch = self.torch

        def steps_with_check(steps):
            for step in tqdm(steps):
                check()
                yield step

        warnings = []
        self._seed(seed)

        constraints, heading, offset, n_tr = [], None, np.zeros(3, dtype=np.float32), 0
        tail_data, warn = parse_tail(tail, self.skeleton_name)
        if warn:
            warnings.append(warn)
        if tail_data is not None:
            try:
                constraints, heading, offset, n_tr = self._continuation(tail_data, transition_frames)
            except Exception as exc:
                warnings.append(f"Pose continuation unavailable ({exc}); continuing position and facing only.")
                srp = tail_data["smooth_root_pos"][-1]
                offset = np.array([srp[0], 0.0, srp[2]], dtype=np.float32)
                c, s = tail_data["global_root_heading"][-1]
                heading = float(np.arctan2(s, c))
                constraints, n_tr = [], 0

        t_pose = None
        if targets is not None:
            t_rot, t_pose = self._target_pose(targets)
            t_xz = t_pose[:, 0, [0, 2]]

        plan = None
        if path is not None:
            start = None if tail_data is None else tail_data["smooth_root_pos"][-1, [0, 2]]
            plan = plan_path(path, int(num_frames), start)
            warnings += path_warnings(plan)
            if targets is not None:
                plan["xz"] = bend_to(plan["xz"], targets["frames"], t_xz)
            if tail_data is None:
                offset = np.array([plan["xz"][0, 0], 0.0, plan["xz"][0, 1]], dtype=np.float32)
                heading = float(plan["angle"][0]) if path["face"] else None
            constraints = constraints + [self._path_constraint(
                plan, path["face"], offset, n_tr, () if targets is None else targets["frames"])]
        if targets is not None:
            if tail_data is None and targets["frames"][0] == 0:  # the clip begins in this pose
                offset = np.array([t_xz[0, 0], 0.0, t_xz[0, 1]], dtype=np.float32)
                heading = float(heading_from_root_rot(t_rot[0, 0]))
            begin = offset[[0, 2]] if tail_data is None else tail_data["smooth_root_pos"][-1, [0, 2]]
            warnings += reach_warnings(targets, begin, self.fps)
            constraints = constraints + self._target_constraints(targets, t_rot, t_pose, offset, n_tr)

        # One-item lists keep the batch dimension, which kimodo's post-processing requires.
        kwargs = dict(
            prompts=[prompt],
            num_frames=[int(num_frames) + n_tr],
            num_denoising_steps=int(steps),
            constraint_lst=constraints,
            cfg_weight=[float(c) for c in cfg],
            post_processing=bool(post_process),
            return_numpy=True,
            progress_bar=steps_with_check,
        )
        if len(cfg) == 1:
            kwargs["cfg_type"] = "regular"
        if heading is not None:
            kwargs["first_heading_angle"] = torch.tensor([heading], dtype=torch.float32, device=self.device)

        out = self.model(**kwargs)

        def first(key, ndim):
            a = _to_numpy(out.get(key)) if hasattr(out, "get") else None
            if a is None:
                return None
            while a.ndim > ndim:
                a = a[0]
            return a.astype(np.float32)

        local = first("local_rot_mats", 4)
        root = first("root_positions", 2)
        if local is None or root is None:
            raise RuntimeError("Kimodo output is missing 'local_rot_mats' or 'root_positions'")
        posed = first("posed_joints", 3)
        grot = first("global_rot_mats", 4)
        smooth = first("smooth_root_pos", 2)
        heading_out = first("global_root_heading", 2)

        root = root + offset
        if posed is not None:
            posed = posed + offset
        smooth = root.copy() if smooth is None else smooth + offset

        if n_tr and local.shape[0] > n_tr + 1:
            cut = slice(n_tr, None)
            local, root, smooth = local[cut], root[cut], smooth[cut]
            posed = posed[cut] if posed is not None else None
            grot = grot[cut] if grot is not None else None
            heading_out = heading_out[cut] if heading_out is not None else None

        bvh = self._to_bvh(local, root)
        tail_out = None
        if posed is not None and grot is not None:
            tail_out = make_tail(self.name, self.skeleton_name, self.fps, posed, grot, smooth,
                                 heading_out, transition_frames)
        else:
            warnings.append("Kimodo output has no global joint data; the next clip cannot continue from this one.")
        result = {"bvh": bvh, "num_frames": int(local.shape[0]), "tail": tail_out, "warnings": warnings}
        if plan is not None:
            result["path"] = path_report(plan, smooth[:, [0, 2]])
        if targets is not None and posed is not None:
            result["targets"] = self._target_report(targets, t_pose, posed)
        return result
