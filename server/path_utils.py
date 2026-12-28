"""Ground paths: from a drawn polyline to one root position and facing per frame.

All points are [x, z] in meters in Kimodo's ground plane.
"""

from __future__ import annotations

import numpy as np

MAX_POINTS = 5000


class PathError(ValueError):
    pass


def parse_path(raw):
    """Validate {"points": [[x, z], ...], "face": bool}. Returns a dict or None."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("points"), list):
        raise PathError("'path' must be an object with a 'points' list")
    if not 2 <= len(raw["points"]) <= MAX_POINTS:
        raise PathError(f"'path.points' needs 2 to {MAX_POINTS} points")
    try:
        pts = np.array(raw["points"], dtype=np.float64)
    except (TypeError, ValueError):
        raise PathError("'path.points' must be [x, z] pairs of numbers")
    if pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all():
        raise PathError("'path.points' must be [x, z] pairs of finite numbers")
    if np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() < 0.05:
        raise PathError("The path is too short (less than 5 cm)")
    return {"points": pts, "face": bool(raw.get("face", True))}


def _resample(pts, n):
    """n points evenly spaced along the polyline, both ends included."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-9])
    pts = pts[keep]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    q = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(q, s, pts[:, k]) for k in range(2)], axis=-1), float(s[-1])


def _smooth(pts, sigma):
    """Round off corners. Mirroring the path about its ends keeps the ends in place."""
    r = min(int(3 * sigma), len(pts) - 1)
    if r < 1:
        return pts
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.concatenate([2 * pts[0] - pts[r:0:-1], pts, 2 * pts[-1] - pts[-2:-r - 2:-1]])
    return np.stack([np.convolve(padded[:, i], k, mode="valid") for i in range(2)], axis=-1)


def plan_path(path, num_frames, start=None):
    """One position and facing angle per frame, at constant speed.

    start: where the character stands when a clip is continued. The way from there to the
    path is added in front, and frame 0 is one step ahead of it.
    """
    pts = path["points"]
    gap = 0.0
    if start is not None:
        start = np.asarray(start, dtype=np.float64)
        gap = float(np.linalg.norm(pts[0] - start))
        pts = np.concatenate([start[None], pts])
    extra = 1 if start is not None else 0
    xz, length = _resample(pts, num_frames + extra)
    xz = _smooth(xz, sigma=4.0)
    tangent = np.gradient(xz, axis=0)
    ang = np.unwrap(np.arctan2(tangent[:, 0], tangent[:, 1]))  # 0 = +Z, positive toward +X
    return {"xz": xz[extra:], "angle": ang[extra:], "length": length, "gap": gap}


def path_report(plan, root_xz):
    err = np.linalg.norm(np.asarray(root_xz) - plan["xz"][:len(root_xz)], axis=1)
    return {"length": round(plan["length"], 4), "gap": round(plan["gap"], 4),
            "mean_error": round(float(err.mean()), 4), "max_error": round(float(err.max()), 4)}


def path_warnings(plan):
    if plan["gap"] > 0.5:
        return [f"The path starts {plan['gap']:.1f} m from the character, which moves there first"]
    return []
