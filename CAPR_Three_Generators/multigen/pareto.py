"""2-D Pareto-front and hypervolume helpers (both objectives maximized)."""
from __future__ import annotations

import numpy as np


def pareto_front_2d(points):
    """Return nondominated points for two maximization objectives."""
    pts = np.asarray(points, dtype=float)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if not len(pts):
        return pts
    order = np.lexsort((-pts[:, 1], -pts[:, 0]))  # x desc, then y desc
    pts = pts[order]
    front = []
    best_y = -np.inf
    for x, y in pts:
        if y > best_y:
            front.append((float(x), float(y)))
            best_y = y
    return np.asarray(front, dtype=float)


def hypervolume_2d(points, ref) -> float:
    """Exact 2-D hypervolume for maximization objectives.

    Only points dominating `ref = (rx, ry)` count. Sweep along x.
    """
    front = pareto_front_2d(points)
    rx, ry = float(ref[0]), float(ref[1])
    front = front[(front[:, 0] >= rx) & (front[:, 1] >= ry)]
    if not len(front):
        return 0.0
    front = front[np.argsort(front[:, 0])]
    hv = 0.0
    prev_x = rx
    for x, y in front:
        hv += (x - prev_x) * (y - ry)
        prev_x = x
    return float(hv)
