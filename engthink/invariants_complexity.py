"""Asymptotic scaling diagnostics, 2-D prefix integrals, monotonic deques, and spatial cell-list hashing."""

from __future__ import annotations

import math
from collections import deque

import numpy as np


def fit_empirical_complexity(sizes: np.ndarray, counts_or_times: np.ndarray) -> dict:
    """Fit asymptotic power law C(N) ~ a * N^p via log-log regression and doubling ratios."""
    n_arr = np.asarray(sizes, dtype=float).ravel()
    c_arr = np.asarray(counts_or_times, dtype=float).ravel()
    if (
        n_arr.size != c_arr.size
        or n_arr.size < 2
        or np.any(n_arr <= 0.0)
        or np.any(c_arr <= 0.0)
        or np.any(np.diff(n_arr) <= 0.0)
    ):
        raise ValueError("Require >= 2 strictly increasing positive sizes and positive counts_or_times of equal length.")

    lx = np.log2(n_arr)
    ly = np.log2(c_arr)
    slope_p, intercept = np.polyfit(lx, ly, 1)
    local_exponents = np.diff(ly) / np.diff(lx)
    ratios = c_arr[1:] / c_arr[:-1]

    if slope_p < 0.12:
        cls = "O(1)"
    elif slope_p < 0.55:
        cls = "O(log N)"
    elif slope_p < 1.08:
        cls = "O(N)"
    elif slope_p < 1.45:
        cls = "O(N log N)"
    elif slope_p < 2.45:
        cls = "O(N^2)"
    else:
        cls = "O(N^3)"

    return {
        "exponent_p": float(slope_p),
        "prefactor_a": float(2.0**intercept),
        "step_ratios": ratios,
        "local_exponents": local_exponents,
        "complexity_class": cls,
    }


def prefix_sum_2d_integral(grid: np.ndarray, queries: list[tuple[int, int, int, int]]) -> dict:
    """Build 2-D summed-area table in O(H*W) and evaluate inclusive rectangular sums (r0, c0, r1, c1) in O(1)."""
    g = np.asarray(grid, dtype=float)
    if g.ndim != 2 or g.size == 0:
        raise ValueError("grid must be a non-empty 2-D array.")
    h, w = g.shape
    sat = np.zeros((h + 1, w + 1), dtype=float)
    sat[1:, 1:] = np.cumsum(np.cumsum(g, axis=0), axis=1)

    ans = np.zeros(len(queries), dtype=float)
    for idx, (r0, c0, r1, c1) in enumerate(queries):
        if not (0 <= r0 <= r1 < h and 0 <= c0 <= c1 < w):
            raise ValueError(f"Invalid rectangle bounds {(r0, c0, r1, c1)} for grid shape {(h, w)}.")
        ans[idx] = sat[r1 + 1, c1 + 1] - sat[r0, c1 + 1] - sat[r1 + 1, c0] + sat[r0, c0]

    return {"integral_table": sat, "sums": ans, "table_lookups": 4 * len(queries)}


def sliding_window_max_monotonic_deque(values: np.ndarray, window_k: int) -> dict:
    """Compute all N - k + 1 sliding-window maxima in strictly O(N) via a decreasing monotonic deque invariant."""
    arr = np.asarray(values, dtype=float).ravel()
    k = int(window_k)
    if k < 1 or k > arr.size:
        raise ValueError("Require 1 <= window_k <= len(values).")

    dq: deque[int] = deque()
    out = np.empty(arr.size - k + 1, dtype=float)
    pushes = 0
    pops = 0
    comps = 0

    for i in range(arr.size):
        while dq and dq[0] <= i - k:
            dq.popleft()
            pops += 1
        while dq:
            comps += 1
            if arr[dq[-1]] <= arr[i]:
                dq.pop()
                pops += 1
            else:
                break
        dq.append(i)
        pushes += 1
        if i >= k - 1:
            out[i - k + 1] = arr[dq[0]]

    return {
        "window_maxima": out,
        "total_pushes": pushes,
        "total_pops": pops,
        "element_comparisons": comps,
    }


def brute_force_neighbors(coords: np.ndarray, cutoff_r: float) -> list[tuple[int, int]]:
    """Exact O(N^2) all-pairs reference oracle returning sorted pairs (i < j) within Euclidean distance cutoff_r."""
    pts = np.asarray(coords, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or cutoff_r <= 0.0:
        raise ValueError("Require (N, 2) coords and cutoff_r > 0.")
    r2 = float(cutoff_r) ** 2
    n = pts.shape[0]
    pairs: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = pts[i, 0] - pts[j, 0]
            dy = pts[i, 1] - pts[j, 1]
            if dx * dx + dy * dy <= r2:
                pairs.append((i, j))
    return pairs


def spatial_cell_list_neighbors(coords: np.ndarray, cutoff_r: float) -> dict:
    """Find all 2-D pairs within Euclidean cutoff_r in O(N) expected time using uniform cell-list hashing."""
    pts = np.asarray(coords, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or cutoff_r <= 0.0:
        raise ValueError("Require (N, 2) coords and cutoff_r > 0.")
    n = pts.shape[0]
    h = float(cutoff_r)
    r2 = h * h

    buckets: dict[tuple[int, int], list[int]] = {}
    for idx in range(n):
        cx = math.floor(pts[idx, 0] / h)
        cy = math.floor(pts[idx, 1] / h)
        buckets.setdefault((cx, cy), []).append(idx)

    # Half-stencil + self-cell avoids duplicate pair tests while visiting every neighbor pair exactly once:
    half_offsets = [(0, 1), (1, -1), (1, 0), (1, 1)]
    pairs: list[tuple[int, int]] = []
    cand_checks = 0

    for (cx, cy), members in buckets.items():
        m = len(members)
        for a in range(m):
            i = members[a]
            for b in range(a + 1, m):
                j = members[b]
                cand_checks += 1
                dx = pts[i, 0] - pts[j, 0]
                dy = pts[i, 1] - pts[j, 1]
                if dx * dx + dy * dy <= r2:
                    pairs.append((i, j) if i < j else (j, i))
        for dx_c, dy_c in half_offsets:
            nbrs = buckets.get((cx + dx_c, cy + dy_c))
            if nbrs is None:
                continue
            for i in members:
                for j in nbrs:
                    cand_checks += 1
                    dx = pts[i, 0] - pts[j, 0]
                    dy = pts[i, 1] - pts[j, 1]
                    if dx * dx + dy * dy <= r2:
                        pairs.append((i, j) if i < j else (j, i))

    pairs.sort()
    all_pairs = n * (n - 1) // 2
    return {
        "pairs": pairs,
        "n_pairs": len(pairs),
        "candidate_distance_checks": cand_checks,
        "all_pairs_count": all_pairs,
        "speedup_over_all_pairs": (all_pairs / max(1, cand_checks)) if all_pairs > 0 else 1.0,
    }
