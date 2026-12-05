"""Parametric binary search, MergeSort inversion counting, Cooley-Tukey FFT, and 2-D Barnes-Hut Quadtrees."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np


def parametric_binary_search_min(
    predicate: Callable[[float], bool],
    lo: float,
    hi: float,
    tol: float = 1e-9,
    max_iter: int = 80,
) -> dict:
    """Binary-search the minimum real x in [lo, hi] satisfying a monotone predicate (False ... False, True ... True)."""
    if lo > hi or tol <= 0.0:
        raise ValueError("Require lo <= hi and tol > 0.")
    evals = 1
    if not predicate(float(hi)):
        return {"threshold": math.nan, "evaluations": evals, "feasible": False}
    evals += 1
    if predicate(float(lo)):
        return {"threshold": float(lo), "evaluations": evals, "feasible": True}

    left, right = float(lo), float(hi)
    for _ in range(max_iter):
        if (right - left) <= tol:
            break
        mid = 0.5 * (left + right)
        evals += 1
        if predicate(mid):
            right = mid
        else:
            left = mid
    return {"threshold": right, "evaluations": evals, "feasible": True}


def parametric_binary_search_int(predicate: Callable[[int], bool], lo: int, hi: int) -> dict:
    """Binary-search the exact minimum integer k in [lo, hi] satisfying a monotone feasibility predicate."""
    if lo > hi:
        raise ValueError("Require lo <= hi.")
    evals = 1
    if not predicate(int(hi)):
        return {"threshold": None, "evaluations": evals, "feasible": False}
    left, right = int(lo), int(hi)
    while left < right:
        mid = (left + right) // 2
        evals += 1
        if predicate(mid):
            right = mid
        else:
            left = mid + 1
    return {"threshold": left, "evaluations": evals, "feasible": True}


def mergesort_with_inversions(values: np.ndarray) -> dict:
    """Sort 1-D array in O(N log N) via divide-and-conquer MergeSort while counting exact pairwise inversions."""
    arr = np.asarray(values, dtype=float).ravel().tolist()
    stats = [0, 0]  # [inversions, comparisons]

    def _sort(sub: list[float]) -> list[float]:
        n = len(sub)
        if n <= 1:
            return sub
        mid = n // 2
        left = _sort(sub[:mid])
        right = _sort(sub[mid:])
        merged: list[float] = []
        i = 0
        j = 0
        nl = len(left)
        nr = len(right)
        while i < nl and j < nr:
            stats[1] += 1
            if left[i] <= right[j]:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                # Every remaining element in sorted left[i:] is strictly > right[j].
                stats[0] += nl - i
                j += 1
        if i < nl:
            merged.extend(left[i:])
        if j < nr:
            merged.extend(right[j:])
        return merged

    sorted_list = _sort(arr)
    return {
        "sorted": np.array(sorted_list, dtype=float),
        "inversions": stats[0],
        "comparisons": stats[1],
    }


def _fft_radix2(x: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Pure-NumPy recursive Cooley-Tukey radix-2 FFT (power-of-two length N)."""
    n = x.size
    if n == 1:
        return x.astype(np.complex128)
    even = _fft_radix2(x[0::2], inverse=inverse)
    odd = _fft_radix2(x[1::2], inverse=inverse)
    sign = +2.0j if inverse else -2.0j
    k = np.arange(n // 2, dtype=float)
    twiddle = np.exp((sign * math.pi / n) * k) * odd
    out = np.empty(n, dtype=np.complex128)
    out[: n // 2] = even + twiddle
    out[n // 2 :] = even - twiddle
    return out


def radix2_fft_convolve(signal_a: np.ndarray, signal_b: np.ndarray) -> np.ndarray:
    """Compute exact 1-D linear convolution in O(N log N) using pure-NumPy Cooley-Tukey radix-2 FFT."""
    a = np.asarray(signal_a, dtype=float).ravel()
    b = np.asarray(signal_b, dtype=float).ravel()
    if a.size == 0 or b.size == 0:
        raise ValueError("Signals must be non-empty.")
    n_out = a.size + b.size - 1
    n_fft = 1 << (n_out - 1).bit_length()
    pa = np.zeros(n_fft, dtype=np.complex128)
    pb = np.zeros(n_fft, dtype=np.complex128)
    pa[: a.size] = a
    pb[: b.size] = b
    fa = _fft_radix2(pa, inverse=False)
    fb = _fft_radix2(pb, inverse=False)
    conv_pad = _fft_radix2(fa * fb, inverse=True) / float(n_fft)
    return np.real(conv_pad[:n_out])


class _QuadNode:
    __slots__ = ("cx", "cy", "size", "mass", "com_x", "com_y", "idx", "children", "depth")

    def __init__(self, cx: float, cy: float, size: float, depth: int) -> None:
        self.cx = cx
        self.cy = cy
        self.size = size
        self.mass = 0.0
        self.com_x = 0.0
        self.com_y = 0.0
        self.idx = -1
        self.children: list[_QuadNode | None] | None = None
        self.depth = depth


def barnes_hut_quadtree_2d(
    coords: np.ndarray,
    masses: np.ndarray,
    theta: float = 0.5,
    eps_soft: float = 0.05,
) -> dict:
    """Build a 2-D Barnes-Hut Quadtree and evaluate softened N-body forces in O(N log N) with opening angle theta."""
    pts = np.asarray(coords, dtype=float)
    m_arr = np.asarray(masses, dtype=float).ravel()
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] != m_arr.size or pts.shape[0] < 2:
        raise ValueError("Require (N, 2) coords and length-N positive masses with N >= 2.")
    if np.any(m_arr <= 0.0) or theta < 0.0 or eps_soft <= 0.0:
        raise ValueError("Require masses > 0, theta >= 0, and eps_soft > 0.")

    n = pts.shape[0]
    xmin, ymin = np.min(pts, axis=0)
    xmax, ymax = np.max(pts, axis=0)
    span = max(float(xmax - xmin), float(ymax - ymin), 1e-6) * 1.02
    root = _QuadNode(0.5 * float(xmin + xmax), 0.5 * float(ymin + ymax), span, depth=0)
    max_depth = [0]

    def _quadrant(node: _QuadNode, px: float, py: float) -> int:
        east = 1 if px >= node.cx else 0
        north = 2 if py >= node.cy else 0
        return east + north

    def _make_child(node: _QuadNode, q: int) -> _QuadNode:
        q_size = 0.5 * node.size
        quarter = 0.25 * node.size
        dx = quarter if (q & 1) else -quarter
        dy = quarter if (q & 2) else -quarter
        max_depth[0] = max(max_depth[0], node.depth + 1)
        return _QuadNode(node.cx + dx, node.cy + dy, q_size, node.depth + 1)

    def _insert(node: _QuadNode, p_idx: int) -> None:
        px, py, pm = float(pts[p_idx, 0]), float(pts[p_idx, 1]), float(m_arr[p_idx])
        if node.mass == 0.0 and node.children is None:
            node.mass = pm
            node.com_x = px
            node.com_y = py
            node.idx = p_idx
            return
        if node.children is None:
            old_idx = node.idx
            node.idx = -1
            if node.depth < 40:
                node.children = [None, None, None, None]
                q_old = _quadrant(node, float(pts[old_idx, 0]), float(pts[old_idx, 1]))
                node.children[q_old] = _make_child(node, q_old)
                _insert(node.children[q_old], old_idx)  # type: ignore[arg-type]

        new_mass = node.mass + pm
        node.com_x = (node.mass * node.com_x + pm * px) / new_mass
        node.com_y = (node.mass * node.com_y + pm * py) / new_mass
        node.mass = new_mass
        if node.children is not None and node.depth < 40:
            q_new = _quadrant(node, px, py)
            if node.children[q_new] is None:
                node.children[q_new] = _make_child(node, q_new)
            _insert(node.children[q_new], p_idx)  # type: ignore[arg-type]

    for i in range(n):
        _insert(root, i)

    boxes: list[tuple[float, float, float]] = []

    def _collect_boxes(node: _QuadNode | None) -> None:
        if node is None or node.mass == 0.0:
            return
        boxes.append((node.cx - 0.5 * node.size, node.cy - 0.5 * node.size, node.size))
        if node.children is not None:
            for ch in node.children:
                _collect_boxes(ch)

    _collect_boxes(root)

    eps2 = float(eps_soft) ** 2
    forces = np.zeros((n, 2), dtype=float)
    eval_counter = [0]

    def _accum_force(node: _QuadNode | None, target_i: int, tx: float, ty: float, tm: float) -> tuple[float, float]:
        if node is None or node.mass == 0.0:
            return 0.0, 0.0
        if node.children is None:
            if node.idx == target_i:
                return 0.0, 0.0
            dx = node.com_x - tx
            dy = node.com_y - ty
            inv_r3 = (dx * dx + dy * dy + eps2) ** (-1.5)
            eval_counter[0] += 1
            fac = tm * node.mass * inv_r3
            return fac * dx, fac * dy

        dx = node.com_x - tx
        dy = node.com_y - ty
        dist = math.hypot(dx, dy)
        if theta > 0.0 and dist > 0.0 and (node.size / dist) < theta:
            inv_r3 = (dx * dx + dy * dy + eps2) ** (-1.5)
            eval_counter[0] += 1
            fac = tm * node.mass * inv_r3
            return fac * dx, fac * dy

        fx_tot = 0.0
        fy_tot = 0.0
        for ch in node.children:
            dfx, dfy = _accum_force(ch, target_i, tx, ty, tm)
            fx_tot += dfx
            fy_tot += dfy
        return fx_tot, fy_tot

    for i in range(n):
        fx, fy = _accum_force(root, i, float(pts[i, 0]), float(pts[i, 1]), float(m_arr[i]))
        forces[i, 0] = fx
        forces[i, 1] = fy

    return {
        "forces": forces,
        "force_evaluations": eval_counter[0],
        "exact_pair_evaluations": n * (n - 1),
        "tree_boxes": boxes,
        "max_depth": max_depth[0],
    }
