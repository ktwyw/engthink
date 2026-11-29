"""Complex-systems emergence (percolation, traffic shockwaves, flocking), SA/LHS, and metamorphic verification."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np


def site_percolation_2d(L: int, p_occupy: float, seed: int = 42) -> dict:
    """Generate an L x L 2-D site percolation lattice and label 4-connected clusters via Union-Find."""
    n = int(L)
    if n < 2 or not (0.0 <= p_occupy <= 1.0):
        raise ValueError("Require L >= 2 and p_occupy in [0, 1].")
    rng = np.random.default_rng(seed)
    grid = rng.random((n, n)) < float(p_occupy)

    parent = list(range(n * n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for r in range(n):
        for c in range(n):
            if not grid[r, c]:
                continue
            idx = r * n + c
            if r > 0 and grid[r - 1, c]:
                _union(idx, (r - 1) * n + c)
            if c > 0 and grid[r, c - 1]:
                _union(idx, r * n + (c - 1))

    labels = np.zeros((n, n), dtype=int)
    root_to_id: dict[int, int] = {}
    sizes: list[int] = []
    for r in range(n):
        for c in range(n):
            if grid[r, c]:
                rt = _find(r * n + c)
                cid = root_to_id.get(rt)
                if cid is None:
                    cid = len(sizes) + 1
                    root_to_id[rt] = cid
                    sizes.append(0)
                labels[r, c] = cid
                sizes[cid - 1] += 1

    top_ids = set(labels[0, labels[0, :] > 0].tolist())
    bot_ids = set(labels[-1, labels[-1, :] > 0].tolist())
    spanning = top_ids & bot_ids
    max_sz = max(sizes) if sizes else 0
    return {
        "grid": grid,
        "cluster_labels": labels,
        "percolates_top_to_bottom": len(spanning) > 0,
        "spanning_cluster_ids": sorted(spanning),
        "largest_cluster_fraction": max_sz / float(n * n),
        "n_clusters": len(sizes),
    }


def nagel_schreckenberg_traffic(
    road_length: int = 200,
    n_cars: int = 50,
    v_max: int = 5,
    p_slow: float = 0.25,
    n_steps: int = 160,
    seed: int = 42,
) -> dict:
    """Simulate Nagel-Schreckenberg 1-D periodic traffic cellular automaton generating phantom jam waves."""
    L = int(road_length)
    nc = int(n_cars)
    vm = int(v_max)
    if L < 4 or not (0 <= nc <= L) or vm < 1 or not (0.0 <= p_slow <= 1.0) or n_steps < 1:
        raise ValueError("Invalid traffic CA parameters.")

    spacetime = np.full((n_steps, L), -1, dtype=int)
    if nc == 0:
        return {"spacetime_grid": spacetime, "mean_velocity": 0.0, "fundamental_flow": 0.0, "jam_fraction": 0.0}

    rng = np.random.default_rng(seed)
    pos = np.sort(rng.choice(L, size=nc, replace=False))
    vel = np.minimum(vm, rng.integers(0, vm + 1, size=nc))
    v_sum = 0.0
    stopped_cnt = 0

    for step in range(n_steps):
        spacetime[step, pos] = vel
        v_sum += float(np.mean(vel))
        stopped_cnt += int(np.sum(vel == 0))

        # Distance gap to next car ahead on periodic ring:
        next_pos = np.roll(pos, -1)
        gaps = (next_pos - pos - 1) % L
        vel = np.minimum(vel + 1, vm)
        vel = np.minimum(vel, gaps)
        dawdle = (vel > 0) & (rng.random(nc) < float(p_slow))
        vel = np.where(dawdle, vel - 1, vel)
        pos = (pos + vel) % L
        order = np.argsort(pos)
        pos = pos[order]
        vel = vel[order]

    mean_v = v_sum / n_steps
    density = nc / float(L)
    return {
        "spacetime_grid": spacetime,
        "mean_velocity": mean_v,
        "fundamental_flow": density * mean_v,
        "jam_fraction": stopped_cnt / float(nc * n_steps),
    }


def vicsek_flocking_step_and_run(
    n_agents: int = 120,
    box_size: float = 10.0,
    r_align: float = 1.5,
    eta_noise: float = 0.3,
    speed: float = 0.25,
    n_steps: int = 80,
    seed: int = 42,
) -> dict:
    """Simulate 2-D periodic Vicsek collective motion and track polarization order parameter Phi(t) in [0, 1]."""
    if n_agents < 2 or box_size <= 0.0 or r_align <= 0.0 or eta_noise < 0.0 or speed <= 0.0 or n_steps < 1:
        raise ValueError("Invalid Vicsek flocking parameters.")
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, float(box_size), size=(n_agents, 2))
    theta = rng.uniform(-math.pi, math.pi, size=n_agents)
    order_hist = np.zeros(n_steps, dtype=float)
    r2 = float(r_align) ** 2
    L = float(box_size)

    for step in range(n_steps):
        vx = np.cos(theta)
        vy = np.sin(theta)
        order_hist[step] = float(math.hypot(float(np.sum(vx)), float(np.sum(vy))) / n_agents)

        # Minimum-image periodic pairwise alignment within r_align:
        dx = pos[:, None, 0] - pos[None, :, 0]
        dy = pos[:, None, 1] - pos[None, :, 1]
        dx -= L * np.round(dx / L)
        dy -= L * np.round(dy / L)
        mask = (dx * dx + dy * dy) <= r2
        avg_theta = np.arctan2(mask @ vy, mask @ vx)
        theta = avg_theta + rng.uniform(-0.5 * float(eta_noise), 0.5 * float(eta_noise), size=n_agents)
        pos[:, 0] = (pos[:, 0] + float(speed) * np.cos(theta)) % L
        pos[:, 1] = (pos[:, 1] + float(speed) * np.sin(theta)) % L

    return {
        "final_positions": pos,
        "final_angles": theta,
        "order_parameter_history": order_hist,
        "final_order_parameter": float(order_hist[-1]),
    }


def _tour_length(coords: np.ndarray, tour: np.ndarray) -> float:
    ordered = coords[tour]
    diffs = np.roll(ordered, -1, axis=0) - ordered
    return float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))


def simulated_annealing_tsp(
    coords: np.ndarray,
    T_init: float = 15.0,
    T_final: float = 1e-3,
    n_steps: int = 6000,
    seed: int = 42,
) -> dict:
    """Optimize a closed 2-D Euclidean tour via 2-opt segment reversals and Boltzmann Simulated Annealing."""
    pts = np.asarray(coords, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 4:
        raise ValueError("Require (N, 2) coords with N >= 4.")
    if T_init <= T_final or T_final <= 0.0 or n_steps < 10:
        raise ValueError("Require T_init > T_final > 0 and n_steps >= 10.")

    n = pts.shape[0]
    rng = np.random.default_rng(seed)
    tour = np.arange(n, dtype=int)
    cur_len = _tour_length(pts, tour)
    init_len = cur_len
    best_tour = tour.copy()
    best_len = cur_len

    hist = np.empty(n_steps, dtype=float)
    snap_steps = set(np.linspace(0, n_steps - 1, 6, dtype=int).tolist())
    snapshots: list[tuple[int, float, np.ndarray]] = [(0, cur_len, tour.copy())]
    alpha = (float(T_final) / float(T_init)) ** (1.0 / max(1, n_steps - 1))
    temp = float(T_init)

    for step in range(n_steps):
        i = int(rng.integers(0, n - 1))
        j = int(rng.integers(i + 1, n))
        if i == 0 and j == n - 1:
            hist[step] = best_len
            temp *= alpha
            continue
        a, b = tour[i - 1], tour[i]
        c, d = tour[j], tour[(j + 1) % n]
        old_edges = math.hypot(pts[a, 0] - pts[b, 0], pts[a, 1] - pts[b, 1]) + math.hypot(
            pts[c, 0] - pts[d, 0], pts[c, 1] - pts[d, 1]
        )
        new_edges = math.hypot(pts[a, 0] - pts[c, 0], pts[a, 1] - pts[c, 1]) + math.hypot(
            pts[b, 0] - pts[d, 0], pts[b, 1] - pts[d, 1]
        )
        delta = new_edges - old_edges
        if delta <= 0.0 or rng.random() < math.exp(-delta / temp):
            tour[i : j + 1] = tour[i : j + 1][::-1]
            cur_len += delta
            if cur_len < best_len - 1e-12:
                best_len = cur_len
                best_tour = tour.copy()
        hist[step] = best_len
        if step in snap_steps and step > 0:
            snapshots.append((step, best_len, best_tour.copy()))
        temp *= alpha

    exact_best = _tour_length(pts, best_tour)
    return {
        "best_tour": best_tour,
        "best_length": exact_best,
        "initial_length": init_len,
        "length_history": hist,
        "snapshots": snapshots,
    }


def latin_hypercube_mc_integrate(
    func: Callable[[np.ndarray], np.ndarray],
    d_dim: int,
    n_samples: int,
    n_trials: int = 40,
    seed: int = 42,
) -> dict:
    """Compare stratified Latin Hypercube Sampling (LHS) vs. crude Simple Random Sampling on [0, 1]^d."""
    d = int(d_dim)
    n = int(n_samples)
    trials = int(n_trials)
    if d < 1 or n < 4 or trials < 2:
        raise ValueError("Require d_dim >= 1, n_samples >= 4, and n_trials >= 2.")

    rng = np.random.default_rng(seed)
    srs_est = np.empty(trials, dtype=float)
    lhs_est = np.empty(trials, dtype=float)

    for tr in range(trials):
        x_srs = rng.random((n, d))
        srs_est[tr] = float(np.mean(func(x_srs)))

        x_lhs = np.empty((n, d), dtype=float)
        for col in range(d):
            perm = rng.permutation(n)
            x_lhs[:, col] = (perm + rng.random(n)) / float(n)
        lhs_est[tr] = float(np.mean(func(x_lhs)))

    var_srs = float(np.var(srs_est, ddof=1))
    var_lhs = float(np.var(lhs_est, ddof=1))
    return {
        "lhs_mean": float(np.mean(lhs_est)),
        "srs_mean": float(np.mean(srs_est)),
        "lhs_std": math.sqrt(var_lhs),
        "srs_std": math.sqrt(var_srs),
        "variance_reduction_ratio": var_srs / max(var_lhs, 1e-30),
    }


def metamorphic_differential_audit(
    candidate_fn: Callable[[np.ndarray], float | np.ndarray],
    oracle_fn: Callable[[np.ndarray], float | np.ndarray] | None = None,
    relations: tuple[str, ...] = ("permutation_invariance", "shift_equivariance", "scale_equivariance"),
    n_fuzz: int = 80,
    tol: float = 1e-8,
    seed: int = 42,
) -> dict:
    """Audit a black-box or AI-generated numerical solver via micro-oracle differential fuzzing + metamorphic laws."""
    if n_fuzz < 1:
        raise ValueError("n_fuzz must be >= 1.")
    rng = np.random.default_rng(seed)
    failures: list[dict] = []
    tests_run = 0

    for trial in range(n_fuzz):
        length = int(rng.integers(1, 18))
        if trial % 5 == 0:
            # Adversarial duplicates + extreme offsets:
            base = float(rng.choice([0.0, -1e6, 1e6]))
            x = base + rng.choice([-2.0, 0.0, 0.0, 3.5], size=length)
        else:
            x = rng.normal(0.0, 10.0, size=length)

        y_cand = np.asarray(candidate_fn(x.copy()), dtype=float)

        if oracle_fn is not None:
            tests_run += 1
            y_ora = np.asarray(oracle_fn(x.copy()), dtype=float)
            if y_cand.shape != y_ora.shape or not np.allclose(y_cand, y_ora, rtol=tol, atol=tol):
                failures.append({"law": "micro_oracle", "input": x.copy(), "got": y_cand, "expected": y_ora})

        for rel in relations:
            tests_run += 1
            if rel == "permutation_invariance":
                xp = x[rng.permutation(x.size)]
                yp = np.asarray(candidate_fn(xp), dtype=float)
                if not np.allclose(yp, y_cand, rtol=tol, atol=tol):
                    failures.append({"law": rel, "input": x.copy(), "got": yp, "expected": y_cand})
            elif rel == "shift_equivariance":
                c_shift = float(rng.uniform(-25.0, 25.0))
                ys = np.asarray(candidate_fn(x + c_shift), dtype=float)
                if not np.allclose(ys, y_cand + c_shift, rtol=tol, atol=tol):
                    failures.append({"law": rel, "input": x.copy(), "got": ys, "expected": y_cand + c_shift})
            elif rel == "scale_equivariance":
                s_fac = float(rng.uniform(0.2, 7.5))
                ym = np.asarray(candidate_fn(s_fac * x), dtype=float)
                if not np.allclose(ym, s_fac * y_cand, rtol=tol, atol=tol):
                    failures.append({"law": rel, "input": x.copy(), "got": ym, "expected": s_fac * y_cand})
            elif rel == "idempotence":
                yi = np.asarray(candidate_fn(y_cand.copy()), dtype=float)
                if not np.allclose(yi, y_cand, rtol=tol, atol=tol):
                    failures.append({"law": rel, "input": x.copy(), "got": yi, "expected": y_cand})
            else:
                raise ValueError(f"Unsupported metamorphic relation {rel!r}.")

    return {
        "passed": len(failures) == 0,
        "failures_found": len(failures),
        "first_counterexample": failures[0] if failures else None,
        "tests_run": tests_run,
    }
