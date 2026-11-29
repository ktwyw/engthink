"""Problem reduction via Knuth's Algorithm X (Exact Cover) and Critical-Path Method (CPM) DAG scheduling."""

from __future__ import annotations

from collections import deque

import numpy as np


def exact_cover_algorithm_x(
    primary_elements: list,
    subsets: dict[str, list],
    secondary_elements: list | None = None,
    max_solutions: int = 100,
) -> dict:
    """Solve generalized Exact Cover via Knuth's Algorithm X with Minimum-Remaining-Values (MRV) column branching."""
    if max_solutions < 1:
        raise ValueError("max_solutions must be >= 1.")
    prim_set = set(primary_elements)
    sec_set = set() if secondary_elements is None else set(secondary_elements)
    if prim_set & sec_set:
        raise ValueError("primary_elements and secondary_elements must be disjoint.")

    all_valid = prim_set | sec_set
    sub_sets: dict[str, set] = {}
    elem_to_keys: dict = {e: set() for e in all_valid}
    for k, items in subsets.items():
        s_items = set(items)
        if not s_items.issubset(all_valid):
            raise ValueError(f"Subset {k!r} contains elements outside primary | secondary universe.")
        sub_sets[k] = s_items
        for e in s_items:
            elem_to_keys[e].add(k)

    solutions: list[list[str]] = []
    nodes = [0]

    def _search(uncovered_prim: set, active_keys: set[str], chosen: list[str]) -> None:
        if len(solutions) >= max_solutions:
            return
        nodes[0] += 1
        if not uncovered_prim:
            solutions.append(list(chosen))
            return

        # Knuth S-heuristic (MRV): pick uncovered primary element with fewest active covering subsets:
        best_e = None
        best_cands: list[str] | None = None
        for e in sorted(uncovered_prim, key=str):
            cands = [k for k in elem_to_keys[e] if k in active_keys]
            if not cands:
                return
            if best_cands is None or len(cands) < len(best_cands):
                best_e = e
                best_cands = cands
                if len(best_cands) == 1:
                    break

        assert best_e is not None and best_cands is not None
        for k in sorted(best_cands):
            covered_now = sub_sets[k]
            # Eliminate every active subset sharing ANY primary or secondary element with covered_now:
            conflict_keys: set[str] = set()
            for e in covered_now:
                conflict_keys |= elem_to_keys[e]
            next_prim = uncovered_prim - covered_now
            next_active = active_keys - conflict_keys
            chosen.append(k)
            _search(next_prim, next_active, chosen)
            chosen.pop()
            if len(solutions) >= max_solutions:
                return

    _search(set(prim_set), set(sub_sets.keys()), [])
    return {"solutions": solutions, "solution_count": len(solutions), "search_nodes": nodes[0]}


def reduce_n_queens_to_exact_cover(n: int, max_solutions: int = 1000) -> dict:
    """Compile N-Queens into Generalized Exact Cover (2N primary row/col constraints + secondary diagonals)."""
    if n < 1:
        raise ValueError("Require n >= 1.")
    primary = [f"R{r}" for r in range(n)] + [f"C{c}" for c in range(n)]
    secondary = [f"D1_{d}" for d in range(-(n - 1), n)] + [f"D2_{s}" for s in range(2 * n - 1)]
    subsets = {
        f"Q({r},{c})": [f"R{r}", f"C{c}", f"D1_{r - c}", f"D2_{r + c}"]
        for r in range(n)
        for c in range(n)
    }
    return exact_cover_algorithm_x(primary, subsets, secondary_elements=secondary, max_solutions=max_solutions)


def reduce_latin_square_completion(partial_grid: np.ndarray, max_solutions: int = 10) -> dict:
    """Compile an N x N partial Latin square (0 = empty, 1..N = clue) into 3*N^2 Exact Cover constraints."""
    grid = np.asarray(partial_grid, dtype=int)
    if grid.ndim != 2 or grid.shape[0] != grid.shape[1] or grid.shape[0] < 2:
        raise ValueError("partial_grid must be a square (N, N) integer array with N >= 2.")
    n = grid.shape[0]
    if np.any((grid < 0) | (grid > n)):
        raise ValueError(f"Clues must lie in 0..{n}.")

    primary = (
        [f"cell({r},{c})" for r in range(n) for c in range(n)]
        + [f"row({r},{v})" for r in range(n) for v in range(1, n + 1)]
        + [f"col({c},{v})" for c in range(n) for v in range(1, n + 1)]
    )
    subsets: dict[str, list[str]] = {}
    for r in range(n):
        for c in range(n):
            clue = int(grid[r, c])
            vals = [clue] if clue > 0 else list(range(1, n + 1))
            for v in vals:
                subsets[f"({r},{c})={v}"] = [f"cell({r},{c})", f"row({r},{v})", f"col({c},{v})"]

    res = exact_cover_algorithm_x(primary, subsets, max_solutions=max_solutions)
    completed: list[np.ndarray] = []
    for sol in res["solutions"]:
        mat = np.zeros((n, n), dtype=int)
        for tok in sol:
            lhs, val_s = tok.split("=")
            rc = lhs.strip("()").split(",")
            mat[int(rc[0]), int(rc[1])] = int(val_s)
        completed.append(mat)
    return {
        "completed_grids": completed,
        "solution_count": res["solution_count"],
        "search_nodes": res["search_nodes"],
    }


def critical_path_dag(tasks: dict[str, float], dependencies: list[tuple[str, str]]) -> dict:
    """Compute topological order, earliest/latest schedules, slack floats, and critical path on a project DAG."""
    if not tasks or any(d < 0.0 for d in tasks.values()):
        raise ValueError("Require non-empty tasks with durations >= 0.")
    adj: dict[str, list[str]] = {u: [] for u in tasks}
    preds: dict[str, list[str]] = {u: [] for u in tasks}
    indeg: dict[str, int] = {u: 0 for u in tasks}

    for u, v in dependencies:
        if u not in tasks or v not in tasks:
            raise ValueError(f"Unknown task in dependency ({u!r}, {v!r}).")
        adj[u].append(v)
        preds[v].append(u)
        indeg[v] += 1

    q: deque[str] = deque(sorted([u for u, deg in indeg.items() if deg == 0]))
    topo: list[str] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in sorted(adj[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(topo) != len(tasks):
        raise ValueError("Dependency graph contains a cycle; Critical Path Method requires a DAG.")

    es: dict[str, float] = {}
    ef: dict[str, float] = {}
    for u in topo:
        es[u] = max((ef[p] for p in preds[u]), default=0.0)
        ef[u] = es[u] + float(tasks[u])

    proj_dur = max(ef.values())
    ls: dict[str, float] = {}
    lf: dict[str, float] = {}
    for u in reversed(topo):
        lf[u] = min((ls[v] for v in adj[u]), default=proj_dur)
        ls[u] = lf[u] - float(tasks[u])

    slack = {u: ls[u] - es[u] for u in topo}
    crit_nodes = [u for u in topo if abs(slack[u]) < 1e-11]
    return {
        "topological_order": topo,
        "project_duration": float(proj_dur),
        "earliest_start": es,
        "earliest_finish": ef,
        "latest_start": ls,
        "latest_finish": lf,
        "slack": slack,
        "critical_path": crit_nodes,
    }
