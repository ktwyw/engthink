"""Greedy exchange optimality, Belady furthest-in-future caching, and BFS / Dijkstra / A* terrain search."""

from __future__ import annotations

import heapq
import math
from collections import deque

import numpy as np


def interval_scheduling_greedy(intervals: list[tuple[float, float]]) -> dict:
    """Select a maximum-cardinality mutually compatible set of [start, finish] intervals via earliest finish time."""
    indexed = []
    for idx, (s, f) in enumerate(intervals):
        if f < s:
            raise ValueError(f"Interval {idx} has finish {f} < start {s}.")
        indexed.append((float(f), float(s), idx))
    indexed.sort()

    chosen_idx: list[int] = []
    chosen_iv: list[tuple[float, float]] = []
    last_finish = -math.inf
    for f, s, orig_i in indexed:
        if s >= last_finish - 1e-12:
            chosen_idx.append(orig_i)
            chosen_iv.append((s, f))
            last_finish = f

    return {"selected_intervals": chosen_iv, "selected_indices": chosen_idx, "count": len(chosen_idx)}


def belady_optimal_cache(requests: list[int], cache_size: int) -> dict:
    """Compare Belady's Furthest-in-Future offline optimal cache policy against online LRU and FIFO."""
    k = int(cache_size)
    if k < 1:
        raise ValueError("cache_size must be >= 1.")
    n = len(requests)
    if n == 0:
        return {"belady_misses": 0, "lru_misses": 0, "fifo_misses": 0, "belady_hit_rate": 1.0}

    # 1. Belady's Furthest-in-Future (MIN):
    belady_set: set[int] = set()
    belady_misses = 0
    for i, req in enumerate(requests):
        if req in belady_set:
            continue
        belady_misses += 1
        if len(belady_set) < k:
            belady_set.add(req)
        else:
            # Evict cached item whose next occurrence in requests[i+1:] is furthest (or never appears again):
            victim = None
            furthest_pos = -1
            for item in belady_set:
                try:
                    nxt = requests.index(item, i + 1)
                except ValueError:
                    victim = item
                    break
                if nxt > furthest_pos:
                    furthest_pos = nxt
                    victim = item
            belady_set.remove(victim)  # type: ignore[arg-type]
            belady_set.add(req)

    # 2. Online LRU (Least Recently Used):
    lru_list: list[int] = []
    lru_misses = 0
    for req in requests:
        if req in lru_list:
            lru_list.remove(req)
            lru_list.append(req)
        else:
            lru_misses += 1
            if len(lru_list) == k:
                lru_list.pop(0)
            lru_list.append(req)

    # 3. Online FIFO:
    fifo_q: deque[int] = deque()
    fifo_misses = 0
    for req in requests:
        if req in fifo_q:
            continue
        fifo_misses += 1
        if len(fifo_q) == k:
            fifo_q.popleft()
        fifo_q.append(req)

    return {
        "belady_misses": belady_misses,
        "lru_misses": lru_misses,
        "fifo_misses": fifo_misses,
        "belady_hit_rate": 1.0 - belady_misses / n,
    }


def grid_shortest_path_search(
    cost_grid: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    method: str = "astar",
    heuristic_weight: float = 1.0,
    allow_diagonal: bool = False,
) -> dict:
    """Find optimal grid path via 'bfs' (unit steps), 'dijkstra', or 'astar' (admissible at heuristic_weight <= 1)."""
    grid = np.asarray(cost_grid, dtype=float)
    if grid.ndim != 2 or grid.size == 0:
        raise ValueError("cost_grid must be a non-empty 2-D array (positive finite costs, inf for obstacles).")
    h, w = grid.shape
    sr, sc = int(start[0]), int(start[1])
    gr, gc = int(goal[0]), int(goal[1])
    if not (0 <= sr < h and 0 <= sc < w and 0 <= gr < h and 0 <= gc < w):
        raise ValueError("start and goal must lie inside cost_grid bounds.")
    if not (math.isfinite(grid[sr, sc]) and math.isfinite(grid[gr, gc])):
        empty_vo = np.full((h, w), -1, dtype=int)
        return {"found": False, "path": [], "total_cost": math.inf, "nodes_expanded": 0, "visited_order": empty_vo}

    finite_vals = grid[np.isfinite(grid)]
    if finite_vals.size == 0 or np.any(finite_vals <= 0.0):
        raise ValueError("All passable cells in cost_grid must have strictly positive cost > 0.")
    c_min = float(np.min(finite_vals))

    key = method.strip().lower()
    if key not in ("bfs", "dijkstra", "astar"):
        raise ValueError(f"Unsupported search method {method!r}; choose 'bfs', 'dijkstra', or 'astar'.")
    if heuristic_weight < 0.0:
        raise ValueError("heuristic_weight must be >= 0.")

    moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)]
    if allow_diagonal:
        s2 = math.sqrt(2.0)
        moves.extend([(-1, -1, s2), (-1, 1, s2), (1, -1, s2), (1, 1, s2)])

    visited_order = np.full((h, w), -1, dtype=int)
    parent_r = np.full((h, w), -1, dtype=int)
    parent_c = np.full((h, w), -1, dtype=int)

    if key == "bfs":
        q: deque[tuple[int, int]] = deque([(sr, sc)])
        seen = np.zeros((h, w), dtype=bool)
        seen[sr, sc] = True
        exp_cnt = 0
        found = False
        while q:
            r, c = q.popleft()
            visited_order[r, c] = exp_cnt
            exp_cnt += 1
            if (r, c) == (gr, gc):
                found = True
                break
            for dr, dc, _ in moves:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and not seen[nr, nc] and math.isfinite(grid[nr, nc]):
                    seen[nr, nc] = True
                    parent_r[nr, nc] = r
                    parent_c[nr, nc] = c
                    q.append((nr, nc))
        if not found:
            return {
                "found": False,
                "path": [],
                "total_cost": math.inf,
                "nodes_expanded": exp_cnt,
                "visited_order": visited_order,
            }
        path: list[tuple[int, int]] = []
        cr, cc = gr, gc
        while (cr, cc) != (sr, sc):
            path.append((cr, cc))
            cr, cc = int(parent_r[cr, cc]), int(parent_c[cr, cc])
        path.append((sr, sc))
        path.reverse()
        cost_sum = sum(
            math.hypot(r - pr, c - pc) * float(grid[r, c])
            for (pr, pc), (r, c) in zip(path[:-1], path[1:])
        )
        return {
            "found": True,
            "path": path,
            "total_cost": cost_sum,
            "nodes_expanded": exp_cnt,
            "visited_order": visited_order,
        }

    def _heuristic(r: int, c: int) -> float:
        if key == "dijkstra" or heuristic_weight == 0.0:
            return 0.0
        dr = abs(gr - r)
        dc = abs(gc - c)
        dist_lb = (math.hypot(dr, dc) if allow_diagonal else float(dr + dc))
        return float(heuristic_weight) * c_min * dist_lb

    g_cost = np.full((h, w), math.inf, dtype=float)
    closed = np.zeros((h, w), dtype=bool)
    g_cost[sr, sc] = 0.0
    tie = 0
    pq: list[tuple[float, int, int, int]] = [(_heuristic(sr, sc), tie, sr, sc)]
    exp_cnt = 0
    found = False

    while pq:
        _, _, r, c = heapq.heappop(pq)
        if closed[r, c]:
            continue
        closed[r, c] = True
        visited_order[r, c] = exp_cnt
        exp_cnt += 1
        if (r, c) == (gr, gc):
            found = True
            break
        base_g = g_cost[r, c]
        for dr, dc, step_len in moves:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not closed[nr, nc] and math.isfinite(grid[nr, nc]):
                ng = base_g + step_len * float(grid[nr, nc])
                if ng < g_cost[nr, nc] - 1e-13:
                    g_cost[nr, nc] = ng
                    parent_r[nr, nc] = r
                    parent_c[nr, nc] = c
                    tie += 1
                    heapq.heappush(pq, (ng + _heuristic(nr, nc), tie, nr, nc))

    if not found:
        return {
            "found": False,
            "path": [],
            "total_cost": math.inf,
            "nodes_expanded": exp_cnt,
            "visited_order": visited_order,
        }

    path = []
    cr, cc = gr, gc
    while (cr, cc) != (sr, sc):
        path.append((cr, cc))
        cr, cc = int(parent_r[cr, cc]), int(parent_c[cr, cc])
    path.append((sr, sc))
    path.reverse()
    return {
        "found": True,
        "path": path,
        "total_cost": float(g_cost[gr, gc]),
        "nodes_expanded": exp_cnt,
        "visited_order": visited_order,
    }
