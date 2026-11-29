"""Bellman dynamic programming: 0/1 resource allocation, sequence alignment, 2-D seam carving, and storage control."""

from __future__ import annotations

import numpy as np


def knapsack_01_dp(weights: np.ndarray, values: np.ndarray, capacity: int) -> dict:
    """Solve exact 0/1 integer-capacity knapsack via dynamic programming with subset backpointer reconstruction."""
    w = np.asarray(weights, dtype=int).ravel()
    v = np.asarray(values, dtype=float).ravel()
    cap = int(capacity)
    if w.size != v.size or cap < 0 or np.any(w <= 0):
        raise ValueError("Require matching positive integer weights, values, and capacity >= 0.")

    n = w.size
    dp = np.zeros((n + 1, cap + 1), dtype=float)
    for i in range(1, n + 1):
        wi = int(w[i - 1])
        vi = float(v[i - 1])
        dp[i, :] = dp[i - 1, :]
        if wi <= cap:
            cand = dp[i - 1, : cap + 1 - wi] + vi
            dp[i, wi:] = np.maximum(dp[i, wi:], cand)

    chosen: list[int] = []
    rem = cap
    for i in range(n, 0, -1):
        if dp[i, rem] > dp[i - 1, rem] + 1e-12:
            chosen.append(i - 1)
            rem -= int(w[i - 1])
    chosen.reverse()
    return {
        "max_value": float(dp[n, cap]),
        "selected_indices": chosen,
        "total_weight": int(sum(w[idx] for idx in chosen)),
        "dp_states_evaluated": n * (cap + 1),
    }


def sequence_alignment_dp(
    seq_a: str,
    seq_b: str,
    match_score: float = 2.0,
    mismatch_penalty: float = -1.0,
    gap_penalty: float = -2.0,
) -> dict:
    """Needleman-Wunsch global sequence alignment DP with exact backpointer alignment & edit-distance support."""
    m, n = len(seq_a), len(seq_b)
    dp = np.zeros((m + 1, n + 1), dtype=float)
    ptr = np.zeros((m + 1, n + 1), dtype=int)  # 0: diag, 1: up (gap in B), 2: left (gap in A)

    for i in range(1, m + 1):
        dp[i, 0] = i * float(gap_penalty)
        ptr[i, 0] = 1
    for j in range(1, n + 1):
        dp[0, j] = j * float(gap_penalty)
        ptr[0, j] = 2

    for i in range(1, m + 1):
        ca = seq_a[i - 1]
        for j in range(1, n + 1):
            sub = float(match_score) if ca == seq_b[j - 1] else float(mismatch_penalty)
            s_diag = dp[i - 1, j - 1] + sub
            s_up = dp[i - 1, j] + float(gap_penalty)
            s_left = dp[i, j - 1] + float(gap_penalty)
            if s_diag >= s_up and s_diag >= s_left:
                dp[i, j] = s_diag
                ptr[i, j] = 0
            elif s_up >= s_left:
                dp[i, j] = s_up
                ptr[i, j] = 1
            else:
                dp[i, j] = s_left
                ptr[i, j] = 2

    al_a: list[str] = []
    al_b: list[str] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ptr[i, j] == 0:
            al_a.append(seq_a[i - 1])
            al_b.append(seq_b[j - 1])
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or ptr[i, j] == 1):
            al_a.append(seq_a[i - 1])
            al_b.append("-")
            i -= 1
        else:
            al_a.append("-")
            al_b.append(seq_b[j - 1])
            j -= 1

    return {
        "score": float(dp[m, n]),
        "aligned_a": "".join(reversed(al_a)),
        "aligned_b": "".join(reversed(al_b)),
        "dp_matrix": dp,
    }


def edit_distance_dp(seq_a: str, seq_b: str) -> int:
    """Compute exact Wagner-Fischer Levenshtein edit distance via Needleman-Wunsch (0, -1, -1) duality."""
    res = sequence_alignment_dp(seq_a, seq_b, match_score=0.0, mismatch_penalty=-1.0, gap_penalty=-1.0)
    return int(round(-res["score"]))


def seam_carving_min_energy(energy_map: np.ndarray) -> dict:
    """Find the minimum-energy 8-connected top-to-bottom vertical seam in a 2-D field via Avidan-Shamir DP."""
    e_map = np.asarray(energy_map, dtype=float)
    if e_map.ndim != 2 or e_map.shape[0] < 2 or e_map.shape[1] < 2 or np.any(e_map < 0.0):
        raise ValueError("Require non-negative 2-D energy_map with shape >= (2, 2).")
    h, w = e_map.shape
    cum = np.zeros_like(e_map)
    back = np.zeros((h, w), dtype=int)
    cum[0, :] = e_map[0, :]

    for r in range(1, h):
        prev = cum[r - 1, :]
        for c in range(w):
            c_lo = max(0, c - 1)
            c_hi = min(w - 1, c + 1)
            best_prev_c = c_lo + int(np.argmin(prev[c_lo : c_hi + 1]))
            back[r, c] = best_prev_c
            cum[r, c] = e_map[r, c] + prev[best_prev_c]

    seam = np.zeros(h, dtype=int)
    seam[-1] = int(np.argmin(cum[-1, :]))
    min_e = float(cum[-1, seam[-1]])
    for r in range(h - 1, 0, -1):
        seam[r - 1] = back[r, seam[r]]

    return {"seam_cols": seam, "min_total_energy": min_e, "cumulative_energy_map": cum}


def stochastic_bellman_storage(
    prices: np.ndarray,
    inflow_scenarios: np.ndarray,
    inflow_probs: np.ndarray,
    n_soc_states: int = 21,
    max_capacity: float = 100.0,
    max_rate: float = 25.0,
    efficiency: float = 0.92,
    terminal_value_per_unit: float = 0.0,
) -> dict:
    """Backward-induction Stochastic Bellman DP for battery/reservoir dispatch under uncertain inflows."""
    pr = np.asarray(prices, dtype=float).ravel()
    inf_s = np.asarray(inflow_scenarios, dtype=float).ravel()
    inf_p = np.asarray(inflow_probs, dtype=float).ravel()
    if pr.size < 1 or inf_s.size != inf_p.size or not np.isclose(np.sum(inf_p), 1.0) or np.any(inf_p < 0.0):
        raise ValueError("Require non-empty prices and valid probability distribution inflow_probs summing to 1.")
    if n_soc_states < 3 or max_capacity <= 0.0 or max_rate <= 0.0 or not (0.0 < efficiency <= 1.0):
        raise ValueError("Invalid storage state/rate/efficiency parameters.")

    t_hor = pr.size
    soc_grid = np.linspace(0.0, float(max_capacity), int(n_soc_states))
    # Action a in [-max_rate, +max_rate]: a > 0 charges from grid, a < 0 discharges to grid.
    actions = np.linspace(-float(max_rate), float(max_rate), 11)

    val = np.zeros((t_hor + 1, soc_grid.size), dtype=float)
    val[t_hor, :] = float(terminal_value_per_unit) * soc_grid
    opt_act = np.zeros((t_hor, soc_grid.size), dtype=float)

    for t in range(t_hor - 1, -1, -1):
        price_t = float(pr[t])
        v_next = val[t + 1, :]
        for si, s_cur in enumerate(soc_grid):
            best_q = -np.inf
            best_a = 0.0
            for a in actions:
                if a >= 0.0:
                    # Buying power `a` costs price_t * a and adds efficiency * a to storage:
                    reward = -price_t * a
                    ds_ctrl = float(efficiency) * a
                else:
                    # Discharging `-a` from storage cannot exceed current s_cur; delivers efficiency * (-a) to grid:
                    if -a > s_cur + 1e-12:
                        continue
                    reward = price_t * float(efficiency) * (-a)
                    ds_ctrl = a
                s_next_vec = np.clip(s_cur + ds_ctrl + inf_s, 0.0, float(max_capacity))
                ev_future = float(np.sum(inf_p * np.interp(s_next_vec, soc_grid, v_next)))
                q_tot = reward + ev_future
                if q_tot > best_q:
                    best_q = q_tot
                    best_a = float(a)
            val[t, si] = best_q
            opt_act[t, si] = best_a

    return {
        "soc_grid": soc_grid,
        "value_table": val,
        "optimal_action_table": opt_act,
        "expected_optimal_profit_from_zero": float(val[0, 0]),
    }
