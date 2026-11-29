"""Shannon information metrics, fault-isolation trees, and sublinear O(1)-space streaming sketches."""

from __future__ import annotations

import hashlib
import math
from collections import Counter

import numpy as np


def shannon_entropy_metrics(p: np.ndarray, q: np.ndarray | None = None) -> dict:
    """Evaluate Shannon entropy H(p) [bits], efficiency H/log2(K), and optional KL divergence D_KL(p || q) [bits]."""
    p_arr = np.asarray(p, dtype=float).ravel()
    if p_arr.size == 0 or np.any(p_arr < 0.0) or np.sum(p_arr) <= 0.0:
        raise ValueError("Require non-empty non-negative probability vector p with positive sum.")
    p_norm = p_arr / np.sum(p_arr)
    nz = p_norm > 0.0
    h_bits = -float(np.sum(p_norm[nz] * np.log2(p_norm[nz])))
    h_max = math.log2(p_norm.size) if p_norm.size > 1 else 0.0
    eff = (h_bits / h_max) if h_max > 0.0 else 1.0

    kl_bits = None
    cross_bits = None
    if q is not None:
        q_arr = np.asarray(q, dtype=float).ravel()
        if q_arr.size != p_norm.size or np.any(q_arr < 0.0) or np.sum(q_arr) <= 0.0:
            raise ValueError("q must match p length with non-negative entries and positive sum.")
        q_norm = q_arr / np.sum(q_arr)
        if np.any((p_norm > 0.0) & (q_norm <= 0.0)):
            kl_bits = math.inf
            cross_bits = math.inf
        else:
            cross_bits = -float(np.sum(p_norm[nz] * np.log2(q_norm[nz])))
            kl_bits = max(0.0, cross_bits - h_bits)

    return {
        "entropy_bits": h_bits,
        "max_entropy_bits": h_max,
        "efficiency": eff,
        "kl_divergence_bits": kl_bits,
        "cross_entropy_bits": cross_bits,
    }


def optimal_fault_diagnosis_tree(fault_probs: np.ndarray, test_matrix: np.ndarray) -> dict:
    """Build a binary fault-isolation tree by greedily selecting tests maximizing Shannon mutual information."""
    probs = np.asarray(fault_probs, dtype=float).ravel()
    tmat = np.asarray(test_matrix, dtype=int)
    if probs.size < 2 or np.any(probs <= 0.0) or tmat.ndim != 2 or tmat.shape[1] != probs.size:
        raise ValueError("Require strictly positive fault_probs (M >= 2) and binary test_matrix of shape (T, M).")
    if np.any((tmat != 0) & (tmat != 1)):
        raise ValueError("test_matrix entries must be binary (0 or 1).")
    probs = probs / np.sum(probs)
    h_lb = shannon_entropy_metrics(probs)["entropy_bits"]

    def _build(candidates: list[int]) -> tuple[dict, float]:
        # Returns (subtree_dict, expected_tests_weighted_by_subset_prob)
        sub_p = probs[candidates]
        tot_w = float(np.sum(sub_p))
        if len(candidates) == 1:
            return {"leaf_fault": candidates[0]}, 0.0

        # Pick test row splitting candidates with probability closest to 50/50 (maximizes binary H(split)):
        best_t = -1
        best_gain = -1.0
        best_zeros: list[int] = []
        best_ones: list[int] = []
        for t_idx in range(tmat.shape[0]):
            zeros = [c for c in candidates if tmat[t_idx, c] == 0]
            ones = [c for c in candidates if tmat[t_idx, c] == 1]
            if not zeros or not ones:
                continue
            p1 = float(np.sum(probs[ones])) / tot_w
            p0 = 1.0 - p1
            gain = -(p0 * math.log2(p0) + p1 * math.log2(p1))
            if gain > best_gain + 1e-14:
                best_gain = gain
                best_t = t_idx
                best_zeros = zeros
                best_ones = ones

        if best_t < 0:
            raise ValueError(f"Fault subset {candidates} is indistinguishable under the supplied test_matrix.")
        tree_0, cost_0 = _build(best_zeros)
        tree_1, cost_1 = _build(best_ones)
        return {"test_index": best_t, "if_0": tree_0, "if_1": tree_1}, tot_w + cost_0 + cost_1

    tree, exp_tests = _build(list(range(probs.size)))
    return {
        "expected_tests": float(exp_tests),
        "shannon_lower_bound_bits": h_lb,
        "redundancy_bits": float(exp_tests - h_lb),
        "tree": tree,
    }


def vitter_reservoir_sample(stream: np.ndarray, k_sample: int, seed: int = 42) -> np.ndarray:
    """Draw an exact uniform subset of size k_sample in one O(N) pass and O(k) memory via Vitter's Algorithm R."""
    arr = np.asarray(stream).ravel()
    k = int(k_sample)
    if k < 1 or k > arr.size:
        raise ValueError("Require 1 <= k_sample <= len(stream).")
    rng = np.random.default_rng(seed)
    reservoir = arr[:k].copy()
    for t in range(k, arr.size):
        j = int(rng.integers(0, t + 1))
        if j < k:
            reservoir[j] = arr[t]
    return reservoir


def _double_hash_positions(item: str, m_buckets: int, k_count: int) -> list[int]:
    digest = hashlib.sha256(item.encode("utf-8")).digest()
    h1 = int.from_bytes(digest[:8], "big")
    h2 = int.from_bytes(digest[8:16], "big") | 1
    return [int((h1 + r * h2) % m_buckets) for r in range(k_count)]


def bloom_filter_simulate(
    items_insert: list[str],
    items_query: list[str],
    m_bits: int,
    k_hashes: int | None = None,
) -> dict:
    """Simulate a m_bits Bloom Filter with optimal or user-specified k_hashes; verifies zero false negatives."""
    n_ins = len(set(items_insert))
    if m_bits < 8 or n_ins < 1:
        raise ValueError("Require m_bits >= 8 and at least one inserted item.")
    k = max(1, round((m_bits / n_ins) * math.log(2.0))) if k_hashes is None else int(k_hashes)
    if k < 1:
        raise ValueError("k_hashes must be >= 1.")

    bits = np.zeros(int(m_bits), dtype=bool)
    inserted_truth = set(items_insert)
    for item in items_insert:
        for pos in _double_hash_positions(item, int(m_bits), k):
            bits[pos] = True

    fp = 0
    fn = 0
    neg_queries = 0
    for q in items_query:
        present_est = all(bool(bits[pos]) for pos in _double_hash_positions(q, int(m_bits), k))
        present_true = q in inserted_truth
        if present_true and not present_est:
            fn += 1
        elif (not present_true) and present_est:
            fp += 1
        if not present_true:
            neg_queries += 1

    emp_fpr = (fp / neg_queries) if neg_queries > 0 else 0.0
    theo_fpr = (1.0 - math.exp(-k * n_ins / float(m_bits))) ** k
    return {
        "k_hashes": k,
        "bits_set_fraction": float(np.mean(bits)),
        "false_positives": fp,
        "false_negatives": fn,
        "empirical_fpr": emp_fpr,
        "theoretical_fpr": theo_fpr,
    }


def count_min_sketch_frequencies(stream_items: list[str], width_w: int, depth_d: int) -> dict:
    """Estimate item frequencies in O(w*d) memory via Count-Min Sketch (guaranteed zero underestimation)."""
    w = int(width_w)
    d = int(depth_d)
    if w < 2 or d < 1 or not stream_items:
        raise ValueError("Require width_w >= 2, depth_d >= 1, and non-empty stream_items.")

    table = np.zeros((d, w), dtype=np.int64)
    for item in stream_items:
        digest = hashlib.sha256(item.encode("utf-8")).digest()
        h1 = int.from_bytes(digest[:8], "big")
        h2 = int.from_bytes(digest[8:16], "big") | 1
        for r in range(d):
            col = (h1 + (r + 1) * h2 + 0x9E3779B97F4A7C15 * r) % w
            table[r, col] += 1

    exact = dict(Counter(stream_items))
    estimates: dict[str, int] = {}
    errors: list[int] = []
    for item, true_c in exact.items():
        digest = hashlib.sha256(item.encode("utf-8")).digest()
        h1 = int.from_bytes(digest[:8], "big")
        h2 = int.from_bytes(digest[8:16], "big") | 1
        est = min(
            int(table[r, (h1 + (r + 1) * h2 + 0x9E3779B97F4A7C15 * r) % w])
            for r in range(d)
        )
        estimates[item] = est
        errors.append(est - true_c)

    return {
        "estimates": estimates,
        "exact_counts": exact,
        "min_overestimate": min(errors),
        "max_overestimate": max(errors),
        "mean_overestimate": float(np.mean(errors)),
        "epsilon_bound_per_N": math.e / w,
    }
