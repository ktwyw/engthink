"""Representation, IEEE-754 compensated invariants, exact Buckingham-Pi nullspace, and loop partitioning."""

from __future__ import annotations

import math
import struct
from fractions import Fraction

import numpy as np


def ieee754_float64_inspect(x: float) -> dict:
    """Decompose a Python/NumPy float64 into its exact 64-bit IEEE-754 sign, exponent, mantissa, and ulp."""
    val = float(x)
    bits = struct.unpack(">Q", struct.pack(">d", val))[0]
    sign_bit = (bits >> 63) & 0x1
    biased_exp = (bits >> 52) & 0x7FF
    mantissa_int = bits & ((1 << 52) - 1)

    if biased_exp == 0:
        kind = "zero" if mantissa_int == 0 else "subnormal"
        unbiased_exp = -1022
        reconstructed = ((-1.0) ** sign_bit) * (mantissa_int / (2.0**52)) * (2.0 ** (-1022))
    elif biased_exp == 0x7FF:
        kind = "inf" if mantissa_int == 0 else "nan"
        unbiased_exp = None
        reconstructed = val
    else:
        kind = "normal"
        unbiased_exp = int(biased_exp) - 1023
        reconstructed = ((-1.0) ** sign_bit) * (1.0 + mantissa_int / (2.0**52)) * (2.0**unbiased_exp)

    return {
        "value": val,
        "kind": kind,
        "sign_bit": int(sign_bit),
        "biased_exponent": int(biased_exp),
        "unbiased_exponent": unbiased_exp,
        "mantissa_int": int(mantissa_int),
        "bitstring_64": f"{bits:064b}",
        "ulp": math.ulp(val) if math.isfinite(val) else math.nan,
        "next_up": math.nextafter(val, math.inf),
        "reconstructed": reconstructed,
    }


def kahan_babuska_sum(values: np.ndarray) -> dict:
    """Compare naive left-to-right float64 summation against Kahan (1965) and Neumaier/Babuska compensated sums."""
    arr = np.asarray(values, dtype=np.float64).ravel()

    naive_s = 0.0
    for v in arr:
        naive_s = float(naive_s + float(v))

    # Classical Kahan compensated summation:
    kahan_s = 0.0
    c_kahan = 0.0
    for v in arr:
        y = float(v) - c_kahan
        t = kahan_s + y
        c_kahan = (t - kahan_s) - y
        kahan_s = t

    # Neumaier (1974) / Babuska symmetric compensation (handles |v| > |sum| cleanly):
    neu_s = 0.0
    c_neu = 0.0
    for v in arr:
        fv = float(v)
        t = neu_s + fv
        if abs(neu_s) >= abs(fv):
            c_neu += (neu_s - t) + fv
        else:
            c_neu += (fv - t) + neu_s
        neu_s = t
    neumaier_total = neu_s + c_neu

    exact_ref = math.fsum(float(v) for v in arr)
    return {
        "naive_sum": naive_s,
        "kahan_sum": kahan_s,
        "neumaier_sum": neumaier_total,
        "exact_fsum": exact_ref,
        "naive_abs_error": abs(naive_s - exact_ref),
        "neumaier_abs_error": abs(neumaier_total - exact_ref),
    }


def welford_streaming_stats(values: np.ndarray) -> dict:
    """Compute single-pass Welford (1962) streaming mean/variance vs. cancellation-prone E[x^2] - E[x]^2."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Require at least one sample.")

    n = 0
    mean = 0.0
    m2 = 0.0
    sum_x = 0.0
    sum_x2 = 0.0
    for v in arr:
        fv = float(v)
        n += 1
        delta = fv - mean
        mean += delta / n
        delta2 = fv - mean
        m2 += delta * delta2
        sum_x += fv
        sum_x2 += fv * fv

    var_pop = m2 / n
    var_samp = m2 / (n - 1) if n > 1 else 0.0
    naive_mean = sum_x / n
    naive_var_pop = (sum_x2 / n) - (naive_mean * naive_mean)
    return {
        "count": n,
        "mean": mean,
        "variance_pop": var_pop,
        "variance_sample": var_samp,
        "std_sample": math.sqrt(max(0.0, var_samp)),
        "naive_formula_variance_pop": naive_var_pop,
    }


def stable_logsumexp(log_weights: np.ndarray) -> dict:
    """Evaluate log(sum_i exp(z_i)) and softmax probabilities without overflow/underflow via max-shift invariant."""
    z = np.asarray(log_weights, dtype=np.float64).ravel()
    if z.size == 0:
        raise ValueError("log_weights must be non-empty.")
    m = float(np.max(z))
    if not math.isfinite(m):
        raise ValueError("log_weights must contain finite values.")
    shifted = np.exp(z - m)
    s = float(np.sum(shifted))
    return {"log_sum_exp": m + math.log(s), "probabilities": shifted / s, "shift_max": m}


def buckingham_pi_nullspace(dim_matrix: np.ndarray, var_names: list[str] | None = None) -> dict:
    """Compute an exact primitive-integer Buckingham-Pi nullspace basis solving D @ pi = 0 via Fraction RREF."""
    d_in = np.asarray(dim_matrix)
    if d_in.ndim != 2 or d_in.shape[0] == 0 or d_in.shape[1] == 0:
        raise ValueError("dim_matrix must be a non-empty 2-D array of shape (n_dims, n_vars).")
    m_dims, n_vars = d_in.shape
    names = [f"v{j}" for j in range(n_vars)] if var_names is None else list(var_names)
    if len(names) != n_vars:
        raise ValueError("var_names length must equal dim_matrix.shape[1].")

    mat = [[Fraction(val).limit_denominator(10**6) for val in row] for row in d_in.tolist()]
    pivot_cols: list[int] = []
    r_piv = 0
    for col in range(n_vars):
        if r_piv >= m_dims:
            break
        sel = None
        for r in range(r_piv, m_dims):
            if mat[r][col] != 0:
                sel = r
                break
        if sel is None:
            continue
        mat[r_piv], mat[sel] = mat[sel], mat[r_piv]
        pv = mat[r_piv][col]
        mat[r_piv] = [entry / pv for entry in mat[r_piv]]
        for r in range(m_dims):
            if r != r_piv and mat[r][col] != 0:
                fac = mat[r][col]
                mat[r] = [mat[r][c] - fac * mat[r_piv][c] for c in range(n_vars)]
        pivot_cols.append(col)
        r_piv += 1

    rank = len(pivot_cols)
    free_cols = [c for c in range(n_vars) if c not in pivot_cols]
    basis_int: list[list[int]] = []
    formatted: list[str] = []

    for f_col in free_cols:
        vec_q = [Fraction(0) for _ in range(n_vars)]
        vec_q[f_col] = Fraction(1)
        for row_idx, p_col in enumerate(pivot_cols):
            vec_q[p_col] = -mat[row_idx][f_col]

        lcm_den = 1
        for q in vec_q:
            lcm_den = math.lcm(lcm_den, q.denominator)
        ints = [int(q * lcm_den) for q in vec_q]
        nz = [abs(v) for v in ints if v != 0]
        g = nz[0]
        for val in nz[1:]:
            g = math.gcd(g, val)
        ints = [v // g for v in ints]
        if ints[f_col] < 0:
            ints = [-v for v in ints]
        basis_int.append(ints)

        num_terms = [f"{names[j]}^{ints[j]}" if ints[j] != 1 else names[j] for j in range(n_vars) if ints[j] > 0]
        den_terms = [f"{names[j]}^{-ints[j]}" if ints[j] != -1 else names[j] for j in range(n_vars) if ints[j] < 0]
        lhs = " * ".join(num_terms) if num_terms else "1"
        rhs = " * ".join(den_terms)
        formatted.append(f"{lhs} / ({rhs})" if rhs else lhs)

    pi_arr = np.array(basis_int, dtype=int) if basis_int else np.zeros((0, n_vars), dtype=int)
    residual = float(np.max(np.abs(np.asarray(dim_matrix, dtype=float) @ pi_arr.T))) if pi_arr.size else 0.0
    return {
        "rank": rank,
        "n_pi_groups": len(free_cols),
        "pivot_columns": pivot_cols,
        "free_columns": free_cols,
        "pi_exponents": pi_arr,
        "formatted_groups": formatted,
        "nullspace_residual": residual,
    }


def dutch_national_flag_partition(arr: np.ndarray, low_pivot: float, high_pivot: float) -> dict:
    """Dijkstra 3-way loop-invariant partition (< low_pivot | [low_pivot, high_pivot] | > high_pivot) in O(N)."""
    if low_pivot > high_pivot:
        raise ValueError("Require low_pivot <= high_pivot.")
    out = np.asarray(arr, dtype=float).ravel().copy()
    lo = 0
    mid = 0
    hi = out.size - 1
    comparisons = 0
    swaps = 0
    # Loop invariant: out[:lo] < low_pivot <= out[lo:mid] <= high_pivot < out[hi+1:]
    while mid <= hi:
        comparisons += 1
        if out[mid] < low_pivot:
            out[lo], out[mid] = out[mid], out[lo]
            swaps += 1
            lo += 1
            mid += 1
        else:
            comparisons += 1
            if out[mid] > high_pivot:
                out[mid], out[hi] = out[hi], out[mid]
                swaps += 1
                hi -= 1
            else:
                mid += 1
    return {"partitioned": out, "boundaries": (lo, mid), "comparisons": comparisons, "swaps": swaps}
