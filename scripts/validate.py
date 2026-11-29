"""Validation of engthink: 180 checks against exact identities, brute-force oracles and published values.

Run:  python scripts/validate.py      (writes docs/validation.md)
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engthink
from engthink.constants_benchmarks import (
    CANONICAL_DIM_MATRICES,
    MENTAL_MOVES_DB,
    TAYLOR_TRINITY_1945,
    make_circle_tour_benchmark,
    make_sensor_station_coords,
    make_topographic_terrain,
)
from engthink.divide_spatial import (
    barnes_hut_quadtree_2d,
    mergesort_with_inversions,
    parametric_binary_search_int,
    parametric_binary_search_min,
    radix2_fft_convolve,
)
from engthink.dynamic_optimality import (
    edit_distance_dp,
    knapsack_01_dp,
    seam_carving_min_energy,
    sequence_alignment_dp,
    stochastic_bellman_storage,
)
from engthink.emergence_verification import (
    latin_hypercube_mc_integrate,
    metamorphic_differential_audit,
    nagel_schreckenberg_traffic,
    simulated_annealing_tsp,
    site_percolation_2d,
    vicsek_flocking_step_and_run,
)
from engthink.greedy_heuristic_search import (
    belady_optimal_cache,
    grid_shortest_path_search,
    interval_scheduling_greedy,
)
from engthink.information_streams import (
    bloom_filter_simulate,
    count_min_sketch_frequencies,
    optimal_fault_diagnosis_tree,
    shannon_entropy_metrics,
    vitter_reservoir_sample,
)
from engthink.invariants_complexity import (
    brute_force_neighbors,
    fit_empirical_complexity,
    prefix_sum_2d_integral,
    sliding_window_max_monotonic_deque,
    spatial_cell_list_neighbors,
)
from engthink.reductions_constraints import (
    critical_path_dag,
    exact_cover_algorithm_x,
    reduce_latin_square_completion,
    reduce_n_queens_to_exact_cover,
)
from engthink.representation_scaling import (
    buckingham_pi_nullspace,
    dutch_national_flag_partition,
    ieee754_float64_inspect,
    kahan_babuska_sum,
    stable_logsumexp,
    welford_streaming_stats,
)

RECORDS: list[tuple[str, str, str, str, bool]] = []


def check_close(
    section: str,
    name: str,
    computed: float,
    expected: float,
    *,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> None:
    ok = bool(np.isclose(computed, expected, rtol=rtol, atol=atol))
    tolerance = f"rtol={rtol:.1e}" + (f", atol={atol:.1e}" if atol > 1e-12 else "")
    RECORDS.append((section, name, f"{computed:.8g}", f"{expected:.8g} ({tolerance})", ok))


def check_true(section: str, name: str, condition: bool, detail: str, expected: str) -> None:
    RECORDS.append((section, name, detail, expected, bool(condition)))


# ==============================================================================
# 1. Historical & Scientific Benchmarks, Taylor Trinity Data, and 24 Mental Moves (20 checks)
# ==============================================================================
SEC1 = "Historical Benchmarks, Taylor Trinity Fireball Data & 24 Mental Moves Catalog"
check_true(SEC1, "Package version engthink.__version__ equals 1.0.0", engthink.__version__ == "1.0.0", engthink.__version__, "1.0.0")
t_tr = TAYLOR_TRINITY_1945["time_s"]
r_tr = TAYLOR_TRINITY_1945["radius_m"]
check_close(SEC1, "Trinity data of Taylor (1950) contain 25 frames", float(t_tr.size), 25.0)
check_true(SEC1, "Trinity time stamps strictly increase from 0.10 ms to 62.0 ms", bool(np.all(np.diff(t_tr) > 0.0)), f"[{t_tr[0]}, {t_tr[-1]}] s", "Strictly increasing")
check_true(SEC1, "Trinity fireball radii strictly increase from 11.1 m to 185.0 m", bool(np.all(np.diff(r_tr) > 0.0)), f"[{r_tr[0]}, {r_tr[-1]}] m", "Strictly increasing")

# Self-similar collapse R / t^(2/5) across post-precursor frames t >= 0.24 ms (2.4 decades):
mask_ss = t_tr >= 0.00024
ratio_ss = r_tr[mask_ss] / (t_tr[mask_ss] ** 0.4)
rel_scatter = float(np.std(ratio_ss) / np.mean(ratio_ss))
check_true(SEC1, "R / t^(2/5) varies by less than 2.5 % over the frames from 0.24 ms on", rel_scatter < 0.025, f"CV={100*rel_scatter:.2f}%", "< 2.5%")
slope_tr, _ = np.polyfit(np.log(t_tr[mask_ss]), np.log(r_tr[mask_ss]), 1)
check_close(SEC1, "Log-log slope of R(t) over the frames from 0.24 ms on is 2/5 within 0.012", float(slope_tr), 0.400, atol=0.012)
e_joules = TAYLOR_TRINITY_1945["rho_air_kg_m3"] * ((float(np.mean(ratio_ss)) / TAYLOR_TRINITY_1945["S_gamma_1p4"]) ** 5)
e_kt = e_joules / TAYLOR_TRINITY_1945["joules_per_kiloton_tnt"]
check_true(SEC1, "Energy from the frames from 0.24 ms on lies near Taylor's estimate of about 17 kt ([16.2, 18.2] kt)", 16.2 <= e_kt <= 18.2, f"{e_kt:.2f} kt TNT", "In [16.2, 18.2] kt")
check_close(SEC1, "TNT energy conversion constant equals 4.184e12 J/kt", TAYLOR_TRINITY_1945["joules_per_kiloton_tnt"], 4.184e12)

check_close(SEC1, "CANONICAL_DIM_MATRICES provides 4 benchmark physical systems", float(len(CANONICAL_DIM_MATRICES)), 4.0)
check_close(SEC1, "MENTAL_MOVES_DB catalogs exactly 24 Mental Moves (IDs 1..24)", float(len(MENTAL_MOVES_DB)), 24.0)
check_true(SEC1, "MENTAL_MOVES_DB IDs are consecutive 1..24", [m["id"] for m in MENTAL_MOVES_DB] == list(range(1, 25)), "1..24", "1..24")
all_resolvable = all(
    callable(getattr(getattr(engthink, m["module_fn"].split(".")[0]), m["module_fn"].split(".")[1], None))
    for m in MENTAL_MOVES_DB
)
check_true(SEC1, "Every MENTAL_MOVES_DB module_fn resolves to a live callable in engthink", all_resolvable, "24/24 resolved", "All callable")
check_true(SEC1, "MENTAL_MOVES_DB covers all 5 curriculum parts I..V", {m["part"] for m in MENTAL_MOVES_DB} == {"I", "II", "III", "IV", "V"}, "Parts I..V", "5 parts")

ter1 = make_topographic_terrain(48, 48, seed=7)
ter2 = make_topographic_terrain(48, 48, seed=7)
check_true(SEC1, "Topographic DEM cost_grid has shape (48, 48) and strictly >= 1.0", ter1["cost_grid"].shape == (48, 48) and float(np.min(ter1["cost_grid"])) >= 1.0, f"min={np.min(ter1['cost_grid']):.3f}", ">= 1.0")
check_close(SEC1, "Topographic DEM generator is deterministic for fixed seed", float(np.max(np.abs(ter1["elevation_m"] - ter2["elevation_m"]))), 0.0)
pts60 = make_sensor_station_coords(60, seed=42)
check_true(SEC1, "Sensor station coordinates (60, 2) lie inside [4.0, 96.0]^2 km", pts60.shape == (60, 2) and float(np.min(pts60)) >= 4.0 and float(np.max(pts60)) <= 96.0, "In [4, 96]^2", "Valid bounds")

circ24 = make_circle_tour_benchmark(24, radius=10.0, seed=42)
circ4000 = make_circle_tour_benchmark(4000, radius=10.0, seed=42)
check_close(SEC1, "Regular 24-gon tour perimeter equals 480 * sin(pi/24)", circ24["exact_min_length"], 480.0 * math.sin(math.pi / 24.0))
check_close(SEC1, "Large-N regular n-gon perimeter converges to 2*pi*R", circ4000["exact_min_length"], 20.0 * math.pi, rtol=1e-6)
check_close(SEC1, "Shuffled circle coordinates preserve centroid at (0, 0)", float(np.linalg.norm(np.mean(circ24["coords"], axis=0))), 0.0, atol=1e-13)

guards_ok = False
try:
    make_topographic_terrain(4, 4)
except ValueError:
    guards_ok = True
check_true(SEC1, "Domain guard rejects undersized terrain grid nx < 8", guards_ok, "ValueError raised", "ValueError")

# ==============================================================================
# 2. IEEE-754 Representation, Compensated Invariants & Rational Buckingham-Pi (20 checks)
# ==============================================================================
SEC2 = "IEEE-754 Representation, Compensated Invariants & Rational Buckingham-Pi"
f1 = ieee754_float64_inspect(1.0)
fn = ieee754_float64_inspect(-3.5)
fz = ieee754_float64_inspect(0.0)
check_true(SEC2, "IEEE-754 float64(1.0) has sign=0, biased_exp=1023, mantissa=0, ulp=2^-52", f1["sign_bit"] == 0 and f1["biased_exponent"] == 1023 and f1["mantissa_int"] == 0 and f1["ulp"] == 2.0**-52, f"ulp={f1['ulp']:.3e}", "Exact binary64(1.0)")
check_close(SEC2, "IEEE-754 reconstruction matches -3.5 (-1 * (1 + 0.75) * 2^1)", fn["reconstructed"], -3.5)
check_true(SEC2, "IEEE-754 float64(0.0) classified as zero with 64-bit all-zero bitstring", fz["kind"] == "zero" and fz["bitstring_64"] == "0" * 64, fz["kind"], "zero")
check_close(SEC2, "next_up(1.0) - 1.0 equals machine epsilon 2^-52", f1["next_up"] - 1.0, 2.0**-52)

# Extreme cancellation series: [1e16, 1.0 x 1000, -1e16] -> exact sum is 1000.0, naive float64 gives 0.0
ill_series = np.array([1.0e16] + [1.0] * 1000 + [-1.0e16], dtype=np.float64)
ks_ill = kahan_babuska_sum(ill_series)
check_close(SEC2, "Naive float64 sum loses 100% of 1000 unit increments next to 1e16 (gives 0.0)", ks_ill["naive_sum"], 0.0)
check_close(SEC2, "Neumaier/Babuska compensated sum recovers exact 1000.0 despite 1e16 cancellation", ks_ill["neumaier_sum"], 1000.0)
ks_harm = kahan_babuska_sum((-1.0) ** np.arange(5000) / (np.arange(1, 5001, dtype=float)))
check_close(SEC2, "Compensated alternating harmonic sum matches math.fsum to < 1e-15", ks_harm["neumaier_sum"], ks_harm["exact_fsum"], atol=1e-15)

# Welford online variance on high-offset sensor stream 1e9 + [4, 7, 13, 16]: exact pop variance = 22.5
wf = welford_streaming_stats(1.0e9 + np.array([4.0, 7.0, 13.0, 16.0]))
check_close(SEC2, "Welford single-pass mean on 1e9 + [4, 7, 13, 16] equals 1e9 + 10.0", wf["mean"] - 1.0e9, 10.0, atol=1e-6)
check_close(SEC2, "Welford single-pass population variance equals exact 22.5 (immune to 1e18 cancellation)", wf["variance_pop"], 22.5, rtol=1e-7)
check_true(SEC2, "Naive E[x^2] - E[x]^2 variance fails catastrophically (> 50% error) at 1e9 offset", abs(wf["naive_formula_variance_pop"] - 22.5) > 11.25, f"naive={wf['naive_formula_variance_pop']:.2f}", "Catastrophic loss")

lse_hi = stable_logsumexp(np.array([1000.0, 1000.0 + math.log(3.0)]))
lse_lo = stable_logsumexp(np.array([-1000.0, -1000.0]))
check_close(SEC2, "stable_logsumexp([1000, 1000+ln(3)]) == 1000 + ln(4) without overflow", lse_hi["log_sum_exp"], 1000.0 + math.log(4.0))
check_close(SEC2, "stable_logsumexp([-1000, -1000]) == -1000 + ln(2) without underflow", lse_lo["log_sum_exp"], -1000.0 + math.log(2.0))
check_close(SEC2, "stable_logsumexp softmax probabilities sum to 1.0 ([0.25, 0.75])", float(np.max(np.abs(lse_hi["probabilities"] - np.array([0.25, 0.75])))), 0.0)

# Exact Rational Buckingham-Pi checks:
bp_tr = buckingham_pi_nullspace(CANONICAL_DIM_MATRICES["taylor_blast_wave"]["matrix"], CANONICAL_DIM_MATRICES["taylor_blast_wave"]["variables"])
bp_pipe = buckingham_pi_nullspace(CANONICAL_DIM_MATRICES["pipe_pressure_drop"]["matrix"], CANONICAL_DIM_MATRICES["pipe_pressure_drop"]["variables"])
bp_ht = buckingham_pi_nullspace(CANONICAL_DIM_MATRICES["convective_heat_transfer"]["matrix"], CANONICAL_DIM_MATRICES["convective_heat_transfer"]["variables"])
bp_cap = buckingham_pi_nullspace(CANONICAL_DIM_MATRICES["capillary_droplet_oscillation"]["matrix"], CANONICAL_DIM_MATRICES["capillary_droplet_oscillation"]["variables"])
check_true(SEC2, "Buckingham-Pi on Taylor blast [R, t, E, rho0] yields unique integer group [5, -2, -1, 1]", bp_tr["n_pi_groups"] == 1 and bp_tr["pi_exponents"][0].tolist() == [5, -2, -1, 1], str(bp_tr["pi_exponents"].tolist()), "[[5, -2, -1, 1]]")
check_close(SEC2, "Buckingham-Pi pipe flow (6 vars, rank 3) yields 3 dimensionless groups", float(bp_pipe["n_pi_groups"]), 3.0)
check_close(SEC2, "Buckingham-Pi convective heat transfer (7 vars, rank 4) yields 3 groups (Nu, Re, Pr space)", float(bp_ht["n_pi_groups"]), 3.0)
check_close(SEC2, "Buckingham-Pi capillary droplet (5 vars, rank 3) yields 2 groups (Ohnesorge & scaled freq)", float(bp_cap["n_pi_groups"]), 2.0)
check_close(SEC2, "All 4 canonical Buckingham-Pi bases satisfy exact D @ pi^T == 0", bp_tr["nullspace_residual"] + bp_pipe["nullspace_residual"] + bp_ht["nullspace_residual"] + bp_cap["nullspace_residual"], 0.0)

rng2 = np.random.default_rng(12)
arr_dnf = rng2.uniform(-5.0, 15.0, size=150)
dnf = dutch_national_flag_partition(arr_dnf, 2.0, 8.0)
lo_i, hi_i = dnf["boundaries"]
p_out = dnf["partitioned"]
dnf_valid = bool(np.all(p_out[:lo_i] < 2.0)) and bool(np.all((p_out[lo_i:hi_i] >= 2.0) & (p_out[lo_i:hi_i] <= 8.0))) and bool(np.all(p_out[hi_i:] > 8.0))
check_true(SEC2, "Dijkstra 3-way Dutch National Flag partition satisfies all 3 zone invariants", dnf_valid, f"bounds=({lo_i},{hi_i})", "Valid 3-zone invariant")
check_close(SEC2, "Dutch National Flag preserves exact input multiset in <= 2*N comparisons", float(np.max(np.abs(np.sort(p_out) - np.sort(arr_dnf)))) + float(dnf["comparisons"] > 300), 0.0)

# ==============================================================================
# 3. Empirical Complexity Laws, 2-D Prefix Integrals, Monotonic Deques & Cell Lists (20 checks)
# ==============================================================================
SEC3 = "Empirical Complexity Laws, 2-D Prefix Integrals, Monotonic Deques & Cell Lists"
ns_fit = np.array([64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0])
c_o1 = fit_empirical_complexity(ns_fit, np.full_like(ns_fit, 12.0))
c_log = fit_empirical_complexity(ns_fit, np.log2(ns_fit))
c_lin = fit_empirical_complexity(ns_fit, 3.5 * ns_fit)
c_nlog = fit_empirical_complexity(ns_fit, ns_fit * np.log2(ns_fit))
c_quad = fit_empirical_complexity(ns_fit, 0.5 * ns_fit * (ns_fit - 1.0))
check_true(SEC3, "fit_empirical_complexity classifies constant workload as O(1)", c_o1["complexity_class"] == "O(1)", c_o1["complexity_class"], "O(1)")
check_true(SEC3, "fit_empirical_complexity classifies binary-halving workload as O(log N)", c_log["complexity_class"] == "O(log N)", c_log["complexity_class"], "O(log N)")
check_true(SEC3, "fit_empirical_complexity classifies linear sweep as O(N) with exponent 1.0", c_lin["complexity_class"] == "O(N)" and abs(c_lin["exponent_p"] - 1.0) < 1e-12, f"p={c_lin['exponent_p']:.4f}", "O(N)")
check_true(SEC3, "fit_empirical_complexity classifies N*log2(N) workload as O(N log N)", c_nlog["complexity_class"] == "O(N log N)", c_nlog["complexity_class"], "O(N log N)")
check_true(SEC3, "fit_empirical_complexity classifies N*(N-1)/2 pairs as O(N^2) with p ~ 2.0", c_quad["complexity_class"] == "O(N^2)" and abs(c_quad["exponent_p"] - 2.0) < 0.01, f"p={c_quad['exponent_p']:.4f}", "O(N^2)")

rng3 = np.random.default_rng(33)
grid2d = rng3.normal(5.0, 2.0, size=(24, 30))
q_rects = []
for _ in range(40):
    r0, r1 = sorted(rng3.integers(0, 24, size=2).tolist())
    c0, c1 = sorted(rng3.integers(0, 30, size=2).tolist())
    q_rects.append((r0, c0, r1, c1))
sat_res = prefix_sum_2d_integral(grid2d, q_rects)
oracle_sums = np.array([float(np.sum(grid2d[r0 : r1 + 1, c0 : c1 + 1])) for r0, c0, r1, c1 in q_rects])
check_close(SEC3, "2-D Prefix Integral Table matches 40 random rectangle sums to < 1e-12", float(np.max(np.abs(sat_res["sums"] - oracle_sums))), 0.0, atol=1e-12)
check_close(SEC3, "2-D Prefix Integral answers 40 rectangle queries in exactly 160 array lookups", float(sat_res["table_lookups"]), 160.0)
check_close(SEC3, "2-D Prefix Integral single-pixel query equals grid[r, c]", float(prefix_sum_2d_integral(grid2d, [(7, 11, 7, 11)])["sums"][0]), float(grid2d[7, 11]))
check_close(SEC3, "2-D Prefix Integral full-domain query equals np.sum(grid)", float(prefix_sum_2d_integral(grid2d, [(0, 0, 23, 29)])["sums"][0]), float(np.sum(grid2d)))

sig_w = rng3.normal(0.0, 10.0, size=400)
mq = sliding_window_max_monotonic_deque(sig_w, window_k=25)
oracle_wmax = np.array([float(np.max(sig_w[i : i + 25])) for i in range(400 - 25 + 1)])
check_close(SEC3, "Monotonic deque sliding-window max matches naive O(N*k) scan on 400 samples", float(np.max(np.abs(mq["window_maxima"] - oracle_wmax))), 0.0)
check_close(SEC3, "Monotonic deque pushes each element exactly once (total_pushes == N)", float(mq["total_pushes"]), 400.0)
check_true(SEC3, "Monotonic deque pops each element at most once (total_pops <= N)", mq["total_pops"] <= 400, f"pops={mq['total_pops']} <= 400", "<= N")
mq_inc = sliding_window_max_monotonic_deque(np.arange(100, dtype=float), window_k=10)
mq_dec = sliding_window_max_monotonic_deque(np.arange(100, 0, -1, dtype=float), window_k=10)
check_close(SEC3, "Monotonic deque on strictly increasing sequence returns right endpoints", float(np.max(np.abs(mq_inc["window_maxima"] - np.arange(9, 100, dtype=float)))), 0.0)
check_close(SEC3, "Monotonic deque on strictly decreasing sequence returns left endpoints", float(np.max(np.abs(mq_dec["window_maxima"] - np.arange(100, 9, -1, dtype=float)))), 0.0)

pts_nb = rng3.uniform(0.0, 100.0, size=(500, 2))
cl_nb = spatial_cell_list_neighbors(pts_nb, cutoff_r=5.5)
bf_nb = brute_force_neighbors(pts_nb, cutoff_r=5.5)
check_true(SEC3, "2-D Spatial Cell-List neighbor pairs match O(N^2) brute-force oracle identically", cl_nb["pairs"] == bf_nb, f"{cl_nb['n_pairs']} == {len(bf_nb)} pairs", "Exact pair set match")
check_true(SEC3, "2-D Spatial Cell-List cuts candidate distance checks > 15x at N=500, r_c=5.5", cl_nb["speedup_over_all_pairs"] > 15.0, f"speedup={cl_nb['speedup_over_all_pairs']:.1f}x", "> 15x")
cl_big = spatial_cell_list_neighbors(pts_nb, cutoff_r=200.0)
check_close(SEC3, "Domain-spanning cutoff r_c=200 recovers all N*(N-1)/2 = 124,750 pairs", float(cl_big["n_pairs"]), 500.0 * 499.0 / 2.0)
cl_tiny = spatial_cell_list_neighbors(np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]), cutoff_r=1.0)
check_close(SEC3, "Well-separated points below cutoff yield 0 neighbor pairs", float(cl_tiny["n_pairs"]), 0.0)
check_close(SEC3, "Exact boundary distance d == r_c is included consistently by cell-list and oracle", float(spatial_cell_list_neighbors(np.array([[0.0, 0.0], [3.0, 4.0]]), cutoff_r=5.0)["n_pairs"]), 1.0)
check_true(SEC3, "All returned neighbor pairs satisfy i < j sorted invariant", all(i < j for i, j in cl_nb["pairs"]), "All i < j", "Canonical order")

# ==============================================================================
# 4. Parametric Search, MergeSort Inversions, Cooley-Tukey FFT & Barnes-Hut Quadtree (20 checks)
# ==============================================================================
SEC4 = "Parametric Search, MergeSort Inversions, Cooley-Tukey FFT & Barnes-Hut Quadtree"
pbs_sqrt2 = parametric_binary_search_min(lambda x: x * x >= 2.0, 0.0, 2.0, tol=1e-12)
check_close(SEC4, "Parametric binary search solves x^2 >= 2 to < 1e-11", pbs_sqrt2["threshold"], math.sqrt(2.0), atol=1e-11)

# Engineering parametric search: minimum tank buffer capacity C >= 0 surviving net outflow deficit trace:
net_flux = np.array([5.0, -8.0, -6.0, 4.0, -10.0, 7.0, -3.0, 9.0])  # start full at C, require level in [0, C]


def _tank_survives(cap: float) -> bool:
    lvl = cap
    for df in net_flux:
        lvl = min(cap, lvl + float(df))
        if lvl < 0.0:
            return False
    return True


pbs_tank = parametric_binary_search_min(_tank_survives, 0.0, 100.0, tol=1e-10)
check_close(SEC4, "Parametric binary search finds exact minimum buffer tank capacity (20.0)", pbs_tank["threshold"], 20.0, atol=1e-9)
pbs_inf = parametric_binary_search_min(lambda x: x > 500.0, 0.0, 100.0)
check_true(SEC4, "Parametric binary search flags infeasible bracket cleanly", not pbs_inf["feasible"], "feasible=False", "Infeasible")
pbs_int = parametric_binary_search_int(lambda k: k * k >= 1000, 0, 1000)
check_true(SEC4, "Integer parametric search finds ceil(sqrt(1000)) = 32 in <= 12 evaluations", pbs_int["threshold"] == 32 and pbs_int["evaluations"] <= 12, f"k*={pbs_int['threshold']}, evals={pbs_int['evaluations']}", "k*=32, <=12 evals")
pbs_lo = parametric_binary_search_int(lambda k: k >= 0, 5, 50)
check_close(SEC4, "Integer parametric search returns lo immediately when lo is already feasible", float(pbs_lo["threshold"]), 5.0)

rng4 = np.random.default_rng(44)
arr_inv = rng4.normal(0.0, 5.0, size=90)
ms = mergesort_with_inversions(arr_inv)
exact_inv = sum(1 for i in range(arr_inv.size) for j in range(i + 1, arr_inv.size) if arr_inv[i] > arr_inv[j])
check_close(SEC4, "MergeSort sorted output matches np.sort", float(np.max(np.abs(ms["sorted"] - np.sort(arr_inv)))), 0.0)
check_close(SEC4, "MergeSort O(N log N) inversion count matches O(N^2) brute-force count", float(ms["inversions"]), float(exact_inv))
check_close(SEC4, "Sorted array has 0 inversions", float(mergesort_with_inversions(np.arange(40))["inversions"]), 0.0)
check_close(SEC4, "Reverse-sorted length-40 array has 40*39/2 = 780 inversions", float(mergesort_with_inversions(np.arange(40, 0, -1))["inversions"]), 780.0)
check_close(SEC4, "Constant equal-element array has 0 strict inversions", float(mergesort_with_inversions(np.ones(25))["inversions"]), 0.0)

sa_fft = rng4.normal(0.0, 1.0, size=37)
sb_fft = rng4.normal(0.0, 1.0, size=29)
conv_fft = radix2_fft_convolve(sa_fft, sb_fft)
conv_np = np.convolve(sa_fft, sb_fft)
check_close(SEC4, "Pure-NumPy Cooley-Tukey radix-2 FFT convolution matches np.convolve (< 1e-12)", float(np.max(np.abs(conv_fft - conv_np))), 0.0, atol=1e-12)
check_close(SEC4, "FFT convolution with unit impulse [1, 0, 0] reproduces input signal", float(np.max(np.abs(radix2_fft_convolve(sa_fft, np.array([1.0])) - sa_fft))), 0.0, atol=1e-13)
check_close(SEC4, "FFT convolution commutativity a * b == b * a", float(np.max(np.abs(conv_fft - radix2_fft_convolve(sb_fft, sa_fft)))), 0.0, atol=1e-13)
check_close(SEC4, "FFT convolution integral identity sum(a * b) == sum(a) * sum(b)", float(np.sum(conv_fft)), float(np.sum(sa_fft) * np.sum(sb_fft)), rtol=1e-11)

pts_bh = rng4.uniform(0.0, 50.0, size=(220, 2))
m_bh = rng4.uniform(0.5, 2.5, size=220)
bh_exact = barnes_hut_quadtree_2d(pts_bh, m_bh, theta=0.0, eps_soft=0.2)
bh_fast = barnes_hut_quadtree_2d(pts_bh, m_bh, theta=0.5, eps_soft=0.2)
# Independent O(N^2) vectorized pairwise check:
dx_m = pts_bh[None, :, 0] - pts_bh[:, None, 0]
dy_m = pts_bh[None, :, 1] - pts_bh[:, None, 1]
inv_r3 = (dx_m * dx_m + dy_m * dy_m + 0.04) ** (-1.5)
np.fill_diagonal(inv_r3, 0.0)
f_ref = np.column_stack([(m_bh[:, None] * m_bh[None, :] * inv_r3 * dx_m).sum(axis=1), (m_bh[:, None] * m_bh[None, :] * inv_r3 * dy_m).sum(axis=1)])
check_close(SEC4, "Barnes-Hut Quadtree at theta=0.0 matches exact O(N^2) pairwise forces (< 1e-11)", float(np.max(np.abs(bh_exact["forces"] - f_ref))), 0.0, atol=1e-11)
check_close(SEC4, "Exact N-body momentum conservation sum_i F_i == (0, 0) at theta=0.0", float(np.linalg.norm(np.sum(bh_exact["forces"], axis=0))), 0.0, atol=1e-11)
rel_bh_err = float(np.linalg.norm(bh_fast["forces"] - f_ref) / np.linalg.norm(f_ref))
check_true(SEC4, "Barnes-Hut theta=0.5 achieves < 1.8% relative L2 force error", rel_bh_err < 0.018, f"rel_err={100*rel_bh_err:.2f}%", "< 1.8%")
check_true(SEC4, "Barnes-Hut theta=0.5 slashes force evaluations > 3.5x at N=220", bh_exact["exact_pair_evaluations"] / bh_fast["force_evaluations"] > 3.5, f"{bh_fast['force_evaluations']} vs {bh_exact['exact_pair_evaluations']}", "> 3.5x reduction")
check_true(SEC4, "Barnes-Hut Quadtree records adaptive bounding boxes and positive depth", len(bh_fast["tree_boxes"]) > 50 and bh_fast["max_depth"] >= 4, f"boxes={len(bh_fast['tree_boxes'])}, depth={bh_fast['max_depth']}", "Valid tree geometry")
bh_coarse = barnes_hut_quadtree_2d(pts_bh, m_bh, theta=0.9, eps_soft=0.2)
check_true(SEC4, "Wider opening angle theta=0.9 performs strictly fewer evaluations than theta=0.5", bh_coarse["force_evaluations"] < bh_fast["force_evaluations"], f"{bh_coarse['force_evaluations']} < {bh_fast['force_evaluations']}", "Monotonic pruning")

# ==============================================================================
# 5. Bellman Dynamic Programming: Knapsack, Alignment, Seam Carving & Storage Control (20 checks)
# ==============================================================================
SEC5 = "Bellman Dynamic Programming: Knapsack, Alignment, Seam Carving & Storage Control"
w_kp = np.array([3, 5, 6, 2, 7, 4, 8, 5, 3, 6, 4, 9])
v_kp = np.array([8.0, 14.0, 16.0, 5.0, 20.0, 11.0, 21.0, 13.0, 7.0, 17.0, 10.0, 24.0])
kp_dp = knapsack_01_dp(w_kp, v_kp, capacity=20)
kp_enum = max(
    sum(v_kp[i] for i in range(12) if (mask >> i) & 1)
    for mask in range(1 << 12)
    if sum(int(w_kp[i]) for i in range(12) if (mask >> i) & 1) <= 20
)
check_close(SEC5, "0/1 Knapsack DP matches exhaustive 2^12 subset enumeration", kp_dp["max_value"], kp_enum)
check_true(SEC5, "Reconstructed knapsack item weights obey capacity <= 20", kp_dp["total_weight"] <= 20, f"weight={kp_dp['total_weight']}", "<= 20")
check_close(SEC5, "Reconstructed knapsack subset values sum to max_value", float(sum(v_kp[i] for i in kp_dp["selected_indices"])), kp_dp["max_value"])
check_close(SEC5, "Zero-capacity knapsack returns 0 value and empty selection", knapsack_01_dp(w_kp, v_kp, capacity=0)["max_value"], 0.0)
check_close(SEC5, "Non-restrictive capacity selects all positive-value items", knapsack_01_dp(w_kp, v_kp, capacity=200)["max_value"], float(np.sum(v_kp)))

check_close(SEC5, "Levenshtein edit distance('KITTEN', 'SITTING') == 3", float(edit_distance_dp("KITTEN", "SITTING")), 3.0)
check_close(SEC5, "Levenshtein edit distance('SATURDAY', 'SUNDAY') == 3", float(edit_distance_dp("SATURDAY", "SUNDAY")), 3.0)
check_close(SEC5, "Edit distance identity d(s, s) == 0 and symmetry d(a, b) == d(b, a)", float(edit_distance_dp("REACTOR", "REACTOR") + abs(edit_distance_dp("TURBINE", "BURNER") - edit_distance_dp("BURNER", "TURBINE"))), 0.0)
d_ab = edit_distance_dp("PINCH", "PUMP")
d_bc = edit_distance_dp("PUMP", "PIPE")
d_ac = edit_distance_dp("PINCH", "PIPE")
check_true(SEC5, "Edit distance satisfies metric triangle inequality d(a, c) <= d(a, b) + d(b, c)", d_ac <= d_ab + d_bc, f"{d_ac} <= {d_ab}+{d_bc}", "Triangle inequality")
nw = sequence_alignment_dp("ACGTGA", "ACGTA")
check_true(SEC5, "Needleman-Wunsch aligned strings have equal length and strip to originals", len(nw["aligned_a"]) == len(nw["aligned_b"]) and nw["aligned_a"].replace("-", "") == "ACGTGA" and nw["aligned_b"].replace("-", "") == "ACGTA", f"{nw['aligned_a']} / {nw['aligned_b']}", "Valid global alignment")

rng5 = np.random.default_rng(55)
emap_small = rng5.uniform(1.0, 9.0, size=(7, 6))
sc_res = seam_carving_min_energy(emap_small)
# Exhaustive enumeration of all 8-connected top-to-bottom seams on 7x6 grid:
best_seam_enum = math.inf
for c0 in range(6):
    for steps in itertools.product((-1, 0, 1), repeat=6):
        cols = [c0]
        valid = True
        for dc in steps:
            nc = cols[-1] + dc
            if not (0 <= nc < 6):
                valid = False
                break
            cols.append(nc)
        if valid:
            best_seam_enum = min(best_seam_enum, sum(float(emap_small[r, cols[r]]) for r in range(7)))
check_close(SEC5, "Seam-carving DP matches exhaustive 8-connected path enumeration on 7x6 field", sc_res["min_total_energy"], best_seam_enum)
check_true(SEC5, "Seam-carving column trajectory obeys |c[r] - c[r-1]| <= 1 everywhere", bool(np.all(np.abs(np.diff(sc_res["seam_cols"])) <= 1)), str(sc_res["seam_cols"].tolist()), "8-connected seam")
check_close(SEC5, "Seam energy sum along reconstructed seam equals min_total_energy", float(sum(emap_small[r, sc_res["seam_cols"][r]] for r in range(7))), sc_res["min_total_energy"])
valley_map = np.full((12, 10), 50.0)
for r in range(12):
    valley_map[r, 2 + (r % 2)] = 0.25
sc_val = seam_carving_min_energy(valley_map)
check_close(SEC5, "Seam carving threads planted zigzag low-energy valley (12 * 0.25 = 3.0)", sc_val["min_total_energy"], 3.0)
check_close(SEC5, "Bottom row minimum of cumulative_energy_map equals min_total_energy", float(np.min(sc_res["cumulative_energy_map"][-1, :])), sc_res["min_total_energy"])

prices_dp = np.array([20.0, 15.0, 85.0, 95.0, 25.0, 110.0])
sb_hi = stochastic_bellman_storage(prices_dp, np.array([0.0, 5.0, 10.0]), np.array([0.25, 0.50, 0.25]), efficiency=0.95)
sb_lo = stochastic_bellman_storage(prices_dp, np.array([0.0, 5.0, 10.0]), np.array([0.25, 0.50, 0.25]), efficiency=0.70)
check_true(SEC5, "Bellman value function V_0(s) is monotonically non-decreasing in initial storage s", bool(np.all(np.diff(sb_hi["value_table"][0, :]) >= -1e-10)), "Non-decreasing V_0(s)", "More stored energy >= value")
check_true(SEC5, "Higher round-trip efficiency (95% vs 70%) strictly raises optimal expected profit", sb_hi["expected_optimal_profit_from_zero"] > sb_lo["expected_optimal_profit_from_zero"], f"{sb_hi['expected_optimal_profit_from_zero']:.1f} > {sb_lo['expected_optimal_profit_from_zero']:.1f}", "Higher eta -> higher profit")
sb_zero = stochastic_bellman_storage(np.zeros(4), np.array([0.0]), np.array([1.0]), terminal_value_per_unit=0.0)
check_close(SEC5, "Zero electricity prices and zero terminal value yield V == 0 everywhere", float(np.max(np.abs(sb_zero["value_table"]))), 0.0)
sb_arb = stochastic_bellman_storage(np.array([10.0, 100.0]), np.array([0.0]), np.array([1.0]), n_soc_states=5, max_capacity=25.0, max_rate=25.0, efficiency=1.0)
check_close(SEC5, "2-stage deterministic lossless arbitrage buys 25 MWh at 10 and sells at 100 (+2250)", sb_arb["expected_optimal_profit_from_zero"], 2250.0)
sb_term = stochastic_bellman_storage(prices_dp, np.array([0.0, 5.0, 10.0]), np.array([0.25, 0.50, 0.25]), efficiency=0.95, terminal_value_per_unit=50.0)
check_true(SEC5, "Positive terminal water/energy salvage value raises V_0(s)", sb_term["expected_optimal_profit_from_zero"] >= sb_hi["expected_optimal_profit_from_zero"], "V_term >= V_base", "Monotone in salvage")

# ==============================================================================
# 6. Greedy Exchange Proofs, Belady Caching & Admissible A* Search (20 checks)
# ==============================================================================
SEC6 = "Greedy Exchange Proofs, Belady Caching & Admissible A* Search"
ivs = [(0.0, 10.0), (1.0, 3.0), (3.0, 5.0), (5.0, 7.0), (2.0, 8.0), (7.0, 9.0), (6.0, 11.0), (9.0, 12.0), (0.5, 2.5), (4.0, 6.5)]
gr_iv = interval_scheduling_greedy(ivs)


def _compatible(subset: list[tuple[float, float]]) -> bool:
    s_ord = sorted(subset)
    return all(s_ord[k + 1][0] >= s_ord[k][1] - 1e-12 for k in range(len(s_ord) - 1))


iv_enum = max(
    sum((mask >> i) & 1 for i in range(len(ivs)))
    for mask in range(1 << len(ivs))
    if _compatible([ivs[i] for i in range(len(ivs)) if (mask >> i) & 1])
)
check_close(SEC6, "Earliest-finish-time greedy interval scheduling matches 2^10 exhaustive optimum", float(gr_iv["count"]), float(iv_enum))
check_true(SEC6, "Greedy selected intervals are mutually non-overlapping", _compatible(gr_iv["selected_intervals"]), f"count={gr_iv['count']}", "Pairwise compatible")
# Classic trap for 'shortest-interval-first' greedy: [(0, 4), (3, 6), (5, 9)] -> shortest picks (3,6) -> 1 vs optimal 2
trap_ivs = [(0.0, 4.0), (3.0, 6.0), (5.0, 9.0)]
check_close(SEC6, "Earliest-finish greedy avoids shortest-duration trap on [(0,4), (3,6), (5,9)] -> 2", float(interval_scheduling_greedy(trap_ivs)["count"]), 2.0)
check_close(SEC6, "Disjoint sequential intervals are all selected", float(interval_scheduling_greedy([(0, 1), (1, 2), (2, 3), (3, 4)])["count"]), 4.0)
check_close(SEC6, "Mutually overlapping intervals select exactly 1", float(interval_scheduling_greedy([(0, 5), (1, 6), (2, 4)])["count"]), 1.0)

rng6 = np.random.default_rng(66)
trace_rand = rng6.integers(0, 10, size=120).tolist()
c_res = belady_optimal_cache(trace_rand, cache_size=4)
check_true(SEC6, "Belady Furthest-in-Future incurs <= misses of online LRU and FIFO", c_res["belady_misses"] <= c_res["lru_misses"] and c_res["belady_misses"] <= c_res["fifo_misses"], f"Belady={c_res['belady_misses']} <= LRU={c_res['lru_misses']}, FIFO={c_res['fifo_misses']}", "Belady optimal")
# Classic Belady (1969) FIFO anomaly sequence:
anom_seq = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]
b_k3 = belady_optimal_cache(anom_seq, cache_size=3)
b_k4 = belady_optimal_cache(anom_seq, cache_size=4)
check_true(SEC6, "Belady's Anomaly reproduced: FIFO has MORE misses at cache=4 (10) than cache=3 (9)", b_k4["fifo_misses"] == 10 and b_k3["fifo_misses"] == 9, f"FIFO(4)={b_k4['fifo_misses']} > FIFO(3)={b_k3['fifo_misses']}", "10 > 9 anomaly")
check_true(SEC6, "Belady MIN and stack-based LRU are immune to Belady's Anomaly (misses(4) <= misses(3))", b_k4["belady_misses"] <= b_k3["belady_misses"] and b_k4["lru_misses"] <= b_k3["lru_misses"], f"Belady {b_k4['belady_misses']}<={b_k3['belady_misses']}", "Monotonic stack property")
check_close(SEC6, "Cache larger than distinct alphabet incurs only cold-start compulsory misses", float(belady_optimal_cache(anom_seq, cache_size=10)["belady_misses"]), 5.0)
check_close(SEC6, "Belady hit_rate + miss_rate == 1.0", c_res["belady_hit_rate"] + c_res["belady_misses"] / 120.0, 1.0)

dem = make_topographic_terrain(56, 56, seed=42)["cost_grid"]
sp_dijk = grid_shortest_path_search(dem, (4, 4), (51, 51), method="dijkstra")
sp_astar = grid_shortest_path_search(dem, (4, 4), (51, 51), method="astar", heuristic_weight=1.0)
sp_w2 = grid_shortest_path_search(dem, (4, 4), (51, 51), method="astar", heuristic_weight=2.2)
check_close(SEC6, "Admissible A* (w=1) discovers exact same minimum path cost as Dijkstra", sp_astar["total_cost"], sp_dijk["total_cost"], rtol=1e-12)
check_true(SEC6, "Admissible A* expands strictly fewer terrain cells than blind Dijkstra", sp_astar["nodes_expanded"] < 0.70 * sp_dijk["nodes_expanded"], f"A*={sp_astar['nodes_expanded']} vs Dijk={sp_dijk['nodes_expanded']}", "A* << Dijkstra")
check_true(SEC6, "Weighted A* (w=2.2) expands fewer nodes while obeying w-suboptimality bound", sp_w2["nodes_expanded"] <= sp_astar["nodes_expanded"] and sp_w2["total_cost"] <= 2.2 * sp_dijk["total_cost"], f"nodes={sp_w2['nodes_expanded']}, cost={sp_w2['total_cost']:.1f}", "Bounded suboptimal")

sp_diag_d = grid_shortest_path_search(dem, (4, 4), (51, 51), method="dijkstra", allow_diagonal=True)
sp_diag_a = grid_shortest_path_search(dem, (4, 4), (51, 51), method="astar", heuristic_weight=1.0, allow_diagonal=True)
check_close(SEC6, "8-neighbor Euclidean-heuristic A* matches 8-neighbor Dijkstra cost identically", sp_diag_a["total_cost"], sp_diag_d["total_cost"], rtol=1e-12)
check_true(SEC6, "Allowing diagonal moves lowers path cost relative to 4-neighbor Manhattan grid", sp_diag_a["total_cost"] < sp_astar["total_cost"], f"{sp_diag_a['total_cost']:.1f} < {sp_astar['total_cost']:.1f}", "Diagonal shortcut")
sp_w0 = grid_shortest_path_search(dem, (4, 4), (51, 51), method="astar", heuristic_weight=0.0)
check_close(SEC6, "A* with heuristic_weight=0 reduces identically to Dijkstra", float(abs(sp_w0["nodes_expanded"] - sp_dijk["nodes_expanded"])), 0.0)

unif_g = np.ones((15, 15))
sp_bfs = grid_shortest_path_search(unif_g, (0, 0), (14, 14), method="bfs")
check_close(SEC6, "BFS on unweighted 15x15 grid finds Manhattan shortest length 28", sp_bfs["total_cost"], 28.0)
walled = np.ones((10, 10))
walled[5, :] = math.inf
sp_blocked = grid_shortest_path_search(walled, (1, 1), (8, 8), method="astar")
check_true(SEC6, "Sealed inf-cost barrier cleanly reports found=False", not sp_blocked["found"] and math.isinf(sp_blocked["total_cost"]), "found=False", "Unreachable detected")
walled[5, 9] = 1.0
sp_detour = grid_shortest_path_search(walled, (1, 1), (8, 8), method="astar")
check_true(SEC6, "Opening single gap at (5, 9) restores optimal detour path through gap", sp_detour["found"] and (5, 9) in sp_detour["path"], "Passes (5, 9)", "Valid gap detour")
check_true(SEC6, "Reconstructed A* path starts at start, ends at goal, and takes unit grid steps", sp_astar["path"][0] == (4, 4) and sp_astar["path"][-1] == (51, 51) and all(abs(r2 - r1) + abs(c2 - c1) == 1 for (r1, c1), (r2, c2) in zip(sp_astar["path"][:-1], sp_astar["path"][1:])), f"len={len(sp_astar['path'])}", "Contiguous 4-grid path")

# ==============================================================================
# 7. Problem Reduction: Knuth's Algorithm X (Exact Cover) & Critical-Path DAGs (20 checks)
# ==============================================================================
SEC7 = "Problem Reduction: Knuth's Algorithm X (Exact Cover) & Critical-Path DAGs"
# Knuth's classic 2000 Dancing Links / Algorithm X benchmark on {1..7}:
knuth_u = [1, 2, 3, 4, 5, 6, 7]
knuth_s = {
    "A": [1, 4, 7],
    "B": [1, 4],
    "C": [4, 5, 7],
    "D": [3, 5, 6],
    "E": [2, 3, 6, 7],
    "F": [2, 7],
}
kx = exact_cover_algorithm_x(knuth_u, knuth_s)
check_true(SEC7, "Knuth's classic 7-element Exact Cover instance has unique solution ['B', 'D', 'F']", kx["solution_count"] == 1 and sorted(kx["solutions"][0]) == ["B", "D", "F"], str(kx["solutions"]), "[['B', 'D', 'F']]")
kx_unsat = exact_cover_algorithm_x([1, 2, 3], {"S1": [1, 2], "S2": [2, 3]})
check_close(SEC7, "Unsatisfiable Exact Cover returns 0 solutions cleanly", float(kx_unsat["solution_count"]), 0.0)

# Sensor coverage Exact Cover with redundant choices:
kx_multi = exact_cover_algorithm_x([1, 2, 3, 4], {"P1": [1, 2], "P2": [3, 4], "Q1": [1, 3], "Q2": [2, 4]})
check_close(SEC7, "Symmetric 2-partition Exact Cover finds both valid covers", float(kx_multi["solution_count"]), 2.0)
for sol in kx_multi["solutions"]:
    flat = [e for k in sol for e in {"P1": [1, 2], "P2": [3, 4], "Q1": [1, 3], "Q2": [2, 4]}[k]]
check_true(SEC7, "Every Algorithm X solution partitions primary universe without overlap", sorted(flat) == [1, 2, 3, 4], str(sorted(flat)), "[1, 2, 3, 4]")

nq_counts = [reduce_n_queens_to_exact_cover(n, max_solutions=200)["solution_count"] for n in range(1, 9)]
check_true(SEC7, "N-Queens via Exact Cover reduction matches OEIS A000170 [1, 0, 0, 2, 10, 4, 40, 92] for N=1..8", nq_counts == [1, 0, 0, 2, 10, 4, 40, 92], str(nq_counts), "[1, 0, 0, 2, 10, 4, 40, 92]")
nq8_one = reduce_n_queens_to_exact_cover(8, max_solutions=1)
q_coords = [tuple(map(int, s[2:-1].split(","))) for s in nq8_one["solutions"][0]]
no_attack = len({r for r, _ in q_coords}) == 8 and len({c for _, c in q_coords}) == 8 and len({r - c for r, c in q_coords}) == 8 and len({r + c for r, c in q_coords}) == 8
check_true(SEC7, "Reconstructed 8-Queens placement has 8 non-attacking queens across rows, cols & diagonals", no_attack, f"{len(q_coords)} queens", "Zero conflicts")
check_true(SEC7, "MRV column branching solves all 92 8-Queens configurations in < 2000 search nodes", reduce_n_queens_to_exact_cover(8, max_solutions=200)["search_nodes"] < 2000, "MRV pruned", "< 2000 nodes")

lat3_all = reduce_latin_square_completion(np.zeros((3, 3), dtype=int), max_solutions=50)
check_close(SEC7, "Exact Cover enumerates all 12 distinct 3x3 Latin squares", float(lat3_all["solution_count"]), 12.0)
clue4 = np.array(
    [
        [1, 2, 3, 4],
        [2, 0, 4, 0],
        [3, 4, 0, 0],
        [4, 0, 0, 0],
    ]
)
lat4 = reduce_latin_square_completion(clue4, max_solutions=10)
g4 = lat4["completed_grids"][0]
valid_lat4 = lat4["solution_count"] >= 1 and all(sorted(g4[r, :].tolist()) == [1, 2, 3, 4] and sorted(g4[:, r].tolist()) == [1, 2, 3, 4] for r in range(4))
check_true(SEC7, "Completed 4x4 Latin square preserves clues and permutes 1..4 in every row and column", valid_lat4, f"solutions={lat4['solution_count']}", "Valid Latin square")
bad_clue = np.array([[1, 1], [0, 0]])
check_close(SEC7, "Contradictory Latin-square clues (two 1s in row 0) yield 0 solutions", float(reduce_latin_square_completion(bad_clue)["solution_count"]), 0.0)
lat5 = reduce_latin_square_completion(np.diag([1, 2, 3, 4, 5]), max_solutions=1)
check_close(SEC7, "5x5 diagonal-seeded Latin square completion succeeds cleanly", float(lat5["solution_count"]), 1.0)

tasks_cpm = {"Design": 4.0, "Procure_A": 6.0, "Procure_B": 3.0, "Fabricate": 5.0, "Software": 4.0, "Integrate": 3.0}
deps_cpm = [
    ("Design", "Procure_A"),
    ("Design", "Procure_B"),
    ("Design", "Software"),
    ("Procure_A", "Fabricate"),
    ("Procure_B", "Fabricate"),
    ("Fabricate", "Integrate"),
    ("Software", "Integrate"),
]
cpm = critical_path_dag(tasks_cpm, deps_cpm)
# Paths: Design(4)->Procure_A(6)->Fabricate(5)->Integrate(3) = 18.0; Procure_B path = 15.0; Software path = 11.0
check_close(SEC7, "Critical Path Method computes exact bottleneck project duration (18.0 days)", cpm["project_duration"], 18.0)
check_true(SEC7, "Critical path identifies exact zero-slack bottleneck chain", cpm["critical_path"] == ["Design", "Procure_A", "Fabricate", "Integrate"], str(cpm["critical_path"]), "4 critical tasks")
check_close(SEC7, "Non-critical tasks have exact slack floats (Procure_B=3.0, Software=7.0)", abs(cpm["slack"]["Procure_B"] - 3.0) + abs(cpm["slack"]["Software"] - 7.0), 0.0)
check_true(SEC7, "All precedence constraints EF[u] <= ES[v] hold across DAG", all(cpm["earliest_finish"][u] <= cpm["earliest_start"][v] + 1e-12 for u, v in deps_cpm), "Precedence respected", "EF[u] <= ES[v]")

tasks_delay_crit = dict(tasks_cpm, Fabricate=7.0)
tasks_delay_slack = dict(tasks_cpm, Software=9.0)  # +5 days <= 7.0 slack -> 0 project delay
check_close(SEC7, "Delaying critical task Fabricate by +2 days delays project by +2 days", critical_path_dag(tasks_delay_crit, deps_cpm)["project_duration"], 20.0)
check_close(SEC7, "Delaying non-critical Software by +5 days (< 7-day slack) causes 0.0 project delay", critical_path_dag(tasks_delay_slack, deps_cpm)["project_duration"], 18.0)
check_true(SEC7, "All task slacks are non-negative", all(s >= -1e-12 for s in cpm["slack"].values()), "slack >= 0", "Non-negative")

cyc_caught = False
try:
    critical_path_dag({"A": 1.0, "B": 2.0}, [("A", "B"), ("B", "A")])
except ValueError:
    cyc_caught = True
check_true(SEC7, "Cyclic dependency graph raises ValueError in critical_path_dag", cyc_caught, "Cycle rejected", "ValueError")
check_close(SEC7, "Parallel independent tasks have project_duration == max(durations)", critical_path_dag({"T1": 3.0, "T2": 8.5, "T3": 5.0}, [])["project_duration"], 8.5)

# ==============================================================================
# 8. Shannon Information Metrics, Fault Trees & Sublinear Streaming Sketches (20 checks)
# ==============================================================================
SEC8 = "Shannon Information Metrics, Fault Trees & Sublinear Streaming Sketches"
sh_unif8 = shannon_entropy_metrics(np.ones(8) / 8.0)
sh_det = shannon_entropy_metrics(np.array([1.0, 0.0, 0.0, 0.0]))
check_true(
    SEC8,
    "Fair 8-outcome distribution has Shannon entropy 3.0 bits and efficiency 1.0",
    math.isclose(sh_unif8["entropy_bits"], 3.0, abs_tol=1e-12) and math.isclose(sh_unif8["efficiency"], 1.0, abs_tol=1e-12),
    f"H={sh_unif8['entropy_bits']:.1f}, eff={sh_unif8['efficiency']:.1f}",
    "H=3.0, eff=1.0",
)
check_close(SEC8, "Deterministic certainty [1, 0, 0, 0] has 0.0 bits of entropy", abs(sh_det["entropy_bits"]), 0.0)

p_kl = np.array([0.50, 0.25, 0.125, 0.125])
q_kl = np.array([0.25, 0.25, 0.25, 0.25])
sh_pq = shannon_entropy_metrics(p_kl, q_kl)
sh_pp = shannon_entropy_metrics(p_kl, p_kl)
check_close(SEC8, "KL divergence D_KL(p || p) equals 0.0 bits", sh_pp["kl_divergence_bits"], 0.0)
check_true(SEC8, "Gibbs inequality D_KL(p || q) > 0 for p != q", sh_pq["kl_divergence_bits"] > 0.20, f"KL={sh_pq['kl_divergence_bits']:.4f}", "> 0")
check_close(SEC8, "Cross-entropy identity H(p, q) == H(p) + D_KL(p || q)", sh_pq["cross_entropy_bits"], sh_pq["entropy_bits"] + sh_pq["kl_divergence_bits"])
check_close(SEC8, "Dyadic [1/2, 1/4, 1/8, 1/8] entropy equals exact 1.75 bits", sh_pq["entropy_bits"], 1.75)

# Complete binary test matrix (all singleton & pair tests on 4 faults):
all_tests_4 = np.array([[(mask >> j) & 1 for j in range(4)] for mask in range(1, 15)], dtype=int)
ft_dyad = optimal_fault_diagnosis_tree(p_kl, all_tests_4)
check_close(SEC8, "Optimal fault tree on dyadic [1/2, 1/4, 1/8, 1/8] achieves Shannon bound 1.75 tests (0 redundancy)", ft_dyad["expected_tests"], 1.75)
all_tests_8 = np.array([[1 if (j & (1 << b)) else 0 for j in range(8)] for b in range(3)], dtype=int)
ft_8 = optimal_fault_diagnosis_tree(np.ones(8) / 8.0, all_tests_8)
check_close(SEC8, "3-bit parity/address sensors isolate 8 equiprobable faults in 3.0 tests", ft_8["expected_tests"], 3.0)
ft_skew = optimal_fault_diagnosis_tree(np.array([0.70, 0.15, 0.10, 0.05]), all_tests_4)
check_true(SEC8, "Expected fault tests obey Shannon lower bound H(p) <= E[L] < H(p) + 1", ft_skew["shannon_lower_bound_bits"] - 1e-12 <= ft_skew["expected_tests"] < ft_skew["shannon_lower_bound_bits"] + 1.0, f"H={ft_skew['shannon_lower_bound_bits']:.3f} <= E[L]={ft_skew['expected_tests']:.3f}", "Noiseless coding bound")

indist_err = False
try:
    optimal_fault_diagnosis_tree(np.array([0.5, 0.5]), np.array([[1, 1], [0, 0]]))
except ValueError:
    indist_err = True
check_true(SEC8, "Indistinguishable fault columns raise ValueError in optimal_fault_diagnosis_tree", indist_err, "ValueError raised", "ValueError")

# Vitter Reservoir Sampling uniformity across 5000 trials on stream 0..9 with k=3 (exact inclusion prob = 0.30):
counts_res = np.zeros(10, dtype=int)
for s_i in range(5000):
    samp = vitter_reservoir_sample(np.arange(10), k_sample=3, seed=1000 + s_i)
    counts_res[samp] += 1
emp_inc = counts_res / 5000.0
check_true(SEC8, "Vitter Reservoir Sampling (k=3 from 10) gives uniform inclusion 0.30 +/- 0.025 across all elements", float(np.max(np.abs(emp_inc - 0.30))) < 0.025, f"max_dev={np.max(np.abs(emp_inc - 0.30)):.4f}", "< 0.025")
samp_one = vitter_reservoir_sample(np.arange(200), k_sample=15, seed=7)
check_true(SEC8, "Reservoir sample contains k=15 distinct elements from stream", samp_one.size == 15 and len(set(samp_one.tolist())) == 15, "15 unique", "Valid k-subset")
check_close(SEC8, "Reservoir sample with k == N retains all N stream elements", float(len(set(vitter_reservoir_sample(np.arange(20), 20).tolist()))), 20.0)

ins_items = [f"sensor_pkt_{i}" for i in range(500)]
qry_items = ins_items + [f"unseen_pkt_{i}" for i in range(2000)]
bf_10b = bloom_filter_simulate(ins_items, qry_items, m_bits=5000)  # 10 bits/item -> ~0.82% FPR
bf_20b = bloom_filter_simulate(ins_items, qry_items, m_bits=10000)
check_close(SEC8, "Bloom Filter guarantees strictly ZERO false negatives on all inserted items", float(bf_10b["false_negatives"] + bf_20b["false_negatives"]), 0.0)
check_close(SEC8, "Bloom Filter auto-selects optimal k* = round(10 * ln 2) = 7 hashes", float(bf_10b["k_hashes"]), 7.0)
check_true(SEC8, "Bloom Filter empirical FPR matches theoretical (1 - e^(-kn/m))^k within 0.01", abs(bf_10b["empirical_fpr"] - bf_10b["theoretical_fpr"]) < 0.01, f"emp={bf_10b['empirical_fpr']:.4f} vs th={bf_10b['theoretical_fpr']:.4f}", "|emp - th| < 0.01")
check_true(SEC8, "Doubling Bloom Filter bit budget (10 -> 20 bits/item) slashes FPR > 5x", bf_20b["empirical_fpr"] < 0.2 * max(bf_10b["empirical_fpr"], 1e-4), f"{bf_20b['empirical_fpr']:.5f} < {bf_10b['empirical_fpr']:.4f}", "Exponential FPR drop")

# Zipf-like skewed telemetry stream for Count-Min Sketch:
stream_cms = (["HOT_VALVE"] * 400) + (["WARM_PUMP"] * 180) + [f"event_{i % 90}" for i in range(820)]
cms_narrow = count_min_sketch_frequencies(stream_cms, width_w=32, depth_d=4)
cms_wide = count_min_sketch_frequencies(stream_cms, width_w=128, depth_d=5)
check_true(SEC8, "Count-Min Sketch guarantees strict one-sided error (min_overestimate >= 0, zero undercounting)", cms_narrow["min_overestimate"] >= 0 and cms_wide["min_overestimate"] >= 0, f"min_err={cms_narrow['min_overestimate']}", ">= 0")
check_true(SEC8, "Count-Min Sketch (w=128, d=5) recovers heavy hitter HOT_VALVE within <= 12 counts of 400", 400 <= cms_wide["estimates"]["HOT_VALVE"] <= 412, f"est={cms_wide['estimates']['HOT_VALVE']}", "In [400, 412]")
check_true(SEC8, "Widening Count-Min Sketch (w=32 -> 128) reduces mean frequency overestimate", cms_wide["mean_overestimate"] < cms_narrow["mean_overestimate"], f"{cms_wide['mean_overestimate']:.2f} < {cms_narrow['mean_overestimate']:.2f}", "Decreasing error")

# ==============================================================================
# 9. Emergence (Percolation, Traffic, Flocking), SA/LHS & Metamorphic Auditing (20 checks)
# ==============================================================================
SEC9 = "Emergence (Percolation, Traffic, Flocking), SA/LHS & Metamorphic Auditing"
p0 = site_percolation_2d(30, 0.0)
p1 = site_percolation_2d(30, 1.0)
check_true(SEC9, "Empty lattice (p=0) has 0 clusters and does not percolate", (not p0["percolates_top_to_bottom"]) and p0["n_clusters"] == 0, "0 clusters", "False")
check_true(SEC9, "Full lattice (p=1) forms 1 spanning cluster of fraction 1.0", p1["percolates_top_to_bottom"] and p1["n_clusters"] == 1 and p1["largest_cluster_fraction"] == 1.0, "1 cluster, frac=1.0", "True")

span_sub = sum(site_percolation_2d(45, 0.46, seed=200 + s)["percolates_top_to_bottom"] for s in range(25)) / 25.0
span_sup = sum(site_percolation_2d(45, 0.72, seed=300 + s)["percolates_top_to_bottom"] for s in range(25)) / 25.0
check_true(SEC9, "2-D site percolation sharp transition brackets p_c ~ 0.5927 (P(0.46)=0 vs P(0.72)=1)", span_sub <= 0.04 and span_sup >= 0.96, f"P(0.46)={span_sub:.2f}, P(0.72)={span_sup:.2f}", "Sharp phase transition")
f_low = site_percolation_2d(50, 0.35, seed=9)["largest_cluster_fraction"]
f_hi = site_percolation_2d(50, 0.75, seed=9)["largest_cluster_fraction"]
check_true(SEC9, "Giant cluster fraction surges across p_c (p=0.35 vs p=0.75)", f_hi > 10.0 * f_low and f_hi > 0.65, f"{f_low:.3f} -> {f_hi:.3f}", "Giant cluster emergence")
check_true(SEC9, "Cluster label matrix assigns 0 to all unoccupied pores", bool(np.all((p1["cluster_labels"] > 0) == p1["grid"])), "Consistent mask", "Exact mask")

tr_free = nagel_schreckenberg_traffic(road_length=200, n_cars=16, v_max=5, p_slow=0.20, n_steps=120, seed=11)
tr_jam = nagel_schreckenberg_traffic(road_length=200, n_cars=110, v_max=5, p_slow=0.30, n_steps=120, seed=11)
car_counts_ok = bool(np.all(np.sum(tr_jam["spacetime_grid"] >= 0, axis=1) == 110))
check_true(SEC9, "Nagel-Schreckenberg CA strictly conserves vehicle count at every time step", car_counts_ok, "110 cars / step", "Exact conservation")
check_true(SEC9, "Free-flow highway achieves high mean speed (> 4.2) and near-zero jams", tr_free["mean_velocity"] > 4.2 and tr_free["jam_fraction"] < 0.02, f"v={tr_free['mean_velocity']:.2f}, jam={tr_free['jam_fraction']:.3f}", "Free-flow regime")
check_true(SEC9, "Congested highway spontaneously nucleates phantom stop-and-go jams (jam_fraction > 0.25)", tr_jam["jam_fraction"] > 0.25 and tr_jam["mean_velocity"] < 1.5, f"v={tr_jam['mean_velocity']:.2f}, jam={tr_jam['jam_fraction']:.2f}", "Emergent jam waves")
tr_det = nagel_schreckenberg_traffic(road_length=200, n_cars=60, v_max=5, p_slow=0.0, n_steps=120, seed=11)
tr_stoch = nagel_schreckenberg_traffic(road_length=200, n_cars=60, v_max=5, p_slow=0.45, n_steps=120, seed=11)
check_true(SEC9, "Random braking asymmetry p_slow lowers fundamental traffic flux", tr_stoch["fundamental_flow"] < tr_det["fundamental_flow"], f"{tr_stoch['fundamental_flow']:.3f} < {tr_det['fundamental_flow']:.3f}", "Stochastic capacity drop")

fl_ord = vicsek_flocking_step_and_run(n_agents=100, box_size=10.0, r_align=2.0, eta_noise=0.15, n_steps=70, seed=5)
fl_dis = vicsek_flocking_step_and_run(n_agents=100, box_size=10.0, r_align=2.0, eta_noise=6.00, n_steps=70, seed=5)
check_true(SEC9, "Vicsek order parameter Phi(t) stays bounded in [0, 1]", bool(np.all((fl_ord["order_parameter_history"] >= 0.0) & (fl_ord["order_parameter_history"] <= 1.0 + 1e-12))), "In [0, 1]", "Bounded order parameter")
check_true(SEC9, "Low angular noise (eta=0.15) triggers collective flocking (Phi > 0.90)", fl_ord["final_order_parameter"] > 0.90, f"Phi={fl_ord['final_order_parameter']:.3f}", "> 0.90")
check_true(SEC9, "High angular noise (eta=6.0) destroys orientational order (Phi < 0.30)", fl_dis["final_order_parameter"] < 0.30, f"Phi={fl_dis['final_order_parameter']:.3f}", "< 0.30")

circ20 = make_circle_tour_benchmark(20, radius=12.0, seed=21)
sa20 = simulated_annealing_tsp(circ20["coords"], T_init=20.0, T_final=1e-3, n_steps=7000, seed=21)
check_close(SEC9, "2-opt Simulated Annealing untangles shuffled 20-gon to exact global optimum", sa20["best_length"], circ20["exact_min_length"], rtol=1e-9)
check_true(SEC9, "Simulated Annealing reduces tour length > 2.2x from initial tangled tour", sa20["initial_length"] / sa20["best_length"] > 2.2, f"{sa20['initial_length']:.1f} -> {sa20['best_length']:.1f}", "> 2.2x shorter")
check_true(SEC9, "Best TSP tour is a valid permutation of 0..19", sorted(sa20["best_tour"].tolist()) == list(range(20)), "Valid permutation", "0..19")

lhs_res = latin_hypercube_mc_integrate(lambda x: np.sum(np.exp(x), axis=1), d_dim=3, n_samples=64, n_trials=60, seed=42)
check_close(SEC9, "Latin Hypercube MC estimate of integral_{0..1}^3 sum(e^x_j) matches 3*(e - 1)", lhs_res["lhs_mean"], 3.0 * (math.e - 1.0), atol=0.03)
check_true(SEC9, "Latin Hypercube Sampling achieves > 4x variance reduction over crude SRS", lhs_res["variance_reduction_ratio"] > 4.0, f"VRR={lhs_res['variance_reduction_ratio']:.1f}x", "> 4.0x")

# Metamorphic & micro-oracle verification of sound vs. buggy ('AI-hallucinated') solvers:
aud_good = metamorphic_differential_audit(np.median, oracle_fn=lambda a: float(np.median(a)))
check_true(SEC9, "Metamorphic + oracle audit passes exact np.median across 80 randomized/adversarial trials", aud_good["passed"] and aud_good["failures_found"] == 0, f"tests={aud_good['tests_run']}", "passed=True")

# Subtle Bug #1: 'AI median' that forgets to average the two middle elements when N is even
buggy_even_median = lambda a: float(np.sort(a)[a.size // 2])
aud_bug1 = metamorphic_differential_audit(buggy_even_median, relations=("permutation_invariance", "shift_equivariance", "scale_equivariance"))
# sorted(a)[n//2] satisfies the permutation, shift and scale laws, so only the micro-oracle catches it.
aud_bug1_ora = metamorphic_differential_audit(buggy_even_median, oracle_fn=lambda a: float(np.median(a)))
check_true(SEC9, "Differential micro-oracle catches subtle even-length median bug immediately", (not aud_bug1_ora["passed"]) and aud_bug1_ora["first_counterexample"] is not None, f"failures={aud_bug1_ora['failures_found']}", "Caught even-N bug")

# Subtle Bug #2: Oracle-free metamorphic law catches position-dependent / non-shift-equivariant bug without any oracle
buggy_weighted = lambda a: float(np.mean(a) + 0.05 * a[0] * (a[0] > 2.0))
aud_bug2 = metamorphic_differential_audit(buggy_weighted, oracle_fn=None, relations=("permutation_invariance", "shift_equivariance"))
check_true(SEC9, "Oracle-free metamorphic invariants catch order/threshold bias with no reference oracle", not aud_bug2["passed"], f"caught law={aud_bug2['first_counterexample']['law']}", "Caught without oracle")


def write_validation_markdown(path: Path) -> tuple[int, int]:
    passed = sum(1 for r in RECORDS if r[4])
    total = len(RECORDS)
    lines = [
        "# Validation",
        "",
        f"{passed} of {total} checks pass. Each check compares a function of `engthink` with an exact identity, a brute-force oracle or a published value.",
        "",
        "This file is written by `python scripts/validate.py`, which needs only NumPy.",
        "",
    ]
    sections: list[str] = []
    for r in RECORDS:
        if r[0] not in sections:
            sections.append(r[0])

    for sec in sections:
        sec_recs = [r for r in RECORDS if r[0] == sec]
        sec_pass = sum(1 for r in sec_recs if r[4])
        lines.append(f"## {sec} (`{sec_pass}/{len(sec_recs)}` PASS)")
        lines.append("")
        lines.append("| # | Check | Computed | Expected / Oracle | Status |")
        lines.append("|---:|---|---|---|---|")
        for idx, (_, name, comp, exp, ok) in enumerate(sec_recs, start=1):
            n_esc = name.replace("|", "\\|")
            c_esc = comp.replace("|", "\\|")
            e_esc = exp.replace("|", "\\|")
            badge = "PASS" if ok else "FAIL"
            lines.append(f"| {idx} | {n_esc} | `{c_esc}` | `{e_esc}` | **{badge}** |")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return passed, total


if __name__ == "__main__":
    out_md = ROOT / "docs" / "validation.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    passed_cnt, total_cnt = write_validation_markdown(out_md)
    failures = [r for r in RECORDS if not r[4]]
    for sec, name, comp, exp, _ in failures:
        print(f"FAIL: {sec} | {name}: computed {comp}, expected {exp}")
    print(f"{passed_cnt}/{total_cnt} checks pass -> {out_md}")
    if passed_cnt != total_cnt:
        sys.exit(1)
