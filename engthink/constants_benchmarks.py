"""Canonical scientific, historical, and algorithmic benchmark datasets for engthink."""

from __future__ import annotations

import math

import numpy as np

# G. I. Taylor (1950), Proc. R. Soc. Lond. A 201, 175-186, Table 1:
# Radius-time data of the Trinity explosion of 16 July 1945, measured from J. E. Mack's film.
TAYLOR_TRINITY_1945 = {
    "time_s": np.array(
        [
            0.00010, 0.00024, 0.00038, 0.00052, 0.00066,
            0.00080, 0.00094, 0.00108, 0.00122, 0.00136,
            0.00150, 0.00165, 0.00179, 0.00193, 0.00326,
            0.00353, 0.00380, 0.00407, 0.00434, 0.00461,
            0.01500, 0.02500, 0.03400, 0.05300, 0.06200,
        ],
        dtype=float,
    ),
    "radius_m": np.array(
        [
            11.1, 19.9, 25.4, 28.8, 31.9,
            34.2, 36.3, 38.9, 41.0, 42.8,
            44.4, 46.0, 46.9, 48.7, 59.0,
            61.1, 62.9, 64.3, 65.6, 67.3,
            106.5, 130.0, 145.0, 175.0, 185.0,
        ],
        dtype=float,
    ),
    "rho_air_kg_m3": 1.25,
    "S_gamma_1p4": 1.033,  # Taylor self-similar constant R / (E*t^2/rho0)^(1/5) for gamma = 1.4
    "joules_per_kiloton_tnt": 4.184e12,
}

# Canonical physical dimension matrices D (rows = base dimensions, columns = physical variables):
CANONICAL_DIM_MATRICES = {
    "taylor_blast_wave": {
        "base_dims": ["M", "L", "T"],
        "variables": ["R", "t", "E", "rho0"],
        "matrix": np.array(
            [
                [0, 0, 1, 1],    # M
                [1, 0, 2, -3],   # L
                [0, 1, -2, 0],   # T
            ],
            dtype=int,
        ),
    },
    "pipe_pressure_drop": {
        "base_dims": ["M", "L", "T"],
        "variables": ["dP_per_L", "rho", "U", "D", "mu", "eps_rough"],
        "matrix": np.array(
            [
                [1, 1, 0, 0, 1, 0],     # M
                [-2, -3, 1, 1, -1, 1],  # L
                [-2, 0, -1, 0, -1, 0],  # T
            ],
            dtype=int,
        ),
    },
    "convective_heat_transfer": {
        "base_dims": ["M", "L", "T", "Theta"],
        "variables": ["h", "D", "k", "rho", "U", "mu", "cp"],
        "matrix": np.array(
            [
                [1, 0, 1, 1, 0, 1, 0],       # M
                [0, 1, 1, -3, 1, -1, 2],     # L
                [-3, 0, -3, 0, -1, -1, -2],  # T
                [-1, 0, -1, 0, 0, 0, -1],    # Theta
            ],
            dtype=int,
        ),
    },
    "capillary_droplet_oscillation": {
        "base_dims": ["M", "L", "T"],
        "variables": ["omega", "R", "rho", "sigma", "mu"],
        "matrix": np.array(
            [
                [0, 0, 1, 1, 1],    # M
                [0, 1, -3, 0, -1],  # L
                [-1, 0, 0, -2, -1], # T
            ],
            dtype=int,
        ),
    },
}


def _mm(mid: int, part: str, name: str, lec: str, fn: str, inv: str) -> dict:
    return {"id": mid, "part": part, "name": name, "lecture": lec, "module_fn": fn, "invariant": inv}


# The 24 Mental Moves of Computational Thinking (queryable catalog matching docs/playbook.md):
MENTAL_MOVES_DB = [
    _mm(1, "I", "Inspect the Bit Budget", "00",
        "representation_scaling.ieee754_float64_inspect", "x = (-1)^s (1 + m/2^52) 2^e; spacing = ulp(x)"),
    _mm(2, "I", "Compensate Lost Low-Order Bits", "00",
        "representation_scaling.kahan_babuska_sum", "s_k + c_k tracks exact running sum to O(eps)"),
    _mm(3, "I", "Shift Before You Exponentiate", "00",
        "representation_scaling.stable_logsumexp", "log sum exp(z) = m + log sum exp(z - m)"),
    _mm(4, "I", "Maintain Centered Running Moments", "00",
        "representation_scaling.welford_streaming_stats", "M2_k = M2_{k-1} + (x_k - mu_{k-1})(x_k - mu_k) >= 0"),
    _mm(5, "I", "Nondimensionalize Before You Sweep", "01",
        "representation_scaling.buckingham_pi_nullspace", "D @ pi = 0 collapses n vars onto n - rank(D) groups"),
    _mm(6, "I", "Write the Loop Invariant Before the Loop", "02",
        "representation_scaling.dutch_national_flag_partition", "arr[:lo] < p1 <= arr[lo:mid] <= p2 < arr[hi:]"),
    _mm(7, "II", "Measure Doubling Ratios Before Micro-Tuning", "03",
        "invariants_complexity.fit_empirical_complexity", "log2(T(2N)/T(N)) -> asymptotic exponent p"),
    _mm(8, "II", "Precompute Prefix Integrals for O(1) Queries", "03",
        "invariants_complexity.prefix_sum_2d_integral", "S = P[r1,c1] - P[r0,c1] - P[r1,c0] + P[r0,c0]"),
    _mm(9, "II", "Prune Dominated Candidates in a Monotonic Queue", "03",
        "invariants_complexity.sliding_window_max_monotonic_deque", "Each item pushed/popped <= 1 time -> <= 2N ops"),
    _mm(10, "II", "Bucket Space into Cutoff Cells", "03",
        "invariants_complexity.spatial_cell_list_neighbors", "Neighbors within r_c lie strictly in 3x3 cells"),
    _mm(11, "II", "Binary-Search the Answer on Monotone Feasibility", "04",
        "divide_spatial.parametric_binary_search_min", "feasible(lo) == False and feasible(hi) == True"),
    _mm(12, "II", "Piggyback Global Counts onto Divide-and-Conquer", "04",
        "divide_spatial.mergesort_with_inversions", "Cross-inversions counted in O(1) per right-half merge"),
    _mm(13, "II", "Lump Distant Clusters via Multipole Trees", "05",
        "divide_spatial.barnes_hut_quadtree_2d", "Open cell iff size / d >= theta; theta=0 is exact"),
    _mm(14, "II", "Diagonalize Convolution in Frequency Space", "05",
        "divide_spatial.radix2_fft_convolve", "F(a * b) = F(a) . F(b) in O(N log N)"),
    _mm(15, "III", "Tabulate Overlapping Subproblems Once", "06",
        "dynamic_optimality.seam_carving_min_energy", "Each state is solved once, in topological order of the DAG"),
    _mm(16, "III", "Induct Backward Under Future Uncertainty", "07",
        "dynamic_optimality.stochastic_bellman_storage", "V_t(s) = max_a {r(s,a) + E[V_{t+1}(s')]}"),
    _mm(17, "III", "Prove Greedy via an Exchange Argument (or Break It)", "08",
        "greedy_heuristic_search.belady_optimal_cache", "Evicting furthest-in-future never worsens misses"),
    _mm(18, "III", "Guide Search with an Admissible Lower Bound", "09",
        "greedy_heuristic_search.grid_shortest_path_search", "0 <= h(u) <= h*(u) guarantees optimal path"),
    _mm(19, "IV", "Compile New Constraints into Exact Cover", "10",
        "reductions_constraints.exact_cover_algorithm_x", "Branch on primary constraint with minimum options"),
    _mm(20, "IV", "Optimize Only Zero-Slack Critical Bottlenecks", "11",
        "reductions_constraints.critical_path_dag", "slack(u) = LS(u) - ES(u) == 0 defines critical path"),
    _mm(21, "IV", "Choose the Measurement That Maximizes Entropy Drop", "12",
        "information_streams.optimal_fault_diagnosis_tree", "Expected tests >= H(p) bits (Shannon bound)"),
    _mm(22, "IV", "Summarize Infinite Streams with One-Sided Sketches", "13",
        "information_streams.count_min_sketch_frequencies", "f_true <= f_hat <= f_true + eps * N in O(1) RAM"),
    _mm(23, "V", "Locate Critical Thresholds Before Micro-Detailing", "14",
        "emergence_verification.site_percolation_2d", "Connectivity jumps sharply across p_c ~ 0.5927"),
    _mm(24, "V", "Fuzz Fast or AI Code Against Metamorphic & Micro-Oracles", "16",
        "emergence_verification.metamorphic_differential_audit", "Equivariance + small-N oracle catches bugs"),
]


def make_topographic_terrain(nx: int = 64, ny: int = 64, seed: int = 42) -> dict:
    """Generate a smooth 2-D mountain/pass elevation field [m] and traversal cost grid for Dijkstra vs. A*."""
    if nx < 8 or ny < 8:
        raise ValueError("Require nx, ny >= 8.")
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    xx, yy = np.meshgrid(x, y, indexing="xy")

    # Multi-ridge mountain barrier with two saddle passes + gentle background roughness:
    pass_cut = 1.0 - 0.62 * np.exp(-((yy - 0.74) / 0.11) ** 2)
    ridge1 = 920.0 * np.exp(-(((xx - 0.48) + 0.22 * (yy - 0.5)) / 0.11) ** 2) * pass_cut
    ridge2 = 680.0 * np.exp(-(((xx - 0.72) ** 2 + (yy - 0.30) ** 2) / 0.032))
    basin = 240.0 * np.exp(-(((xx - 0.24) ** 2 + (yy - 0.68) ** 2) / 0.045))
    ripples = 35.0 * np.sin(4.0 * math.pi * xx + float(rng.uniform(0.0, 1.0))) * np.cos(3.0 * math.pi * yy)
    elev = 150.0 + ridge1 + ridge2 + basin + ripples

    # Strictly positive cell traversal cost >= 1.0 (base 1.0 + steep elevation penalty):
    cost_grid = 1.0 + 9.5 * ((elev - np.min(elev)) / (np.max(elev) - np.min(elev))) ** 2
    return {"x": x, "y": y, "elevation_m": elev, "cost_grid": cost_grid}


def make_sensor_station_coords(n_stations: int = 60, seed: int = 42) -> np.ndarray:
    """Generate deterministic 2-D field sensor coordinates in [4, 96]^2 [km]."""
    if n_stations < 4:
        raise ValueError("Require n_stations >= 4.")
    rng = np.random.default_rng(seed)
    clusters = np.array([[22.0, 26.0], [76.0, 24.0], [30.0, 76.0], [74.0, 74.0], [50.0, 50.0]])
    idx = rng.integers(0, len(clusters), size=n_stations)
    pts = clusters[idx] + rng.normal(0.0, 11.5, size=(n_stations, 2))
    return np.clip(pts, 4.0, 96.0)


def make_circle_tour_benchmark(n_nodes: int = 24, radius: float = 10.0, seed: int = 42) -> dict:
    """Create a shuffled regular n-gon TSP benchmark whose exact global shortest tour is 2*n*R*sin(pi/n)."""
    if n_nodes < 4 or radius <= 0.0:
        raise ValueError("Require n_nodes >= 4 and radius > 0.")
    angles = np.linspace(0.0, 2.0 * math.pi, n_nodes, endpoint=False)
    ordered = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_nodes)
    exact_perim = 2.0 * n_nodes * float(radius) * math.sin(math.pi / n_nodes)
    return {"coords": ordered[perm], "exact_min_length": exact_perim, "ordered_coords": ordered}
