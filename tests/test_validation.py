"""Unit tests of the nine modules of engthink and the 180 checks of scripts/validate.py."""

from __future__ import annotations

import math
import runpy
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engthink
from engthink import (
    constants_benchmarks,
    divide_spatial,
    dynamic_optimality,
    emergence_verification,
    greedy_heuristic_search,
    information_streams,
    invariants_complexity,
    reductions_constraints,
    representation_scaling,
)


class EngthinkValidationTest(unittest.TestCase):
    def test_00_ieee754_kahan_welford_and_logsumexp(self) -> None:
        self.assertEqual(engthink.__version__, "1.0.0")
        info = representation_scaling.ieee754_float64_inspect(1.0)
        self.assertEqual(info["ulp"], 2.0**-52)
        ks = representation_scaling.kahan_babuska_sum(np.array([1.0e16, 1.0, 1.0, 1.0, -1.0e16]))
        self.assertAlmostEqual(ks["neumaier_sum"], 3.0, places=12)
        wf = representation_scaling.welford_streaming_stats(1.0e9 + np.array([4.0, 7.0, 13.0, 16.0]))
        self.assertAlmostEqual(wf["variance_pop"], 22.5, places=7)

    def test_01_buckingham_pi_and_taylor_trinity(self) -> None:
        tr = constants_benchmarks.CANONICAL_DIM_MATRICES["taylor_blast_wave"]
        bp = representation_scaling.buckingham_pi_nullspace(tr["matrix"], tr["variables"])
        self.assertEqual(bp["pi_exponents"].tolist(), [[5, -2, -1, 1]])
        self.assertEqual(len(constants_benchmarks.MENTAL_MOVES_DB), 24)

    def test_02_loop_invariants_dutch_national_flag(self) -> None:
        arr = np.array([9.0, 1.0, 4.0, 2.0, 8.0, 5.0, 0.0, 7.0])
        res = representation_scaling.dutch_national_flag_partition(arr, 3.0, 6.0)
        lo, hi = res["boundaries"]
        self.assertTrue(np.all(res["partitioned"][:lo] < 3.0))
        self.assertTrue(np.all(res["partitioned"][hi:] > 6.0))

    def test_03_complexity_prefix_deque_and_cell_list(self) -> None:
        ns = np.array([100.0, 200.0, 400.0, 800.0])
        fit = invariants_complexity.fit_empirical_complexity(ns, ns**2)
        self.assertEqual(fit["complexity_class"], "O(N^2)")
        pts = constants_benchmarks.make_sensor_station_coords(60, seed=3)
        cl = invariants_complexity.spatial_cell_list_neighbors(pts, 12.0)
        bf = invariants_complexity.brute_force_neighbors(pts, 12.0)
        self.assertEqual(cl["pairs"], bf)

    def test_04_parametric_search_and_mergesort_inversions(self) -> None:
        pbs = divide_spatial.parametric_binary_search_min(lambda x: x * x >= 9.0, 0.0, 5.0, tol=1e-11)
        self.assertAlmostEqual(pbs["threshold"], 3.0, places=9)
        ms = divide_spatial.mergesort_with_inversions(np.array([4.0, 3.0, 2.0, 1.0]))
        self.assertEqual(ms["inversions"], 6)

    def test_05_barnes_hut_quadtree_and_radix2_fft(self) -> None:
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([2.0, -1.0, 0.5])
        np.testing.assert_allclose(divide_spatial.radix2_fft_convolve(a, b), np.convolve(a, b), atol=1e-12)
        pts = constants_benchmarks.make_sensor_station_coords(40, seed=9)
        bh0 = divide_spatial.barnes_hut_quadtree_2d(pts, np.ones(40), theta=0.0)
        self.assertAlmostEqual(float(np.linalg.norm(np.sum(bh0["forces"], axis=0))), 0.0, places=10)

    def test_06_knapsack_alignment_and_seam_carving(self) -> None:
        self.assertEqual(dynamic_optimality.edit_distance_dp("ALGORITHM", "ALTRUISTIC"), 6)
        kp = dynamic_optimality.knapsack_01_dp(np.array([2, 3, 4, 5]), np.array([3.0, 4.0, 5.0, 8.0]), capacity=7)
        self.assertAlmostEqual(kp["max_value"], 11.0, places=10)

    def test_07_stochastic_bellman_storage_control(self) -> None:
        sb = dynamic_optimality.stochastic_bellman_storage(
            np.array([15.0, 90.0, 20.0, 100.0]),
            np.array([0.0, 4.0]),
            np.array([0.5, 0.5]),
        )
        self.assertGreater(sb["expected_optimal_profit_from_zero"], 1000.0)

    def test_08_greedy_intervals_and_belady_cache(self) -> None:
        anom = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]
        c3 = greedy_heuristic_search.belady_optimal_cache(anom, 3)
        c4 = greedy_heuristic_search.belady_optimal_cache(anom, 4)
        self.assertGreater(c4["fifo_misses"], c3["fifo_misses"])
        self.assertLessEqual(c4["belady_misses"], c4["lru_misses"])

    def test_09_dijkstra_and_admissible_astar_terrain(self) -> None:
        grid = constants_benchmarks.make_topographic_terrain(32, 32, seed=5)["cost_grid"]
        dijk = greedy_heuristic_search.grid_shortest_path_search(grid, (2, 2), (29, 29), method="dijkstra")
        astar = greedy_heuristic_search.grid_shortest_path_search(grid, (2, 2), (29, 29), method="astar")
        self.assertAlmostEqual(dijk["total_cost"], astar["total_cost"], places=10)
        self.assertLess(astar["nodes_expanded"], dijk["nodes_expanded"])

    def test_10_algorithm_x_nqueens_and_latin_squares(self) -> None:
        nq6 = reductions_constraints.reduce_n_queens_to_exact_cover(6)
        self.assertEqual(nq6["solution_count"], 4)
        lat = reductions_constraints.reduce_latin_square_completion(np.zeros((3, 3), dtype=int), max_solutions=20)
        self.assertEqual(lat["solution_count"], 12)

    def test_11_critical_path_method_dag(self) -> None:
        cpm = reductions_constraints.critical_path_dag(
            {"A": 3.0, "B": 5.0, "C": 2.0, "D": 4.0},
            [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")],
        )
        self.assertAlmostEqual(cpm["project_duration"], 12.0, places=12)
        self.assertEqual(cpm["critical_path"], ["A", "B", "D"])

    def test_12_shannon_entropy_and_fault_diagnosis_tree(self) -> None:
        sh = information_streams.shannon_entropy_metrics(np.array([0.5, 0.25, 0.125, 0.125]))
        self.assertAlmostEqual(sh["entropy_bits"], 1.75, places=12)
        tmat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 1, 0, 0]], dtype=int)
        ft = information_streams.optimal_fault_diagnosis_tree(np.array([0.5, 0.25, 0.125, 0.125]), tmat)
        self.assertAlmostEqual(ft["expected_tests"], 1.75, places=12)

    def test_13_reservoir_bloom_and_count_min_sketches(self) -> None:
        items = [f"k_{i}" for i in range(200)]
        bf = information_streams.bloom_filter_simulate(items, items + ["other_1", "other_2"], m_bits=2400)
        self.assertEqual(bf["false_negatives"], 0)
        cms = information_streams.count_min_sketch_frequencies(["A"] * 50 + ["B"] * 10 + ["C"], width_w=32, depth_d=4)
        self.assertGreaterEqual(cms["min_overestimate"], 0)

    def test_14_percolation_phase_transition(self) -> None:
        self.assertFalse(emergence_verification.site_percolation_2d(20, 0.10, seed=1)["percolates_top_to_bottom"])
        self.assertTrue(emergence_verification.site_percolation_2d(20, 0.85, seed=1)["percolates_top_to_bottom"])

    def test_15_traffic_shockwaves_and_vicsek_flocking(self) -> None:
        tr = emergence_verification.nagel_schreckenberg_traffic(road_length=100, n_cars=35, n_steps=40)
        self.assertTrue(np.all(np.sum(tr["spacetime_grid"] >= 0, axis=1) == 35))
        fl = emergence_verification.vicsek_flocking_step_and_run(n_agents=60, eta_noise=0.1, n_steps=50)
        self.assertGreater(fl["final_order_parameter"], 0.80)

    def test_16_simulated_annealing_lhs_and_metamorphic_audit(self) -> None:
        circ = constants_benchmarks.make_circle_tour_benchmark(14, radius=8.0, seed=4)
        sa = emergence_verification.simulated_annealing_tsp(circ["coords"], n_steps=4500, seed=4)
        self.assertAlmostEqual(sa["best_length"], circ["exact_min_length"], places=6)
        lhs = emergence_verification.latin_hypercube_mc_integrate(lambda x: np.sum(x, axis=1), 2, 32, n_trials=30)
        self.assertGreater(lhs["variance_reduction_ratio"], 2.0)
        aud = emergence_verification.metamorphic_differential_audit(np.mean)
        self.assertTrue(aud["passed"])

    def test_17_all_180_validation_checks_and_notebooks(self) -> None:
        ns = runpy.run_path(str(ROOT / "scripts" / "validate.py"))
        records = ns["RECORDS"]
        self.assertEqual(len(records), 180)
        self.assertTrue(all(r[4] for r in records))
        nb_files = sorted((ROOT / "notebooks").glob("part*/*.ipynb"))
        sol_files = sorted((ROOT / "solutions").glob("part*/*.ipynb"))
        if nb_files or sol_files:
            self.assertEqual(len(nb_files), 18)
            self.assertEqual(len(sol_files), 18)
        self.assertTrue(math.isfinite(float(records[0][4])))

    def test_18_edge_case_guards(self) -> None:
        # 1. BFS diagonal total_cost must include sqrt(2) step length and match Dijkstra on flat grid:
        g_flat = np.ones((4, 4), dtype=float)
        bfs_d = greedy_heuristic_search.grid_shortest_path_search(g_flat, (0, 0), (3, 3), method="bfs", allow_diagonal=True)
        dijk_d = greedy_heuristic_search.grid_shortest_path_search(g_flat, (0, 0), (3, 3), method="dijkstra", allow_diagonal=True)
        self.assertAlmostEqual(bfs_d["total_cost"], 3.0 * math.sqrt(2.0), places=12)
        self.assertAlmostEqual(bfs_d["total_cost"], dijk_d["total_cost"], places=12)

        # 2. Barnes-Hut quadtree must preserve mass and Newton's 3rd law even for coincident particles:
        pts_coinc = np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 0.0]])
        bh_coinc = divide_spatial.barnes_hut_quadtree_2d(pts_coinc, np.array([1.0, 1.0, 1.0]), theta=0.0, eps_soft=0.1)
        self.assertLess(bh_coinc["forces"][2, 0], -0.07)
        np.testing.assert_allclose(np.sum(bh_coinc["forces"], axis=0), [0.0, 0.0], atol=1e-14)

        # 3. fit_empirical_complexity rejects duplicate or non-increasing sizes:
        with self.assertRaises(ValueError):
            invariants_complexity.fit_empirical_complexity(np.array([10.0, 10.0, 20.0]), np.array([1.0, 2.0, 4.0]))

        # 4. simulated_annealing_tsp always captures all 6 snapshots even on small N=4:
        circ4 = constants_benchmarks.make_circle_tour_benchmark(4, radius=5.0, seed=1)
        for sd in range(10):
            sa = emergence_verification.simulated_annealing_tsp(circ4["coords"], n_steps=30, seed=sd)
            self.assertEqual(len(sa["snapshots"]), 6)


if __name__ == "__main__":
    unittest.main()


def test_plotting_palette_is_applied():
    import matplotlib as mpl
    from matplotlib.colors import to_hex

    from engthink.plotting import PALETTE, use_style

    use_style()
    cycle = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
    assert cycle[:3] == [PALETTE["blue"], PALETTE["red"], PALETTE["green"]]
    assert to_hex("r").lower() == PALETTE["red"].lower() and to_hex("b").lower() == PALETTE["blue"].lower()
