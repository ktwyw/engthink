# The 24 Mental Moves

A *Mental Move* is a habit for turning a problem into a computation: a question to ask before
writing code, with a quantity that the code must keep invariant. The moves are catalogued in
`engthink.constants_benchmarks.MENTAL_MOVES_DB`, each with the lecture that introduces it and the
function of the package that carries it out.

![The 24 Mental Moves as tiles coloured by the part of the course](images/mental_moves.png)

## Which move to try

| Situation | Moves | Module |
|---|---|---|
| Small increments vanish next to a large value, or a computed variance is negative | 1–4 | `representation_scaling` |
| An experiment or a simulation has many dimensional parameters | 5 | `representation_scaling` |
| A loop with several pointers or a protocol with several states keeps failing at the boundaries | 6 | `representation_scaling` |
| A computation is too slow, and the reason is not yet known | 7–10 | `invariants_complexity` |
| A design value is hard to compute directly, but a given value is easy to test | 11 | `divide_spatial` |
| Long-range sums or convolutions cost $\mathcal{O}(N^2)$ | 12–14 | `divide_spatial` |
| A recursion solves the same subproblem many times, or future inputs are uncertain | 15–16 | `dynamic_optimality` |
| A greedy rule looks attractive, or a search explores far more than it needs | 17–18 | `greedy_heuristic_search` |
| A new combinatorial puzzle or a project schedule has to be solved | 19–20 | `reductions_constraints` |
| A fault must be found with few tests, or a stream must be summarized in fixed memory | 21–22 | `information_streams` |
| Local interactions may produce a sudden change of the whole system | 23 | `emergence_verification` |
| A fast heuristic or generated code passes a few hand-picked tests | 24 | `emergence_verification` |

## The moves

## Part I. Representation, precision and dimensional invariants

| Move | Lecture | Function | What to keep invariant |
|:-:|---|---|---|
| 1. Inspect the Bit Budget | [0](../notebooks/part1_representation/00_ieee754_floating_point_cancellation_compensated_invariants.ipynb) | `representation_scaling.ieee754_float64_inspect` | `x = (-1)^s (1 + m/2^52) 2^e; spacing = ulp(x)` |
| 2. Compensate Lost Low-Order Bits | [0](../notebooks/part1_representation/00_ieee754_floating_point_cancellation_compensated_invariants.ipynb) | `representation_scaling.kahan_babuska_sum` | `s_k + c_k tracks exact running sum to O(eps)` |
| 3. Shift Before You Exponentiate | [0](../notebooks/part1_representation/00_ieee754_floating_point_cancellation_compensated_invariants.ipynb) | `representation_scaling.stable_logsumexp` | `log sum exp(z) = m + log sum exp(z - m)` |
| 4. Maintain Centered Running Moments | [0](../notebooks/part1_representation/00_ieee754_floating_point_cancellation_compensated_invariants.ipynb) | `representation_scaling.welford_streaming_stats` | `M2_k = M2_{k-1} + (x_k - mu_{k-1})(x_k - mu_k) >= 0` |
| 5. Nondimensionalize Before You Sweep | [1](../notebooks/part1_representation/01_buckingham_pi_dimensional_reduction_taylor_trinity.ipynb) | `representation_scaling.buckingham_pi_nullspace` | `D @ pi = 0 collapses n vars onto n - rank(D) groups` |
| 6. Write the Loop Invariant Before the Loop | [2](../notebooks/part1_representation/02_state_machines_loop_invariants_conservation_contracts.ipynb) | `representation_scaling.dutch_national_flag_partition` | `arr[:lo] < p1 <= arr[lo:mid] <= p2 < arr[hi:]` |

## Part II. Scaling, divide and conquer, spatial and frequency hierarchies

| Move | Lecture | Function | What to keep invariant |
|:-:|---|---|---|
| 7. Measure Doubling Ratios Before Micro-Tuning | [3](../notebooks/part2_complexity_space/03_asymptotic_scaling_prefix_integrals_monotonic_deques_cell_lists.ipynb) | `invariants_complexity.fit_empirical_complexity` | `log2(T(2N)/T(N)) -> asymptotic exponent p` |
| 8. Precompute Prefix Integrals for O(1) Queries | [3](../notebooks/part2_complexity_space/03_asymptotic_scaling_prefix_integrals_monotonic_deques_cell_lists.ipynb) | `invariants_complexity.prefix_sum_2d_integral` | `S = P[r1,c1] - P[r0,c1] - P[r1,c0] + P[r0,c0]` |
| 9. Prune Dominated Candidates in a Monotonic Queue | [3](../notebooks/part2_complexity_space/03_asymptotic_scaling_prefix_integrals_monotonic_deques_cell_lists.ipynb) | `invariants_complexity.sliding_window_max_monotonic_deque` | `Each item pushed/popped <= 1 time -> <= 2N ops` |
| 10. Bucket Space into Cutoff Cells | [3](../notebooks/part2_complexity_space/03_asymptotic_scaling_prefix_integrals_monotonic_deques_cell_lists.ipynb) | `invariants_complexity.spatial_cell_list_neighbors` | `Neighbors within r_c lie strictly in 3x3 cells` |
| 11. Binary-Search the Answer on Monotone Feasibility | [4](../notebooks/part2_complexity_space/04_recursive_decomposition_parametric_search_mergesort_inversions.ipynb) | `divide_spatial.parametric_binary_search_min` | `feasible(lo) == False and feasible(hi) == True` |
| 12. Piggyback Global Counts onto Divide-and-Conquer | [4](../notebooks/part2_complexity_space/04_recursive_decomposition_parametric_search_mergesort_inversions.ipynb) | `divide_spatial.mergesort_with_inversions` | `Cross-inversions counted in O(1) per right-half merge` |
| 13. Lump Distant Clusters via Multipole Trees | [5](../notebooks/part2_complexity_space/05_spatial_frequency_hierarchies_barnes_hut_quadtrees_fft.ipynb) | `divide_spatial.barnes_hut_quadtree_2d` | `Open cell iff size / d >= theta; theta=0 is exact` |
| 14. Diagonalize Convolution in Frequency Space | [5](../notebooks/part2_complexity_space/05_spatial_frequency_hierarchies_barnes_hut_quadtrees_fft.ipynb) | `divide_spatial.radix2_fft_convolve` | `F(a * b) = F(a) . F(b) in O(N log N)` |

## Part III. Dynamic programming, greedy choices and informed search

| Move | Lecture | Function | What to keep invariant |
|:-:|---|---|---|
| 15. Tabulate Overlapping Subproblems Once | [6](../notebooks/part3_optimality_search/06_overlapping_subproblems_memoization_alignment_seam_carving.ipynb) | `dynamic_optimality.seam_carving_min_energy` | `Each state is solved once, in topological order of the DAG` |
| 16. Induct Backward Under Future Uncertainty | [7](../notebooks/part3_optimality_search/07_sequential_decisions_uncertainty_stochastic_bellman_storage.ipynb) | `dynamic_optimality.stochastic_bellman_storage` | `V_t(s) = max_a {r(s,a) + E[V_{t+1}(s')]}` |
| 17. Prove Greedy via an Exchange Argument (or Break It) | [8](../notebooks/part3_optimality_search/08_greedy_exchange_proofs_belady_optimal_caching_anomalies.ipynb) | `greedy_heuristic_search.belady_optimal_cache` | `Evicting furthest-in-future never worsens misses` |
| 18. Guide Search with an Admissible Lower Bound | [9](../notebooks/part3_optimality_search/09_informed_exploration_bfs_dijkstra_admissible_astar_terrain.ipynb) | `greedy_heuristic_search.grid_shortest_path_search` | `0 <= h(u) <= h*(u) guarantees optimal path` |

## Part IV. Problem reduction, information and data streams

| Move | Lecture | Function | What to keep invariant |
|:-:|---|---|---|
| 19. Compile New Constraints into Exact Cover | [10](../notebooks/part4_reduction_information/10_problem_reduction_knuth_algorithm_x_exact_cover_synthesis.ipynb) | `reductions_constraints.exact_cover_algorithm_x` | `Branch on primary constraint with minimum options` |
| 20. Optimize Only Zero-Slack Critical Bottlenecks | [11](../notebooks/part4_reduction_information/11_dependency_dags_critical_path_slack_network_bottlenecks.ipynb) | `reductions_constraints.critical_path_dag` | `slack(u) = LS(u) - ES(u) == 0 defines critical path` |
| 21. Choose the Measurement That Maximizes Entropy Drop | [12](../notebooks/part4_reduction_information/12_thinking_in_bits_shannon_entropy_kl_optimal_fault_diagnosis.ipynb) | `information_streams.optimal_fault_diagnosis_tree` | `Expected tests >= H(p) bits (Shannon bound)` |
| 22. Summarize Infinite Streams with One-Sided Sketches | [13](../notebooks/part4_reduction_information/13_sublinear_memory_streams_reservoir_bloom_count_min_sketches.ipynb) | `information_streams.count_min_sketch_frequencies` | `f_true <= f_hat <= f_true + eps * N in O(1) RAM` |

## Part V. Emergence, randomness and verification

| Move | Lecture | Function | What to keep invariant |
|:-:|---|---|---|
| 23. Locate Critical Thresholds Before Micro-Detailing | [14](../notebooks/part5_emergence_verification/14_critical_thresholds_phase_transitions_2d_percolation_clusters.ipynb) | `emergence_verification.site_percolation_2d` | `Connectivity jumps sharply across p_c ~ 0.5927` |
| 24. Fuzz Fast or AI Code Against Metamorphic & Micro-Oracles | [16](../notebooks/part5_emergence_verification/16_rugged_landscapes_simulated_annealing_lhs_metamorphic_oracles.ipynb) | `emergence_verification.metamorphic_differential_audit` | `Equivariance + small-N oracle catches bugs` |
