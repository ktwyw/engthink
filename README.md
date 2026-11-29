<div align="center">

# Computational thinking for engineers in Python

## Representation, scaling, dynamic programming, search, reduction, information and emergence, from scratch

**An open book of executed notebooks that teaches how to turn an engineering problem into a
computation that can be trusted: each method is written out in NumPy, applied to an engineering
example, and checked against an exact result or a brute-force oracle.**

[![tests](https://github.com/ktwyw/engthink/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engthink/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/engthink/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/engthink/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Notebooks](https://img.shields.io/badge/notebooks-36%20executed-brightgreen.svg)](#whats-inside)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)

<img src="docs/images/search_and_annealing.gif" width="820" alt="Left: cells expanded by Dijkstra and by A* on a synthetic terrain, with the shortest path at the end. Right: simulated annealing shortening a tour through 44 stations as the temperature falls">

<sub>Left: the cells expanded by Dijkstra (grey) and by A* (blue) after the same number of steps on the synthetic terrain of Lecture 9; both find the same shortest path, A* with fewer cells. Right: the best tour through 44 synthetic stations found so far by simulated annealing, as the temperature falls (Lecture 16). (<code>scripts/make_readme_animation.py</code>)</sub>

</div>

Much of the work of an engineer with a computer is deciding what to compute: how to represent a
number, which dimensionless groups to sweep, which invariant a loop must keep, whether a cost
grows as $N$ or $N^2$, whether a problem has overlapping subproblems, whether a greedy rule is
safe, which known problem a new one can be translated into, how much a measurement can tell, and
where a system changes its behaviour abruptly. This book collects 24 such habits, the
*Mental Moves*, and teaches each one by computing with it. The book has **18 lectures in five
parts**, each an executed notebook with **captioned figures and three exercises**, **worked
solutions** in [`solutions/`](solutions), a small tested Python package (**`engthink`**) whose core
needs NumPy alone, a [playbook](docs/playbook.md) of the 24 moves, and a list of
**[suggested references](docs/references.md)**.

> **Start in 60 seconds:** open [Lecture 0](notebooks/part1_representation/00_ieee754_floating_point_cancellation_compensated_invariants.ipynb) here on GitHub (the notebooks are stored with
> their outputs): a variance that comes out negative, and the one-line change that fixes it.

> **Status:** version 1.0.0. All 18 lectures are written, each with executed worked solutions.

## Why this book?

- **No black boxes.** Compensated summation, exact null spaces for the Buckingham Pi theorem,
  monotonic deques, cell lists, the radix-2 FFT, Barnes–Hut trees, dynamic programs, A*,
  Algorithm X, Bloom filters and count–min sketches, union-find, simulated annealing and a
  metamorphic test harness are each written out in a few dozen lines of NumPy in the `engthink`
  package, and each lecture repeats by hand the calculation of a function it uses.
- **Every method is checked.** Each result is compared with something independent: an exact
  identity, an exhaustive search for small sizes, a library function, or a published value such as
  the percolation threshold $p_c = 0.5927$.
- **Engineering examples.** A pressure sensor on a 1 GPa line, Taylor's estimate of the Trinity
  energy, an autoclave interlock, a microgrid battery, telemetry alignment, grid-scale storage,
  terrain routing for a rover, a plant turnaround, valve fault isolation, CAN-bus streams, battery
  electrodes and a relief mission after an earthquake.
- **Each lecture looks for a failure.** The second exercise of every lecture finds a way in which
  a method or a common shortcut goes wrong: a forward sweep that turns a 0/1 knapsack into an
  unbounded one, binary search on a property that is not monotone, an inadmissible heuristic, an
  in-place update of a cellular automaton, an angle averaged across the branch cut.
- **Honest about what the numbers are.** Data that stand for measurements are synthetic and
  labelled so, assumed parameters are labelled as assumed, and the scenario of the closing project
  is fictional.

## What the checks show

<p align="center">
<img src="docs/images/checks_15.png" width="620" alt="Steady-state flow of the deterministic traffic cellular automaton at 15 densities against the exact law min(4 rho, 1 - rho)">
</p>

Steady-state flow of the deterministic Nagel–Schreckenberg model, computed with
`engthink.emergence_verification.nagel_schreckenberg_traffic` at 15 densities, against the exact law
$J = \min(4\rho, 1 - \rho)$; the largest difference is $1.1\times10^{-16}$
([solutions to Lecture 15](solutions/part5_emergence_verification/15_solutions.ipynb)). The table collects checks of this kind from the lectures and
their solutions.

| Check | Computed | Reference | Agreement |
|---|---|---|---|
| Variance of four readings on a 1 GPa line (Lecture 0) | Welford: $3.0\,\mathrm{Pa^2}$; one-pass formula: $-128\,\mathrm{Pa^2}$ | $3.0\,\mathrm{Pa^2}$ by hand | Welford exact |
| Blast-wave exponent from the 25 Trinity frames (Lecture 1) | 0.406 | $2/5$ (Taylor 1950) | 1.5 % |
| Battery capacity by binary search on the answer (Lecture 4) | $228.23\,\mathrm{MWh}$ | feasibility test at $E_{\min}$ and $E_{\min} - 10^{-6}$ | passes and fails as required |
| Linear convolution with the radix-2 FFT (Lecture 5) | | `np.convolve` | $1.3\times10^{-15}$ |
| Two-row edit distance on 7 pairs (Lecture 6) | | full dynamic-programming table | identical |
| Two-stage storage problem, Bellman recursion (Lecture 7) | 1710.00 | exhaustive policy tree | identical |
| A* on the terrain, 532 cells expanded (Lecture 9) | 63.314476 | Dijkstra, 1704 cells | identical |
| Solutions of the $N$-queens problem for $N = 1$ to 8 by exact cover (Lecture 10) | 1, 0, 0, 2, 10, 4, 40, 92 | OEIS A000170 | identical |
| Maximum flow of a six-node network (Lecture 11) | 23.0 | minimum over all 16 cuts | identical |
| Expected tests of the information-gain fault tree (Lecture 12) | 3.035 | Shannon's bound $H(p) = 3.005$ | 0.030 above the bound |
| Inclusion probabilities of reservoir sampling, $N = 128$, $k = 11$ (Lecture 13) | | $k/N$ | $6.9\times10^{-17}$ |
| Flow of the deterministic traffic model at 15 densities (solutions to Lecture 15) | | $\min(4\rho, 1 - \rho)$ | $1.1\times10^{-16}$ |
| Simulated annealing on a regular 24-gon (Lecture 16) | 62.652572 | exact perimeter | $1.1\times10^{-16}$ relative |
| Annealed tour through 10 targets (Lecture 17) | 264.414042 km | Held–Karp optimum | identical |

The package is also compared with 180 exact identities, brute-force oracles and reference values in
[docs/validation.md](docs/validation.md), which `scripts/validate.py` generates and the tests repeat.
Differences at the level of rounding error ($10^{-13}$ and below) vary with the versions of Python
and NumPy; the stored outputs are from Python 3.13 and NumPy 2.5, and the tests and all notebooks were also
run with Python 3.10, NumPy 1.24 and Matplotlib 3.7.

## Gallery

One figure from each lecture.

| | |
|---|---|
| <img src="docs/images/gallery_00.png" width="400" alt="The one-pass variance loses all digits as the offset of the data grows; Welford's recurrence does not"><br>The one-pass variance loses all digits as the offset of the data grows; Welford's recurrence does not ([Lecture 0](notebooks/part1_representation/00_ieee754_floating_point_cancellation_compensated_invariants.ipynb)) | <img src="docs/images/gallery_01.png" width="400" alt="Taylor's blast-wave law $R \propto t^{2/5}$ on the Trinity data, and the energy from its plateau"><br>Taylor's blast-wave law $R \propto t^{2/5}$ on the Trinity data, and the energy from its plateau ([Lecture 1](notebooks/part1_representation/01_buckingham_pi_dimensional_reduction_taylor_trinity.ipynb)) |
| <img src="docs/images/gallery_02.png" width="400" alt="The Dutch national flag partition, step by step, and its output"><br>The Dutch national flag partition, step by step, and its output ([Lecture 2](notebooks/part1_representation/02_state_machines_loop_invariants_conservation_contracts.ipynb)) | <img src="docs/images/gallery_03.png" width="400" alt="Neighbour search with cell lists grows as $N$, against $N^2$ for all pairs"><br>Neighbour search with cell lists grows as $N$, against $N^2$ for all pairs ([Lecture 3](notebooks/part2_complexity_space/03_asymptotic_scaling_prefix_integrals_monotonic_deques_cell_lists.ipynb)) |
| <img src="docs/images/gallery_04.png" width="400" alt="A battery sized by binary search on the answer just touches its reserve (synthetic data)"><br>A battery sized by binary search on the answer just touches its reserve (synthetic data) ([Lecture 4](notebooks/part2_complexity_space/04_recursive_decomposition_parametric_search_mergesort_inversions.ipynb)) | <img src="docs/images/gallery_05.png" width="400" alt="A Barnes–Hut quadtree on clustered bodies, and its forces against the exact ones"><br>A Barnes–Hut quadtree on clustered bodies, and its forces against the exact ones ([Lecture 5](notebooks/part2_complexity_space/05_spatial_frequency_hierarchies_barnes_hut_quadtrees_fft.ipynb)) |
| <img src="docs/images/gallery_06.png" width="400" alt="The Needleman–Wunsch table and the optimal alignment of two packet headers"><br>The Needleman–Wunsch table and the optimal alignment of two packet headers ([Lecture 6](notebooks/part3_optimality_search/06_overlapping_subproblems_memoization_alignment_seam_carving.ipynb)) | <img src="docs/images/gallery_07.png" width="400" alt="Price profile and optimal storage policy from stochastic dynamic programming (synthetic prices)"><br>Price profile and optimal storage policy from stochastic dynamic programming (synthetic prices) ([Lecture 7](notebooks/part3_optimality_search/07_sequential_decisions_uncertainty_stochastic_bellman_storage.ipynb)) |
| <img src="docs/images/gallery_08.png" width="400" alt="Bélády's anomaly: FIFO has more misses with more memory, LRU does not"><br>Bélády's anomaly: FIFO has more misses with more memory, LRU does not ([Lecture 8](notebooks/part3_optimality_search/08_greedy_exchange_proofs_belady_optimal_caching_anomalies.ipynb)) | <img src="docs/images/gallery_09.png" width="400" alt="Breadth-first search crosses the ridge; Dijkstra finds the cheaper route"><br>Breadth-first search crosses the ridge; Dijkstra finds the cheaper route ([Lecture 9](notebooks/part3_optimality_search/09_informed_exploration_bfs_dijkstra_admissible_astar_terrain.ipynb)) |
| <img src="docs/images/gallery_10.png" width="400" alt="MRV branching reduces the search tree of Algorithm X by factors up to 2,666"><br>MRV branching reduces the search tree of Algorithm X by factors up to 2,666 ([Lecture 10](notebooks/part4_reduction_information/10_problem_reduction_knuth_algorithm_x_exact_cover_synthesis.ipynb)) | <img src="docs/images/gallery_11.png" width="400" alt="Braess's paradox: a zero-time link makes every trip slower"><br>Braess's paradox: a zero-time link makes every trip slower ([Lecture 11](notebooks/part4_reduction_information/11_dependency_dags_critical_path_slack_network_bottlenecks.ipynb)) |
| <img src="docs/images/gallery_12.png" width="400" alt="Fault isolation: expected tests of five strategies, and tree depth against $-\log_2 p$"><br>Fault isolation: expected tests of five strategies, and tree depth against $-\log_2 p$ ([Lecture 12](notebooks/part4_reduction_information/12_thinking_in_bits_shannon_entropy_kl_optimal_fault_diagnosis.ipynb)) | <img src="docs/images/gallery_13.png" width="400" alt="False-positive rate of a Bloom filter against the number of hash functions"><br>False-positive rate of a Bloom filter against the number of hash functions ([Lecture 13](notebooks/part4_reduction_information/13_sublinear_memory_streams_reservoir_bloom_count_min_sketches.ipynb)) |
| <img src="docs/images/gallery_14.png" width="400" alt="Percolation clusters below, near and above $p_c$, and the largest cluster across $p$"><br>Percolation clusters below, near and above $p_c$, and the largest cluster across $p$ ([Lecture 14](notebooks/part5_emergence_verification/14_critical_thresholds_phase_transitions_2d_percolation_clusters.ipynb)) | <img src="docs/images/gallery_15.png" width="400" alt="Space-time diagrams of the traffic model: free flow, and jams travelling backward"><br>Space-time diagrams of the traffic model: free flow, and jams travelling backward ([Lecture 15](notebooks/part5_emergence_verification/15_micro_rules_macro_emergence_phantom_traffic_vicsek_flocking.ipynb)) |
| <img src="docs/images/gallery_16.png" width="400" alt="Simulated annealing shortens a 50-station tour below the greedy tour"><br>Simulated annealing shortens a 50-station tour below the greedy tour ([Lecture 16](notebooks/part5_emergence_verification/16_rugged_landscapes_simulated_annealing_lhs_metamorphic_oracles.ipynb)) | <img src="docs/images/gallery_17.png" width="400" alt="The A* corridor across the terrain and the annealed relief tour"><br>The A* corridor across the terrain and the annealed relief tour ([Lecture 17](notebooks/part5_emergence_verification/17_capstone_autonomous_disaster_relief_percolation_astar_sa_audit.ipynb)) |

## Installation

```bash
git clone https://github.com/ktwyw/engthink.git
cd engthink
pip install -e ".[book]"
jupyter lab
```

The notebooks also run without installation: each one adds the repository root to the path if the
package is not installed, and installs it from GitHub when it is opened on Google Colab. The package
needs NumPy alone; Matplotlib is used for the figures.

## Quick start

```python
import numpy as np
from engthink import (constants_benchmarks, emergence_verification, greedy_heuristic_search,
                      reductions_constraints, representation_scaling)

# a sum that loses the 1, and the compensated sum that keeps it (Lecture 0)
s = representation_scaling.kahan_babuska_sum([1e16, 1.0, -1e16])
s["naive_sum"], s["neumaier_sum"]                                        # 0.0, 1.0

# the one-pass variance on a 1 GPa line, and Welford's (Lecture 0)
w = representation_scaling.welford_streaming_stats(np.array([1e9 + 8, 1e9 + 8, 1e9 + 8, 1e9 + 12]))
w["naive_formula_variance_pop"], w["variance_pop"]                       # -128.0, 3.0

# the dimensionless group of a strong explosion (Lecture 1)
blast = constants_benchmarks.CANONICAL_DIM_MATRICES["taylor_blast_wave"]
representation_scaling.buckingham_pi_nullspace(blast["matrix"], blast["variables"])["formatted_groups"]
                                                                         # ['R^5 * rho0 / (t^2 * E)']

# A* against Dijkstra on the synthetic terrain (Lecture 9)
cost = constants_benchmarks.make_topographic_terrain(56, 56, seed=42)["cost_grid"]
for method in ("dijkstra", "astar"):
    r = greedy_heuristic_search.grid_shortest_path_search(cost, (36, 6), (42, 42), method=method)
    print(method, round(r["total_cost"], 4), r["nodes_expanded"])     # 63.3145 1704; 63.3145 532

# the eight-queens problem as exact cover (Lecture 10)
reductions_constraints.reduce_n_queens_to_exact_cover(8)["solution_count"]                   # 92

# a percolating cluster above the threshold (Lecture 14)
emergence_verification.site_percolation_2d(L=64, p_occupy=0.72, seed=14)["largest_cluster_fraction"]   # 0.705
```

## What's inside

**Part I. Representation, precision and dimensional invariants**

| Lecture | Topics | Checked against |
|---|---|---|
| [0. Floating-point numbers, cancellation and compensated summation](notebooks/part1_representation/00_ieee754_floating_point_cancellation_compensated_invariants.ipynb) | the bits of a `float64`; absorption and cancellation; compensated summation; Welford's running variance; log-sum-exp | `math.fsum`; a variance computed by hand; the direct formula where it does not overflow |
| [1. Dimensional analysis: the Buckingham Pi theorem and Taylor's estimate of the Trinity yield](notebooks/part1_representation/01_buckingham_pi_dimensional_reduction_taylor_trinity.ipynb) | the Buckingham Pi theorem with exact rational null spaces; Taylor's estimate of the Trinity energy; collapse of pipe-flow data; scale models | $\mathbf{D}\boldsymbol{\pi} = \mathbf{0}$; $R \propto t^{2/5}$; the law used to generate the synthetic data |
| [2. Loop invariants, state machines and conservation laws as code contracts](notebooks/part1_representation/02_state_machines_loop_invariants_conservation_contracts.ipynb) | loop invariants and variants; binary exponentiation; the Dutch national flag partition; state machines and reachability; conservation in flux updates | Python's `pow`; assertions at every step; exhaustive search of the state space |

**Part II. Scaling, divide and conquer, spatial and frequency hierarchies**

| Lecture | Topics | Checked against |
|---|---|---|
| [3. Measuring cost: doubling ratios, prefix sums, monotonic queues and cell lists](notebooks/part2_complexity_space/03_asymptotic_scaling_prefix_integrals_monotonic_deques_cell_lists.ipynb) | doubling ratios; summed-area tables; monotonic deques; cell lists; two pointers | brute-force sums and maxima; all-pairs neighbour search |
| [4. Divide and conquer: recursion trees, binary search on the answer and inversion counting](notebooks/part2_complexity_space/04_recursive_decomposition_parametric_search_mergesort_inversions.ipynb) | the master theorem; binary search on the answer; inversion counting with merge sort; golden-section search; quickselect | brute-force inversion counts; the feasibility test on both sides of the bisected value |
| [5. Spatial and frequency hierarchies: Barnes–Hut quadtrees and the fast Fourier transform](notebooks/part2_complexity_space/05_spatial_frequency_hierarchies_barnes_hut_quadtrees_fft.ipynb) | Barnes–Hut quadtrees; the radix-2 FFT; convolution and matched filtering; bit-reversal FFT | exact forces at $\theta = 0$; `np.convolve` and `np.fft.fft` |

**Part III. Dynamic programming, greedy choices and informed search**

| Lecture | Topics | Checked against |
|---|---|---|
| [6. Dynamic programming: knapsack, sequence alignment and seam carving](notebooks/part3_optimality_search/06_overlapping_subproblems_memoization_alignment_seam_carving.ipynb) | overlapping subproblems; the 0/1 knapsack; sequence alignment and edit distance; seam carving; two-row tables | enumeration of all subsets; the naive recursion for small sizes |
| [7. Decisions under uncertainty: stochastic dynamic programming for energy storage](notebooks/part3_optimality_search/07_sequential_decisions_uncertainty_stochastic_bellman_storage.ipynb) | stochastic dynamic programming for storage; the flaw of averages; the value of perfect information; the efficiency deadband; value iteration | an exhaustive policy tree; the threshold $P/\eta^2$; the contraction factor $\gamma$ |
| [8. Greedy algorithms: exchange arguments, optimal caching and Bélády's anomaly](notebooks/part3_optimality_search/08_greedy_exchange_proofs_belady_optimal_caching_anomalies.ipynb) | exchange arguments; interval scheduling; Bélády's optimal cache; the FIFO anomaly; coin systems | dynamic programming oracles; exhaustive counterexample search |
| [9. Shortest paths on terrain: breadth-first search, Dijkstra and A*](notebooks/part3_optimality_search/09_informed_exploration_bfs_dijkstra_admissible_astar_terrain.ipynb) | breadth-first search, Dijkstra and A* on terrain; weighted A*; 4- and 8-neighbour grids; bidirectional search | Dijkstra's costs; Pohl's bound; $20\sqrt{2}$ on a flat grid |

**Part IV. Problem reduction, information and data streams**

| Lecture | Topics | Checked against |
|---|---|---|
| [10. Problem reduction: exact cover with Algorithm X](notebooks/part4_reduction_information/10_problem_reduction_knuth_algorithm_x_exact_cover_synthesis.ipynb) | exact cover and Algorithm X; $N$ queens; Latin squares; MRV branching | the OEIS sequence A000170; the count 144 derived by hand; the 288 Sudoku boards of order 4 |
| [11. Dependency graphs: critical paths, maximum flow and Braess's paradox](notebooks/part4_reduction_information/11_dependency_dags_critical_path_slack_network_bottlenecks.ipynb) | critical paths and slack; crashing; single points of failure; Braess's paradox; maximum flow and minimum cut | enumeration of all paths; the minimum cut by brute force; equilibrium times worked out by hand |
| [12. Information: entropy, Kullback–Leibler divergence and fault diagnosis](notebooks/part4_reduction_information/12_thinking_in_bits_shannon_entropy_kl_optimal_fault_diagnosis.ipynb) | surprise and entropy; the Kullback–Leibler divergence; fault-isolation trees; noisy tests | Shannon's bound $H(p)$; exact subset dynamic programming; the chain rule of entropy |
| [13. Data streams: reservoir sampling, Bloom filters and count–min sketches](notebooks/part4_reduction_information/13_sublinear_memory_streams_reservoir_bloom_count_min_sketches.ipynb) | reservoir sampling; Bloom filters; count–min sketches; HyperLogLog; Misra–Gries | exact inclusion probabilities; the false-positive formula; exact counts |

**Part V. Emergence, randomness and verification**

| Lecture | Topics | Checked against |
|---|---|---|
| [14. Percolation: critical thresholds and cluster connectivity](notebooks/part5_emergence_verification/14_critical_thresholds_phase_transitions_2d_percolation_clusters.ipynb) | site percolation; finite-size scaling; tortuosity; union-find; resistor networks | $p_c = 0.5927$; Hoshen–Kopelman labelling; conservation of current |
| [15. Emergence: traffic jams in a cellular automaton and flocking](notebooks/part5_emergence_verification/15_micro_rules_macro_emergence_phantom_traffic_vicsek_flocking.ipynb) | the Nagel–Schreckenberg traffic model; the fundamental diagram; Vicsek flocking; Schelling's model | $J = \min(\rho v_{\max}, 1 - \rho)$ for the deterministic model |
| [16. Random search and testing: simulated annealing, Latin hypercubes and metamorphic tests](notebooks/part5_emergence_verification/16_rugged_landscapes_simulated_annealing_lhs_metamorphic_oracles.ipynb) | Latin hypercube sampling; simulated annealing; metamorphic testing; shrinking a failing input | the exact 6-D integral; the perimeter of a regular 24-gon; `np.median` |
| [17. Project: planning a relief mission after an earthquake](notebooks/part5_emergence_verification/17_capstone_autonomous_disaster_relief_percolation_astar_sa_audit.ipynb) | a relief mission planned with the methods of all five parts (synthetic data, assumed aircraft parameters) | the Held–Karp optimum; brute-force knapsack and split oracles |

Worked solutions to all 54 exercises are in [`solutions/`](solutions), one notebook for each lecture.
The 24 Mental Moves are collected in [docs/playbook.md](docs/playbook.md), a plan for a semester is in
[docs/syllabus.md](docs/syllabus.md), and the symbols are collected in [docs/notation.md](docs/notation.md).

<p align="center">
<img src="docs/images/mental_moves.png" width="860" alt="The 24 Mental Moves as tiles coloured by the part of the course, each with its number, its name, the lecture that introduces it and the function of the package that carries it out">
<br>
<sub>The 24 Mental Moves, with the lecture that introduces each one and the function of the package that carries it out; the colour is the part of the course. (<code>scripts/make_readme_map.py</code>)</sub>
</p>

## The `engthink` package

| Module | Purpose |
|---|---|
| `constants_benchmarks` | the Trinity radius–time data of Taylor (1950), four dimensional matrices, the catalogue of the 24 Mental Moves, and generators of synthetic terrain, station coordinates and a circle benchmark for tours |
| `representation_scaling` | inspection of `float64` numbers, compensated summation, Welford's running moments, log-sum-exp, exact rational null spaces for the Buckingham Pi theorem, and the Dutch national flag partition |
| `invariants_complexity` | power-law fits and doubling ratios of measured costs, summed-area tables, sliding-window maxima with a monotonic deque, and cell-list neighbour search |
| `divide_spatial` | binary search on the answer (continuous and integer), merge sort with inversion counting, the radix-2 FFT and convolution, and a two-dimensional Barnes–Hut quadtree |
| `dynamic_optimality` | the 0/1 knapsack, Needleman–Wunsch alignment, edit distance, seam carving, and stochastic dynamic programming for storage |
| `greedy_heuristic_search` | earliest-finish interval scheduling, Bélády's optimal cache with LRU and FIFO, and breadth-first search, Dijkstra and A* on grids |
| `reductions_constraints` | Algorithm X for exact cover with secondary columns, the reductions of $N$ queens and Latin squares, and the critical-path method |
| `information_streams` | entropy and KL divergence, information-gain fault-isolation trees, reservoir sampling, Bloom filters and count–min sketches |
| `emergence_verification` | site percolation with union-find, the Nagel–Schreckenberg model, Vicsek flocking, Latin hypercube integration, simulated annealing of tours, and a metamorphic test harness |
| `plotting` | the plotting style and the colour palette of the figures (Matplotlib) |

Run the tests with `pytest -q`. They include unit tests of the nine modules, the 180 checks of
`scripts/validate.py`, and checks that all 36 notebooks are stored executed, free of errors and with
every figure captioned.

## Repository layout

```
engthink/                                the Python package
notebooks/part1_representation/          Lectures 0-2, executed
notebooks/part2_complexity_space/        Lectures 3-5
notebooks/part3_optimality_search/       Lectures 6-9
notebooks/part4_reduction_information/   Lectures 10-13
notebooks/part5_emergence_verification/  Lectures 14-17
solutions/                               worked solutions to the exercises, executed
tests/                                   tests of the package and of the stored notebooks
docs/                                    introduction, playbook, syllabus, notation, validation report and references; images
scripts/                                 the plain-text sources of the notebooks and the script that builds them;
                                         the validation report; the figures of this page
myst.yml                                 Jupyter Book 2 configuration
```

The notebooks are built from plain-text sources: edit `scripts/lectures_*.py` or
`scripts/lecture_figures.py` and run `python scripts/build_notebooks.py`, which executes every
notebook in a fresh kernel. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Suggested references

The notebooks are self-contained and do not follow any book. Original papers are named in the
lectures where a result is used, and are listed with books for further study in
[docs/references.md](docs/references.md), from Taylor's analysis of the Trinity film,
*Proc. R. Soc. Lond. A* **201**, 175 (1950), to Knuth's *Dancing links* (2000).

## Companion books

- [from-formulas-to-programs](https://github.com/ktwyw/from-formulas-to-programs): a first course in
  programming for engineers.
- [error-analysis](https://github.com/ktwyw/error-analysis): evaluating, propagating and reporting
  uncertainty.
- [engml-1-foundations](https://github.com/ktwyw/engml-1-foundations),
  [engml-2-applied](https://github.com/ktwyw/engml-2-applied) and
  [engml-3-frontier](https://github.com/ktwyw/engml-3-frontier): machine learning and
  physics-informed modelling for chemical and materials engineers, in three volumes.
- [engsim](https://github.com/ktwyw/engsim): molecular dynamics and Monte Carlo simulation from scratch.
- [engcfd](https://github.com/ktwyw/engcfd): computational fluid dynamics and finite-volume transport.
- [engmaterials](https://github.com/ktwyw/engmaterials): computational materials science.
- [engtransport](https://github.com/ktwyw/engtransport): heat and mass transfer through worked problems.
- [onsager-variational-methods](https://github.com/ktwyw/onsager-variational-methods): variational
  methods in soft matter.

## Scope and limitations

- **Synthetic data.** Apart from Taylor's Trinity data and the published constants named in the
  text, the data are generated in the notebooks: the pipe-flow measurements (Lecture 1), the
  microgrid record (Lecture 4), the radar echo (Lecture 5), prices and inflows (Lecture 7), the
  terrain and station coordinates (Lectures 9, 17), the valve priors and sensor histograms
  (Lecture 12) and the telemetry streams (Lecture 13).
- **Assumed parameters.** Storage efficiencies, the battery and drone parameters of Lectures 4 and
  17, the memory budgets of Lecture 13 and the dawdling probabilities of Lecture 15 are assumed and
  labelled so in the lectures.
- **Lectures 0 to 2.** The floating-point lecture covers `float64` and the methods shown; it is not
  a full error analysis. The Trinity estimate depends on the frames used: all 25 frames give
  16.4 kt, those from 0.24 ms on give 17.3 kt.
- **Lectures 3 to 5.** Costs are counted as operations of the Python implementations, not timed;
  the fitted exponents refer to the sizes used and should not be extrapolated far. The Barnes–Hut
  tree uses monopoles only.
- **Lectures 6 to 9.** The storage model has one reservoir, discrete states and independent
  inflows. The grids of Lecture 9 are small, and the costs are cell-entry costs.
- **Lectures 10 to 13.** Algorithm X is written with dictionaries, not dancing links, and is meant
  for small instances. The sketches use SHA-256 for hashing and are written for clarity, not speed.
- **Lectures 14 to 16.** Percolation is on small square lattices and the critical exponents are
  quoted, not measured. The traffic and flocking models are minimal models; they show mechanisms,
  not quantitative traffic or animal data.
- **Lecture 17.** The earthquake scenario is fictional, and the routes, sorties and payloads are
  outputs of the models with synthetic data.
- **The code** is written to be read. It is not a replacement for optimized libraries.

## Roadmap

Planned: a lecture on floating-point error in iterative solvers, dancing links beside the
dictionary version of Algorithm X, a second example with measured data in each part, and timing
measurements beside the operation counts. Corrections and suggestions are welcome through the
[issue tracker](https://github.com/ktwyw/engthink/issues).

## Author

**Yanwei Wang**, Department of Chemical and Materials Engineering, School of Engineering, Nazarbayev
University, Astana, Kazakhstan · yanwei.wang@nu.edu.kz ·
ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)

## Citing

Please cite the material using the metadata in [`CITATION.cff`](CITATION.cff).

## License

Code (`engthink/`, `tests/`, `scripts/` and the code cells of the notebooks):
[MIT](LICENSE). Text, figures and notebook outputs: [CC BY 4.0](DATA_LICENSE.md).
