"""Captions of the figures drawn in the lectures and in the solutions, and extra figure cells.

``CAPTIONS[num][key]`` is the caption of the figure drawn by the cell ``key``: ``demo1`` to ``demo4`` and
``inside`` in a lecture (captioned **Figure N.k.**), ``ex1`` to ``ex3`` in its solutions (**Figure SN.k.**).
"""

CAPTIONS = {
    "00": {
        "demo1": "Spacing of `float64` numbers. (a) The unit in the last place, $\\mathrm{ulp}(x)$, in units of "
                 "$\\varepsilon_{\\mathrm{mach}}$, doubles at every power of two, so the relative spacing "
                 "$\\mathrm{ulp}(x)/x$ (dashed) saws between $\\varepsilon_{\\mathrm{mach}}/2$ and "
                 "$\\varepsilon_{\\mathrm{mach}}$. (b) Over 33 decades the absolute spacing grows in proportion to $|x|$; "
                 "it reaches 1 (dotted) at $2^{52} \\approx 4.5 \\times 10^{15}$ and 2 at $2^{53}$, beyond which odd integers cannot be represented.",
        "demo2": "Relative error of a long sum of small increments on a large baseline, against the stream length $N$. "
                 "Naive left-to-right summation loses about $10^{-6}$ of the result; the Neumaier/Babuška compensated sum "
                 "stays below machine epsilon (dotted) for every $N$.",
        "demo3": "Relative error of the population variance when a constant offset $C$ is added to the data. The one-pass "
                 "formula $\\overline{x^2} - \\bar{x}^2$ loses accuracy as $\\kappa^2 \\varepsilon_{\\mathrm{mach}}$, with "
                 "$\\kappa = C/\\sigma$, and has no correct digit left at $C = 10^8\\,\\mathrm{Pa}$; Welford's recurrence "
                 "loses only as $\\kappa \\varepsilon_{\\mathrm{mach}}$.",
    },
    "01": {
        "demo2": "Taylor's analysis of the Trinity film. (a) Radius of the blast wave against time for the 25 frames, with "
                 "the law $R \\propto t^{2/5}$ (line); the fitted slope is 0.406. (b) The combination $R\\,t^{-2/5}$ is nearly "
                 "constant after the first frames; its mean plateau, 578.4, corresponds to an energy of 16.4 kt of TNT.",
        "demo3": "Dimensionless collapse of synthetic pipe-flow data. (a) Pressure gradient against mean velocity for five "
                 "fluids: the points scatter over six decades. (b) The same points as a friction factor against the "
                 "Reynolds number fall on one curve, laminar below about 2000 and turbulent above.",
    },
    "02": {
        "demo2": "Dutch national flag partition of 36 wafer readings. (a) State of the array at every iteration: the "
                 "unclassified zone (grey) shrinks by exactly one cell per step while the low zone (blue) grows from "
                 "the left, the high zone (red) from the right and the in-spec zone (green) between them. (b) The partitioned output, with the two thresholds at "
                 "95 and 105 nm.",
        "demo4": "Conservation as a code contract on a diffusion network. (a) Total mass against time step: the antisymmetric "
                 "face-flux update keeps 100 kg exactly, while clipping negative values after an over-large step creates "
                 "mass. (b) The mixing entropy of the conservative update rises monotonically towards its equilibrium "
                 "value $\\ln N$.",
    },
    "03": {
        "demo1": "Doubling-ratio diagnostics for five synthetic cost laws. (a) Operation counts $C(N)$ on log-log axes. "
                 "(b) The local exponent $\\log_2[C(2N)/C(N)]$: it settles at 0, 1 and 2 for constant, linear and quadratic "
                 "cost, decreases slowly towards 0 for $\\log N$, and stays a little above 1 for $N \\log N$.",
        "demo3": "Sliding-window maxima. (a) A synthetic turbulent pressure signal and its rolling maximum over a window of "
                 "60 samples. (b) Comparisons against the window width $k$: the naive scan grows as $N k$, the monotonic "
                 "deque stays below $2N$ for every $k$.",
        "demo4": "Neighbour search at constant density: the number of pairwise distance evaluations against the number of "
                 "particles. All pairs grow with exponent 2.00; the cell list grows with exponent 1.04.",
    },
    "04": {
        "demo1": "Work of synthetic recursions $T(N) = a\\,T(N/2) + N$ for $a = 1, 2, 3, 4$. The fitted exponents, 1.00, "
                 "1.17, 1.61 and 2.00, follow the three regimes of the master theorem ($N$, $N \\log N$ and "
                 "$N^{\\log_2 a}$).",
        "demo2": "State of charge of the microgrid battery over the synthetic seven-day record. At the bisected capacity "
                 "$E_{\\min} = 228.2\\,\\mathrm{MWh}$ (solid) the battery just touches the 10 % reserve (dotted) at the "
                 "bottom of the calm, cloudy spell; at $0.85\\,E_{\\min}$ it runs empty, at $1.2\\,E_{\\min}$ it keeps a margin.",
    },
    "05": {
        "demo1": "Barnes–Hut on 240 clustered bodies. (a) The quadtree: large cells cover the empty space between the "
                 "clusters, small cells the dense cores. (b) Force magnitudes from the tree at $\\theta = 0.55$ against the "
                 "exact forces; the points lie on the diagonal, with an RMS error of 0.41 % and 4.9 times fewer kernel "
                 "evaluations.",
        "demo2": "Accuracy and cost of Barnes–Hut. (a) RMS force error against the reduction in kernel evaluations for "
                 "opening angles from 0.15 to 1.05. (b) Kernel evaluations against $N$ at $\\theta = 0.65$, with exponent "
                 "1.40, compared with all $N(N-1)$ pairs.",
        "demo4": "Matched filtering of a synthetic radar echo. (a) The received trace (grey) with the echo of amplitude 1.15 "
                 "(red) under noise of standard deviation 2.0. (b) The correlation with the time-reversed chirp, computed with "
                 "the radix-2 FFT, peaks at the true delay of 620 samples (dashed).",
    },
    "06": {
        "demo1": "Calls of the naive three-way alignment recursion, $C(N, N)$, against the number of distinct states "
                 "$(N+1)^2$ that a table has to fill. At $N = 14$ the ratio is $5.3 \\times 10^7$.",
        "demo2": "Value of the instrument payload against the mass budget $W$ for the seven instruments of Demonstration 2. "
                 "The exact 0/1 dynamic program (solid) lies between the greedy density rule (dotted) and the fractional "
                 "upper bound (dashed); at $W = 10\\,\\mathrm{kg}$ (vertical line) the values are 46.5, 52.5 and 54.2.",
        "demo3": "Needleman–Wunsch score table $F(i, j)$ for the transmitted and received packet headers, with the optimal "
                 "traceback path. Horizontal and vertical steps are gaps, diagonal steps matches or substitutions.",
        "demo4": "Seam carving of a synthetic field with three vortex cores. (a) The field and eight successive "
                 "minimum-energy seams, each penalised once used; most follow the calm columns at the edges. (b) The "
                 "cumulative energy table $M(r, c)$ of the first seam, which runs down the right-hand edge.",
    },
    "07": {
        "demo1": "Expected six-stage profit against the initial state of charge. The certainty-equivalent plan (dashed), "
                 "which replaces the random inflow by its mean, overestimates the stochastic Bellman value (solid) at every "
                 "state, by up to 1,123 USD; the shaded gap comes from spillage that the mean inflow hides.",
        "demo2": "The 24-hour synthetic price profile and the optimal policy. (a) Hourly price with the midday trough and the "
                 "evening peak. (b) Optimal action $a^*(t, \\mathrm{SOC})$: charging (blue) in the cheap hours, discharging "
                 "(red) at the peak, holding (white) in between.",
        "demo3": "Mean daily profit over 250 synthetic weather days for the myopic rule, the stochastic Bellman policy and the "
                 "clairvoyant policy that knows the inflows in advance. The difference between the last two, 220 USD per "
                 "day, is the expected value of perfect information.",
        "demo4": "Effect of the round-trip efficiency $\\eta^2$. (a) Expected daily profit. (b) Fraction of the policy table "
                 "in which the optimal action is to hold, which falls from about 46 % at $\\eta^2 = 0.36$ to 4 % at "
                 "$\\eta^2 = 1$.",
        "inside": "Value iteration on an infinite-horizon problem with $\\gamma = 0.92$: the sup-norm change between "
                  "successive iterates (solid) decreases geometrically and stays below the contraction bound (dashed) for all "
                  "341 iterations.",
    },
    "08": {
        "demo1": "Interval scheduling on the 11-interval trap. (a) Earliest finish time selects four compatible jobs (green). "
                 "(b) Fewest conflicts first takes $(4.5, 6.5)$, which has only two conflicts, and ends with three jobs (red).",
        "demo2": "Cache misses on a 600-request synthetic Zipf trace against the cache capacity. Bélády's furthest-in-future "
                 "policy is the lower bound; LRU and FIFO lie above it at every capacity.",
        "demo3": "Bélády's anomaly on the 12-request string. FIFO has 9 misses with 3 frames and 10 with 4; LRU and Bélády's "
                 "policy never have more misses with more frames.",
        "demo4": "Extra coins used by the greedy rule over the optimum for amounts 1 to 80. The US system "
                 "$\\{1, 5, 10, 25\\}$ needs none; the invented system $\\{1, 15, 25\\}$ fails for 31 amounts, by up to 8 coins.",
    },
    "09": {
        "demo1": "Paths across the synthetic terrain (colour: elevation). Breadth-first search (dashed) minimises the number "
                 "of steps and crosses high ground, cost 135.8; Dijkstra (solid) minimises the energy cost, 107.4, with the "
                 "same 84 steps.",
        "demo2": "Cells expanded on the route from (36, 6) to (42, 42). (a) Dijkstra expands 1,704 cells in all directions. "
                 "(b) A* with the admissible heuristic expands 532 cells and finds the same path (line).",
        "demo3": "Weighted A* on the route of Demonstration 1. (a) Expanded cells against the weight $w$; the vertical line "
                 "marks $w = 1$. (b) Cost ratio $C(w)/C^*$ (solid) against Pohl's bound $w$ (dashed): the actual loss is at "
                 "most 20 % at $w = 4$, far below the bound.",
        "demo4": "A* paths with 4 neighbours and the Manhattan heuristic (dashed, cost 107.4) and with 8 neighbours and the "
                 "Euclidean heuristic (solid, cost 93.7). The 4-neighbour path has to move in a staircase.",
    },
    "10": {
        "demo1": "Incidence matrix of Knuth's exact-cover example: rows are the candidate subsets A to F, columns the "
                 "elements 1 to 7. The selected rows B, D and F (dark) cover every column exactly once.",
        "demo2": "$N$-queens solved as exact cover. (a) The first solution for $N = 8$. (b) Number of solutions for "
                 "$N = 1$ to 8, equal to the OEIS sequence A000170.",
        "demo3": "Latin square completion. (a) The 6 × 6 partial design (dots are open cells). (b) The first of the 144 "
                 "completions found by Algorithm X.",
        "demo4": "Search nodes on a logarithmic scale for three Latin-square puzzles with fixed column order and with MRV "
                 "branching. MRV reduces the nodes by factors of 31, 2,666 and 898; on the contradictory puzzle it needs "
                 "4 nodes.",
    },
    "11": {
        "demo1": "Gantt chart of the nine turnaround tasks at their earliest start times. Critical tasks (red) have zero "
                 "slack; for the other tasks (blue) the hatched bar shows the slack, 2 to 12 h. The project takes 39 h.",
        "demo2": "Project duration against the hours by which `D_Catalyst` is shortened. Each hour saves one hour until "
                 "12 h (dotted), when the parallel branches become critical; shortening the non-critical tasks (dashed) "
                 "saves nothing.",
        "demo3": "Loss of throughput when each link of the eight-substation network fails. Any link of the two redundant "
                 "diamonds costs 41.2 %; the single bridge `3->4` costs 100 %.",
        "demo4": "Braess's network: equilibrium travel time against the demand $F$. Above about 3,000 vehicles per hour the "
                 "Wardrop equilibrium with the zero-time cross-link (solid) is slower than without it (dashed); at "
                 "$F = 4{,}000$ the times are 80 and 65 min. The dotted curve is the social optimum with the link.",
    },
    "12": {
        "demo1": "Information content of the synthetic valve prior. (a) Failure probability $p_i$ (bars) and self-information "
                 "$-\\log_2 p_i$ (line); the entropy is 3.00 bits against 4.00 for a uniform prior. (b) Binary entropy "
                 "$H_2(q)$, largest for a 50/50 split.",
        "demo2": "Drift detection with the KL divergence. (a) Healthy histogram $q$ and a live histogram $p$ with 12 % of "
                 "the probability moved into a synthetic tail near $x = 3.2$. (b) Forward and reverse divergence for a "
                 "shifted Gaussian; both are zero only when the distributions coincide, and they differ elsewhere.",
        "demo3": "Fault isolation. (a) Expected number of tests for the five strategies, with the entropy as lower bound. "
                 "(b) Depth of each valve in the information-gain tree (steps) against the ideal code length "
                 "$-\\log_2 p_i$ (dashed): common valves are found in 2 tests, rare ones in 7.",
        "demo4": "Noisy tests. (a) Mutual information of one reading against the crossover probability $\\epsilon$ for a "
                 "balanced and an unbalanced test; it vanishes at $\\epsilon = 0.5$. (b) Posterior entropy against the "
                 "number of polls for four noise levels; at $\\epsilon = 0.5$ it does not decrease.",
    },
    "13": {
        "demo1": "Reservoir sampling with $k = 5$ from a stream of 50 items. (a) Inclusion frequency of each item over 5,000 "
                 "runs; all lie close to $k/N = 0.1$. (b) Exact inclusion probability of three items against the number of "
                 "items seen; all reach $k/N$ at the end.",
        "demo2": "Bloom filter with 10 bits per item. (a) False-positive rate against the number of hash functions: theory "
                 "(dashed) and 3,000 queries of unseen IDs (points); the minimum lies near $k^\\star = 6.93$. (b) Fraction "
                 "of bits set, which passes 50 % at $k^\\star$.",
        "demo3": "Count–min sketch on a synthetic Zipf stream of 12,000 events. (a) Exact and estimated counts of the twelve "
                 "most frequent codes with 4 × 128 counters; no estimate is low. (b) Maximum and mean error per event "
                 "against the table width $w$, with the bound $e/w$ (dashed), which holds with high probability, not for "
                 "every item.",
        "demo4": "HyperLogLog with 64 one-byte registers. (a) Estimated against true number of distinct IDs. (b) Memory of "
                 "an exact set against the constant 64 bytes of the sketch.",
    },
    "14": {
        "demo1": "Site percolation on a 64 × 64 lattice. (a)–(c) Clusters at $p = 0.45$, 0.593 and 0.72; finite clusters "
                 "are blue, the spanning cluster red. (d) Fraction of sites in the largest cluster of one lattice against "
                 "$p$ (seed 14); it rises steeply near $p_c$ (dotted). The red points mark the three maps; map (b) uses "
                 "another seed and lies off the curve.",
        "demo2": "Finite-size scaling for $L = 16$, 32 and 64. (a) Spanning probability, whose slope at $p_c$ grows with $L$. "
                 "(b) Fraction of sites in the largest cluster.",
        "demo3": "Tortuosity of the shortest spanning path. (a) The shortest top-to-bottom path through open sites on a "
                 "36 × 36 lattice at $p = 0.595$. (b) Ensemble tortuosity against $p$: 1.46 just above $p_c$, falling to 1 "
                 "as $p \\to 1$.",
        "demo4": "Operations of cluster labelling against the number of sites. Path-compressed union-find grows with "
                 "exponent 1.03, global relabelling with exponent 1.92.",
    },
    "15": {
        "demo1": "Space-time diagrams of the Nagel–Schreckenberg model, time running downward. (a) Free flow at "
                 "$\\rho = 0.11$: cars move to the right in parallel streaks. (b) At $\\rho = 0.30$ bands of stopped cars "
                 "(red) form and move to the left, against the traffic.",
        "demo2": "Fundamental diagram. (a) Flow against density for the deterministic model ($p_{\\mathrm{slow}} = 0$), which "
                 "follows $\\min(\\rho v_{\\max}, 1 - \\rho)$, and with dawdling ($p_{\\mathrm{slow}} = 0.25$), whose peak is "
                 "lower and at lower density. (b) Mean speed with dawdling.",
        "demo3": "Vicsek flocking with 130 agents. (a) Steady-state polarization against the angular noise $\\eta$; the dashed "
                 "line is $1/\\sqrt{N}$. (b) A snapshot at $\\eta = 0.25$, where the agents move together.",
        "demo4": "Flow (blue, left axis) and fraction of stopped cars (red, right axis) at $\\rho = 0.22$ against the dawdling "
                 "probability. Removing the dawdling raises the flow from 0.40 to 0.77 cars per tick.",
    },
    "16": {
        "demo1": "Latin hypercube sampling. (a) Twelve points of a random sample (crosses), with empty and doubly occupied "
                 "strata, and of a Latin hypercube (circles), with one point in every row and column. (b) Standard error of "
                 "the 6-D integral against the number of evaluations; the variance ratio is 155 to 915.",
        "demo2": "Simulated annealing on 50 synthetic stations. (a) Best tour length against the number of 2-opt iterations; "
                 "the dashed line is the greedy nearest-neighbour tour. (b) The annealed tour (solid) and the greedy tour "
                 "(dashed), which has long return jumps.",
        "demo3": "Metamorphic violations found in 80 random inputs for `np.median` and four buggy versions. The reference "
                 "passes; every bug violates at least one law.",
        "demo4": "Length of the failing input before and after shrinking for bugs 1 and 4: 16 and 12 elements reduce to 2.",
    },
    "17": {
        "demo1": "Battery sizing of the relief drone (assumed aircraft data). (a) Safe range against the battery mass "
                 "fraction; the target of 45 km is reached at $f_{\\mathrm{bat}}^\\star = 55.8\\,\\%$ (dashed). (b) Take-off mass "
                 "against the battery fraction, with the selected design, 22.6 kg.",
        "demo2": "Synthetic relay network after the earthquake. 51 stations (blue) connect to the command depot (star); "
                 "9 stations (triangles) are cut off and need a direct drone visit.",
        "demo3": "Routing. (a) The A* corridor across the synthetic terrain around the no-fly zone. (b) The annealed tour "
                 "through 12 sites, 272.7 km, starting from the command depot (star).",
        "demo4": "Payload and launch. (a) Value density of the medical modules; the green ones are packed, 4,500 g in all. "
                 "(b) Launch schedule; red tasks are critical, light bars show slack. The turnaround takes 13 min.",
    },
}

SOLUTION_CAPTIONS = {
    "04": {"ex3": "Multi-hop relay radius. (a) The breadth-first tree that connects all 50 stations to the gateway within "
                  "4 hops at $R_{\\min} = 27.85\\,\\mathrm{km}$. (b) $R_{\\min}$ against the hop budget."},
    "06": {"ex1": "Edit distances between the ten sequences of the corpus. The matrix is symmetric with a zero diagonal.",
           "ex3": "Seam carving of a synthetic two-plume field. (a) The original 36 × 64 field. (b) The field after removing 16 "
                  "seams, 36 × 48, with both plumes intact."},
    "07": {"ex1": "Checks of the Bellman solution. (a) Marginal value of stored energy against the state of charge; it "
                  "decreases, so $V_0$ is concave. (b) Optimal first-period action against the second-period price: the "
                  "switch from holding to charging occurs at $P_{\\mathrm{buy}}/\\eta^2 = 62.5$ USD/MWh (dashed).",
           "ex3": "Closed-loop Bellman dispatch over 500 synthetic weather days: median state of charge (line) and the band "
                  "between the 10th and 90th percentiles."},
    "09": {"ex3": "Rover tour from the depot (star) through six targets on the synthetic terrain. The Held–Karp order with "
                  "A* legs costs 283.4."},
    "11": {"ex3": "Distribution of the project duration over 4,000 Beta-PERT samples. The mean, 25.50 days (solid), lies "
                  "2.50 days above the deterministic critical-path value (dashed); the dotted line is the 90th percentile."},
    "12": {"ex1": "Entropies of the coupled fault-sensor distribution against the coupling $\\lambda$. $H(X)$ stays constant; "
                  "$H(X|Y)$ falls and $I(X;Y)$ rises, and their sum equals $H(X)$ at every $\\lambda$.",
           "ex2": "First weighing of the 12-coin puzzle. Bars: largest number of states left after weighing $k$ against "
                  "$k$ coins; only 4 against 4 leaves no more than $3^2 = 9$ (dashed). Line: information gained, largest at "
                  "4 against 4, $\\log_2 3$ bits.",
           "ex3": "Mean posterior entropy against the number of noisy polls for round-robin polling (dashed) and for choosing "
                  "each poll by the expected entropy drop (solid)."},
    "13": {"ex1": "Percentage of bits set in Bloom filters for two nodes, for their OR-merge, for a filter built centrally on "
                  "the union, and for intersections. The OR-merge and the central filter are identical.",
           "ex2": "Two failure modes. (a) Inclusion probability of each stream position for Vitter's algorithm and for a "
                  "naive overwrite, which forgets early items exponentially. (b) False-positive rate against the filter size "
                  "for the optimal and a fixed number of hashes; with 18 hashes the filter saturates.",
           "ex3": "Largest underestimate of the Misra–Gries summary against the number of counters $k$, below the "
                  "worst-case bound $N/(k+1)$ (dashed)."},
    "14": {"ex1": "Ensemble spanning probability on 50 × 50 lattices with common random numbers (line), the points evaluated "
                  "by bisection, and the bisected threshold 0.5941 against $p_c = 0.5927$.",
           "ex2": "Spanning probability on $48 \\times 48$ lattices with 4- and 8-neighbour connectivity. The thresholds "
                  "differ by 18.5 percentage points (shaded).",
           "ex3": "Random resistor network. (a) Spanning cluster at $p = 0.605$ with the current-carrying backbone (red) and the "
                  "dead ends (gold), 68 % of the cluster. (b) Mass of the spanning cluster and conductance against $p$; the "
                  "conductance rises much more slowly."},
    "15": {"ex1": "Steady-state flow of the deterministic model at 15 densities (points) against "
                  "$\\min(4\\rho, 1 - \\rho)$ (dashed), with the critical density 0.20 (dotted).",
           "ex2": "Two simulation bugs. (a) Flow at $\\rho = 0.5$: the in-place update gives 2.0, four times the physical "
                  "limit $1 - \\rho$. (b) East–west velocity of a westward flock: the circular mean keeps it at $-1$, the "
                  "arithmetic mean of the angles reverses it.",
           "ex3": "Schelling's model on a 36 × 36 grid. (a) The initial random mix. (b) The equilibrium at $\\tau = 0.35$. "
                  "(c) Final like-neighbour share against the tolerance $\\tau$, always well above $\\tau$ itself (dashed)."},
    "16": {"ex1": "A point set (circles) and its image under a rotation, a translation and a scaling by 1.5; the convex "
                  "perimeter scales by exactly 1.5.",
           "ex2": "Two testing traps. (a) Final tour lengths over 20 starts with proper annealing and with instant quenching. "
                  "(b) Pass rate of the buggy median under five hand-picked tests and under 50 metamorphic trials.",
           "ex3": "Violations of the three metamorphic laws by weighted A* with $w = 3.5$, found without a reference "
                  "solver."},
    "17": {"ex1": "Exact tour. (a) The Held–Karp tour through 11 sites (solid) and the annealed tour (dashed), both "
                  "272.02 km. (b) States of the Held–Karp table and brute-force tours against the number of sites.",
           "ex2": "Two mission failures. (a) Cumulative energy along the straight path and along the A* detour against the "
                  "battery capacity (dashed). (b) Fraction of stations connected to the depot against the radio range.",
           "ex3": "The four sorties of the split plan from the charging depot (star), each within the range of 195 km."},
}

FIGURES = {}
