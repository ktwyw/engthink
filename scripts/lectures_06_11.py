"""Text and code of lectures 06 to 11, as plain data for scripts/build_notebooks.py."""

LECTURES_06_11 = [
    {
        "num": r'''06''',
        "slug": r'''06_overlapping_subproblems_memoization_alignment_seam_carving''',
        "title": r'''6. Dynamic programming: knapsack, sequence alignment and seam carving''',
        "hook": r'''A naive recursive function that aligns two 14-character telemetry strings makes about $10^{10}$ calls, while a dynamic programming (DP) table of 225 cells gives the same answer. The idea behind the table is **Mental Move #15, Tabulate Overlapping Subproblems Once**: whenever exponential recursion repeatedly revisits the same small set of states, collapsing that call tree into a **Directed Acyclic Graph (DAG)** turns $\mathcal{O}(2^N)$ or $\mathcal{O}(3^N)$ brute force into polynomial shortest- or longest-path relaxation. In this lecture, you will see how **one** algorithmic blueprint—topological relaxation on an implicit state DAG with backpointers—unifies discrete **0/1 sensor-payload allocation** (`dynamic_optimality.knapsack_01_dp`), noisy **Needleman–Wunsch sequence alignment & Levenshtein edit distance** (`dynamic_optimality.sequence_alignment_dp`, `edit_distance_dp`), and Avidan & Shamir's (2007) **2-D content-aware seam carving** (`dynamic_optimality.seam_carving_min_energy`).''',
        "objectives": [
            r'''Quantify why naive divide-and-conquer grows exponentially when subproblems overlap, and collapse exponential call trees into polynomial DAG state tables via memoization and bottom-up tabulation.''',
            r'''Formulate exact 0/1 integer-capacity resource allocation (`dynamic_optimality.knapsack_01_dp`) and bracket its optimal value between greedy value-density heuristics and Dantzig's fractional LP relaxation.''',
            r'''Cast Needleman–Wunsch global sequence alignment (`dynamic_optimality.sequence_alignment_dp`) and Wagner–Fischer edit distance (`dynamic_optimality.edit_distance_dp`) as longest/shortest paths on an $(M+1)\times(N+1)$ edit DAG.''',
            r'''Compute minimum-energy 8-connected vertical seams (`dynamic_optimality.seam_carving_min_energy`) to resize 2-D scientific fields without distorting high-gradient features, and compress DP memory via rolling two-row buffers.''',
        ],
        "sec1_md": r'''## 1. Overlapping Subproblems: Exponential Call Trees vs. Polynomial State DAGs

Divide-and-conquer works well when subproblems are **disjoint** (like MergeSort splitting an array into two non-overlapping halves). When subproblems **overlap**, naive recursion recomputes the same states a very large number of times.

Consider aligning two prefixes of lengths $(i, j)$ where each state $(i, j)$ branches into three predecessors: $(i-1, j)$ (deletion), $(i, j-1)$ (insertion), and $(i-1, j-1)$ (match/substitution). Without memoization, the total number of recursive invocations $C(m, n)$ obeys:

$$C(m, n) = 1 + C(m-1, n) + C(m, n-1) + C(m-1, n-1), \qquad C(i, 0) = C(0, j) = 1 \tag{1.1}$$

Along the diagonal $m = n$, $C(n, n)$ grows faster than the central Delannoy numbers $D(n, n) \sim \frac{(1 + \sqrt{2})^{2n+1}}{2\sqrt{\pi n}} \approx \frac{5.828^n}{\sqrt{n}}$. Yet how many *distinct* argument pairs $(i, j)$ can ever exist in $0 \leq i \leq m,\; 0 \leq j \leq n$? **Exactly $(m + 1)(n + 1)$.**

$$\text{Naive Tree Calls } \Theta\!\left((3 + 2\sqrt{2})^N N^{-1/2}\right) \quad \xrightarrow{\text{DAG Tabulation}} \quad \text{Unique States } (N + 1)^2 = \Theta(N^2) \tag{1.2}$$

Every dynamic program requires just two structural ingredients:
1. **Optimal Substructure:** An optimal path to state $u$ extends an optimal path to one of its incoming DAG predecessors $p \in \mathrm{Pred}(u)$.
2. **Overlapping Subproblems:** Many exponentially numerous paths funnel through the same polynomial vertex set $V_{\mathrm{DAG}}$.''',
        "demo1_code": r'''heading("Demonstration 1: Exponential call trees against polynomial DAG tabulation")
mm15 = [m for m in constants_benchmarks.MENTAL_MOVES_DB if m["id"] == 15][0]
print(f"Mental Move #{mm15['id']} ({mm15['name']}): {mm15['invariant']}")

def count_naive_alignment_calls(m: int, n: int) -> int:
    """Actual recursive tree walk for small (m, n) to verify Equation (1.1) directly."""
    if m == 0 or n == 0:
        return 1
    return (
        1
        + count_naive_alignment_calls(m - 1, n)
        + count_naive_alignment_calls(m, n - 1)
        + count_naive_alignment_calls(m - 1, n - 1)
    )

# Compute exact call-tree size C(n, n) up to n = 14 via the recurrence, and verify against actual recursion for n <= 8:
n_max = 14
call_dp = np.ones((n_max + 1, n_max + 1), dtype=np.int64)
for i in range(1, n_max + 1):
    for j in range(1, n_max + 1):
        call_dp[i, j] = 1 + call_dp[i - 1, j] + call_dp[i, j - 1] + call_dp[i - 1, j - 1]

for n_chk in range(1, 9):
    assert count_naive_alignment_calls(n_chk, n_chk) == int(call_dp[n_chk, n_chk])

n_vals = np.arange(1, n_max + 1)
naive_diag = np.array([call_dp[k, k] for k in n_vals], dtype=float)
dag_states = (n_vals + 1.0) ** 2

assert call_dp[14, 14] > 10_000_000_000  # about 1.19e10 calls at N = 14
assert int(dag_states[-1]) == 225       # vs. just 225 unique DAG cells

print(f"{'Length N':>8s} | {'Naive Tree Calls C(N,N)':>24s} | {'DAG States (N+1)^2':>19s} | {'Redundancy Ratio':>18s}")
print("-" * 78)
for k in [2, 4, 6, 8, 10, 12, 14]:
    c_val = int(call_dp[k, k])
    s_val = (k + 1) ** 2
    print(f"{k:8d} | {c_val:24,d} | {s_val:19d} | {c_val / s_val:17.1f}x")

fig, ax = plt.subplots(figsize=(7.4, 4.1))
ax.semilogy(n_vals, naive_diag, marker="o", lw=2.3, color="#C0392B", label=r"Naive recursive tree calls $C(N, N) \sim 5.83^N$")
ax.semilogy(n_vals, dag_states, marker="s", lw=2.3, color="#2166AC", label=r"Memoized / tabulated DAG states $(N + 1)^2$")
ax.set_xlabel(r"Sequence length $N$")
ax.set_ylabel("Subproblem evaluations (log scale)")
ax.set_title("Recursive calls against distinct states")
ax.legend(fontsize=8.8)
plt.show()''',
        "post1_sec2_md": r'''**What Demonstration 1 shows.** At length $N = 14$, the naive three-way recursion makes $1.19 \times 10^{10}$ calls, whereas tabulation fills $15 \times 15 = 225$ cells, a ratio of $5.3 \times 10^7$, obtained only by never solving a state $(i, j)$ twice.

---

## 2. Discrete 0/1 Knapsack Allocation vs. Greedy & Fractional Relaxation

Suppose an autonomous underwater vehicle (AUV) has an integer payload mass budget $W \in \mathbb{Z}_{\geq 0}$ [kg] and $N$ candidate scientific instruments with integer masses $w_i > 0$ and information values $v_i > 0$. Each instrument is **indivisible** ($x_i \in \{0, 1\}$): you cannot saw a mass spectrometer in half.

Let $V(i, c)$ denote the maximum value achievable using a subset of the first $i$ instruments within capacity $c \in \{0, 1, \dots, W\}$. Conditioning on whether instrument $i$ is excluded ($x_i = 0$) or included ($x_i = 1$) yields Bellman's recurrence:

$$V(i, c) = \max\!\Big(V(i - 1, c),\; \mathbb{I}[w_i \leq c]\cdot \big(V(i - 1, c - w_i) + v_i\big)\Big), \qquad V(0, c) = 0 \tag{2.1}$$

How does exact 0/1 DP compare against two fast approximations?
- **Greedy Value-Density Heuristic:** Sort items by $v_i / w_i$ descending and pack whole items that fit. Fast ($\mathcal{O}(N \log N)$), but a single bulky high-ratio item can strand unused capacity (**packing fragmentation**).
- **Dantzig's Fractional Relaxation ($x_i \in [0, 1]$):** Take highest $v_i / w_i$ items plus a fractional slice of the boundary item to fill $W$ completely. Because $\{0, 1\}^N \subset [0, 1]^N$, this gives a **provable LP upper bound**:

$$V_{\mathrm{greedy}}(W) \;\leq\; V_{0/1}^*(W) \;\leq\; V_{\mathrm{fractional}}(W) \tag{2.2}$$''',
        "demo2_code": r'''heading("Demonstration 2: 0/1 payload knapsack DP against greedy density and fractional LP bound")
sensor_names = ["Multibeam", "CTD-Pro", "MassSpec", "ADCP", "MagArray", "Optode", "BioCam"]
weights_auv = np.array([6, 5, 5, 4, 3, 3, 2], dtype=int)
values_auv = np.array([33.0, 26.5, 26.0, 17.0, 13.5, 12.6, 8.0], dtype=float)
cap_auv = 10

def greedy_density_01(weights: np.ndarray, values: np.ndarray, capacity: int) -> tuple[float, list[int]]:
    order = np.argsort(-(values / weights))
    rem = int(capacity)
    val = 0.0
    picked = []
    for idx in order:
        if int(weights[idx]) <= rem:
            rem -= int(weights[idx])
            val += float(values[idx])
            picked.append(int(idx))
    return val, sorted(picked)

def fractional_knapsack_lp(weights: np.ndarray, values: np.ndarray, capacity: int) -> float:
    order = np.argsort(-(values / weights))
    rem = float(capacity)
    val = 0.0
    for idx in order:
        if rem <= 0.0:
            break
        take_w = min(rem, float(weights[idx]))
        val += take_w * float(values[idx] / weights[idx])
        rem -= take_w
    return val

def bruteforce_01_oracle(weights: np.ndarray, values: np.ndarray, capacity: int) -> float:
    n = weights.size
    best = 0.0
    for mask in range(1 << n):
        bits = np.array([(mask >> k) & 1 for k in range(n)], dtype=int)
        if int(bits @ weights) <= capacity:
            best = max(best, float(bits @ values))
    return best

dp_sol = dynamic_optimality.knapsack_01_dp(weights_auv, values_auv, capacity=cap_auv)
v_grd, idx_grd = greedy_density_01(weights_auv, values_auv, cap_auv)
v_frc = fractional_knapsack_lp(weights_auv, values_auv, cap_auv)
v_bf = bruteforce_01_oracle(weights_auv, values_auv, cap_auv)

assert np.isclose(dp_sol["max_value"], v_bf, atol=1e-12)
assert dp_sol["max_value"] > v_grd + 2.0  # Greedy stranded by picking w=6 item first
assert v_grd <= dp_sol["max_value"] <= v_frc + 1e-12

# Sweep all capacities W = 1..28 and verify V_greedy <= V_01 == V_bruteforce <= V_fractional everywhere:
caps_sweep = np.arange(1, int(np.sum(weights_auv)) + 1)
v_grd_arr = np.array([greedy_density_01(weights_auv, values_auv, int(c))[0] for c in caps_sweep])
v_dp_arr = np.array([dynamic_optimality.knapsack_01_dp(weights_auv, values_auv, int(c))["max_value"] for c in caps_sweep])
v_bf_arr = np.array([bruteforce_01_oracle(weights_auv, values_auv, int(c)) for c in caps_sweep])
v_lp_arr = np.array([fractional_knapsack_lp(weights_auv, values_auv, int(c)) for c in caps_sweep])

assert np.allclose(v_dp_arr, v_bf_arr, atol=1e-12)
assert np.all(v_grd_arr <= v_dp_arr + 1e-12)
assert np.all(v_dp_arr <= v_lp_arr + 1e-12)

print(f"Capacity W = {cap_auv} kg:")
print(f"  Greedy (by v/w)  : {v_grd:5.1f} pts -> {[sensor_names[i] for i in idx_grd]} (mass = {sum(weights_auv[i] for i in idx_grd)} kg)")
print(f"  Exact 0/1 DP     : {dp_sol['max_value']:5.1f} pts -> {[sensor_names[i] for i in dp_sol['selected_indices']]} (mass = {dp_sol['total_weight']} kg)")
print(f"  Fractional LP UB : {v_frc:5.1f} pts (integrality gap = {v_frc - dp_sol['max_value']:.2f} pts)")

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(caps_sweep, v_lp_arr, lw=2.0, ls="--", color="#2E8B57", label=r"Fractional LP upper bound $V_{\mathrm{frac}}(W)$")
ax.plot(caps_sweep, v_dp_arr, marker="o", ms=4.5, lw=2.2, color="#2166AC", label=r"Exact 0/1 knapsack DP $V_{0/1}^*(W)$")
ax.plot(caps_sweep, v_grd_arr, marker="x", ms=5.0, lw=1.6, ls=":", color="#C0392B", label=r"Greedy value-density $V_{\mathrm{greedy}}(W)$")
ax.axvline(cap_auv, color="gray", ls="-.", lw=1.2)
ax.set_xlabel(r"Payload mass budget $W$ [kg]")
ax.set_ylabel("Total scientific value [pts]")
ax.set_title("0/1 knapsack between the greedy value and the fractional bound")
ax.legend(fontsize=8.5)
plt.show()''',
        "post2_sec3_md": r'''**What Demonstration 2 shows.** At $W = 10\ \mathrm{kg}$, `Multibeam` ($w=6\ \mathrm{kg}, v=33$, density $5.50\ \mathrm{pts/kg}$) is taken first by the greedy heuristic. That leaves $4\ \mathrm{kg}$, of which `MagArray` ($3\ \mathrm{kg}$, $v = 13.5$) fits, for $46.5\ \mathrm{pts}$ with $1\ \mathrm{kg}$ unused, whereas `knapsack_01_dp` pairs `CTD-Pro` and `MassSpec` ($5 + 5 = 10\ \mathrm{kg}$) for the optimum, $52.5\ \mathrm{pts}$. The fractional bound is $54.2\ \mathrm{pts}$. Note also that `knapsack_01_dp` runs in $\mathcal{O}(N W)$ **pseudo-polynomial** time: polynomial in the numeric capacity $W$, which is fast whenever $W$ is moderate.

---

## 3. Sequence Alignment & Edit Distance as Optimal Paths on a 2-D Grid DAG

From noisy deep-space telemetry packets to CRISPR off-target DNA screening, comparing two variable-length strings $A = a_1 \dots a_M$ and $B = b_1 \dots b_N$ means finding the highest-scoring alignment (or fewest single-character edits) transforming $A$ into $B$.

Needleman & Wunsch (1970) cast global alignment as a longest-path problem on an $(M+1)\times(N+1)$ grid DAG with match reward $s_{\mathrm{match}}$, mismatch penalty $s_{\mathrm{mis}}$, and linear gap penalty $s_{\mathrm{gap}}$:

$$F(i, j) = \max\!\begin{cases}
F(i-1, j-1) + \sigma(a_i, b_j) & \text{(diagonal: align } a_i \leftrightarrow b_j\text{)}, \\[3pt]
F(i-1, j) + s_{\mathrm{gap}} & \text{(vertical: delete } a_i \leftrightarrow \text{'-'}\text{)}, \\[3pt]
F(i, j-1) + s_{\mathrm{gap}} & \text{(horizontal: insert '-' } \leftrightarrow b_j\text{)},
\end{cases} \tag{3.1}$$

with boundary conditions $F(i, 0) = i\,s_{\mathrm{gap}}$ and $F(0, j) = j\,s_{\mathrm{gap}}$. Setting $(s_{\mathrm{match}}, s_{\mathrm{mis}}, s_{\mathrm{gap}}) = (0, -1, -1)$ turns maximization into minimization of **Wagner–Fischer / Levenshtein edit distance**: $d_{\mathrm{edit}}(A, B) = -F(M, N)$.''',
        "demo3_code": r'''heading("Demonstration 3: Needleman-Wunsch alignment and edit-distance traceback")
seq_tx = "SYNC_HDR_A47F_CRC"
seq_rx = "SYN_HDRA49F_GCRC"

aln = dynamic_optimality.sequence_alignment_dp(
    seq_tx, seq_rx, match_score=2.0, mismatch_penalty=-1.0, gap_penalty=-2.0
)
ed_dist = dynamic_optimality.edit_distance_dp(seq_tx, seq_rx)

al_a, al_b = aln["aligned_a"], aln["aligned_b"]
assert len(al_a) == len(al_b)
assert al_a.replace("-", "") == seq_tx
assert al_b.replace("-", "") == seq_rx

# Verify score decomposition directly from aligned columns:
n_mat = sum(1 for x, y in zip(al_a, al_b) if x == y and x != "-")
n_gap = sum(1 for x, y in zip(al_a, al_b) if x == "-" or y == "-")
n_mis = len(al_a) - n_mat - n_gap
assert np.isclose(aln["score"], 2.0 * n_mat - 1.0 * n_mis - 2.0 * n_gap, atol=1e-12)
assert ed_dist == 4  # Delete 'C', delete '_', substitute '7'->'9', insert 'G'

match_bars = "".join("|" if x == y else (" " if "-" in (x, y) else ".") for x, y in zip(al_a, al_b))
print(f"Transmitted : {al_a}")
print(f"              {match_bars}")
print(f"Received    : {al_b}")
print(f"NW Score    : {aln['score']:.1f} ({n_mat} matches, {n_mis} mismatches, {n_gap} gaps) | Levenshtein Edit Distance = {ed_dist}")

# Reconstruct (i, j) coordinates along the aligned strings to overlay optimal path on dp_matrix:
path_i, path_j = [0], [0]
ci, cj = 0, 0
for x, y in zip(al_a, al_b):
    if x != "-":
        ci += 1
    if y != "-":
        cj += 1
    path_i.append(ci)
    path_j.append(cj)

fig, ax = plt.subplots(figsize=(7.4, 4.5))
im = ax.imshow(aln["dp_matrix"], cmap="viridis", aspect="auto", origin="upper")
ax.plot(path_j, path_i, color="#F2C744", lw=2.5, marker="o", ms=4.5, label="Optimal traceback path")
ax.set_xticks(range(len(seq_rx) + 1))
ax.set_xticklabels(["∅"] + list(seq_rx), fontsize=8)
ax.set_yticks(range(len(seq_tx) + 1))
ax.set_yticklabels(["∅"] + list(seq_tx), fontsize=8)
ax.set_xlabel("Received packet prefix $j$")
ax.set_ylabel("Transmitted packet prefix $i$")
ax.set_title("Needleman-Wunsch table and optimal alignment path")
ax.grid(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.5)
fig.colorbar(im, ax=ax, label="Alignment score $F(i, j)$")
plt.show()''',
        "post3_sec4_md": r'''**What Demonstration 3 shows.** Without alignment, comparing `seq_tx` and `seq_rx` character-by-character at fixed index $k$ makes almost every character after index 3 look corrupted because a single dropped `'C'` shifted the entire frame. Dynamic programming separates **phase/timing slips** (insertions & deletions, horizontal/vertical DAG edges) from **symbol noise** (substitutions, diagonal edges).

---

## 4. Content-Aware 2-D Seam Carving Around High-Gradient Scientific Features

Suppose you want to narrow an $H \times W$ 2-D physical scalar field $\phi(r, c)$ (such as vorticity, temperature, or astronomical intensity) without cropping away boundary structures or squishing localized peaks via uniform interpolation. Avidan & Shamir (*ACM SIGGRAPH*, 2007) defined an **8-connected vertical seam** as one pixel per row $(r, c_r)_{r=0}^{H-1}$ obeying $|c_r - c_{r-1}| \leq 1$, minimizing cumulative gradient energy $E(r, c) = |\partial_x \phi| + |\partial_y \phi|$:

$$M(r, c) = E(r, c) + \min_{c' \in \{c-1,\, c,\, c+1\} \cap [0, W-1]} M(r - 1, c'), \qquad M(0, c) = E(0, c) \tag{4.1}$$

Look at Equation (4.1): it is **shortest-path relaxation on a layered row-by-row DAG** in strictly $\mathcal{O}(HW)$ operations ($3HW$ comparisons). We compute the minimum-energy seam for a field with three localized vortex peaks and then several further seams, each penalised where an earlier one ran.''',
        "demo4_code": r'''heading("Demonstration 4: Avidan-Shamir seam carving around localized vortex cores")
ny_s, nx_s = 44, 68
yy_s, xx_s = np.meshgrid(np.linspace(0.0, 1.0, ny_s), np.linspace(0.0, 1.0, nx_s), indexing="ij")
field_vort = (
    1.25 * np.exp(-((xx_s - 0.25) ** 2 + (yy_s - 0.36) ** 2) / 0.0085)
    + 1.40 * np.exp(-((xx_s - 0.72) ** 2 + (yy_s - 0.64) ** 2) / 0.0095)
    + 0.95 * np.exp(-((xx_s - 0.48) ** 2 + (yy_s - 0.80) ** 2) / 0.0065)
)

def gradient_energy_2d(img: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = 0.5 * (img[:, 2:] - img[:, :-2])
    gx[:, 0] = img[:, 1] - img[:, 0]
    gx[:, -1] = img[:, -1] - img[:, -2]
    gy[1:-1, :] = 0.5 * (img[2:, :] - img[:-2, :])
    gy[0, :] = img[1, :] - img[0, :]
    gy[-1, :] = img[-1, :] - img[-2, :]
    return np.abs(gx) + np.abs(gy) + 1e-4

e_map0 = gradient_energy_2d(field_vort)
seam0 = dynamic_optimality.seam_carving_min_energy(e_map0)
cols0 = seam0["seam_cols"]

# Verify 8-connectivity |c[r] - c[r-1]| <= 1 and exact energy sum:
assert cols0.shape == (ny_s,)
assert np.all(np.abs(np.diff(cols0)) <= 1)
assert np.isclose(seam0["min_total_energy"], float(np.sum(e_map0[np.arange(ny_s), cols0])), atol=1e-12)

# Compare DP seam energy against average straight vertical column energy:
col_energies = np.sum(e_map0, axis=0)
min_straight_col = float(np.min(col_energies))
mean_col_energy = float(np.mean(col_energies))
assert seam0["min_total_energy"] <= min_straight_col + 1e-12
assert seam0["min_total_energy"] < 0.15 * mean_col_energy

# Find 8 distinct low-energy seams sequentially (by adding a soft repulsion along already-plotted seams for visualization):
e_vis = e_map0.copy()
seams_overlay = []
for _ in range(8):
    s_res = dynamic_optimality.seam_carving_min_energy(e_vis)
    seams_overlay.append(s_res["seam_cols"])
    e_vis[np.arange(ny_s), s_res["seam_cols"]] += 5.0

print(f"Optimal 8-connected DP seam energy : {seam0['min_total_energy']:.4f}")
print(f"Best straight vertical column      : {min_straight_col:.4f}")
print(f"Mean column gradient energy        : {mean_col_energy:.4f} ({mean_col_energy / seam0['min_total_energy']:.1f}x higher than DP seam)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.0))
im1 = ax1.imshow(field_vort, cmap="magma", aspect="auto")
for k_idx, s_cols in enumerate(seams_overlay):
    ax1.plot(s_cols, np.arange(ny_s), color="#19D3C5", lw=1.4 if k_idx > 0 else 2.4, alpha=0.85)
ax1.set_title("Field and eight least-energy seams")
ax1.set_xlabel("Column $c$")
ax1.set_ylabel("Row $r$")
ax1.grid(False)
fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

im2 = ax2.imshow(seam0["cumulative_energy_map"], cmap="viridis", aspect="auto")
ax2.plot(cols0, np.arange(ny_s), color="#C0392B", lw=2.4, label="Optimal seam $c^*(r)$")
ax2.set_title(r"Cumulative DP table $M(r, c)$")
ax2.set_xlabel("Column $c$")
ax2.set_ylabel("Row $r$")
ax2.grid(False)
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)
fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''**What Demonstration 4 shows.**
- The best seam has energy 0.0088, the same as the best straight column: calm columns near the edges of this field already avoid all three vortices, and the dynamic program finds one of them. The mean column energy is 207 times higher. Seams that must pass between the vortices appear in the figure once the calm columns are penalised.

---

## Inside the algorithm

The three dynamic programs share one practical point:
- When we need **full path reconstruction** (which items were packed, which characters aligned, which column $c^*(r)$ was carved), we store the $\mathcal{O}(MW)$ or $\mathcal{O}(MN)$ table (or Hirschberg divide-and-conquer split points).
- When we only need the **optimal scalar cost** (such as Levenshtein edit distance $d_{\mathrm{edit}}(A, B)$ across two $50{,}000$-base sequences, where a full $50{,}000^2$ float64 table would demand $20\ \mathrm{GB}$ of RAM), row $i$ depends *only* on row $i - 1$. By swapping strings so $|B| \leq |A|$ and maintaining **two rolling 1-D rows**, memory collapses from $\mathcal{O}(MN)$ to $\mathcal{O}(\min(M, N))$.

We inspect `seam_carving_min_energy` and `knapsack_01_dp`, then implement and verify `space_compressed_edit_distance_2row` from scratch.''',
        "inside_code": r'''heading("Inside the algorithm: Seam carving, 0/1 knapsack and 2-row space-compressed DP")
print(show_source(dynamic_optimality.seam_carving_min_energy))
print(show_source(dynamic_optimality.knapsack_01_dp))

def space_compressed_edit_distance_2row(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance in O(M*N) time and O(min(M, N)) auxiliary space."""
    if len(b) > len(a):
        a, b = b, a
    m, n = len(a), len(b)
    prev = np.arange(n + 1, dtype=int)
    curr = np.zeros(n + 1, dtype=int)
    for i in range(1, m + 1):
        curr[0] = i
        ca = a[i - 1]
        for j in range(1, n + 1):
            cost_sub = 0 if ca == b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,          # deletion
                curr[j - 1] + 1,      # insertion
                prev[j - 1] + cost_sub,
            )
        prev, curr = curr, prev
    return int(prev[n])

test_pairs = [
    ("", ""),
    ("", "TELEMETRY"),
    ("KITTEN", "SITTING"),
    ("INTENTION", "EXECUTION"),
    ("GATTACA_CRISPR_PAM", "GATACA_CRSPR_PAMX"),
    (seq_tx, seq_rx),
    ("A" * 45 + "BCDE", "A" * 42 + "BXDE"),
]
for sa, sb in test_pairs:
    d_2row = space_compressed_edit_distance_2row(sa, sb)
    d_ref = dynamic_optimality.edit_distance_dp(sa, sb)
    assert d_2row == d_ref, f"Mismatch on ({sa!r}, {sb!r}): {d_2row} != {d_ref}"

full_cells = (len(test_pairs[-1][0]) + 1) * (len(test_pairs[-1][1]) + 1)
two_row_cells = 2 * (min(len(test_pairs[-1][0]), len(test_pairs[-1][1])) + 1)
print(f"Verified 2-row edit distance across {len(test_pairs)} benchmark pairs with 0 discrepancies")
print(f"Pair #7 memory footprint: full table = {full_cells} ints vs. 2-row buffer = {two_row_cells} ints ({full_cells / two_row_cells:.1f}x smaller)")''',
        "check_code": r'''heading("Self-check for the exercises")
assert int(call_dp[8, 8]) == count_naive_alignment_calls(8, 8)
assert np.allclose(v_dp_arr, v_bf_arr, atol=1e-12) and np.all(v_grd_arr <= v_dp_arr + 1e-12)
assert ed_dist == 4 and space_compressed_edit_distance_2row(seq_tx, seq_rx) == 4
assert seam0["min_total_energy"] < 0.15 * mean_col_energy
print("All checks passed.")''',
        "ex1_problem": r'''Verify across a 10-sequence noisy DNA/telemetry corpus that `dynamic_optimality.edit_distance_dp` obeys the metric axioms (non-negativity, identity $d(x,y)=0 \iff x=y$, symmetry $d(x,y)=d(y,x)$, and the triangle inequality $d(x,z) \leq d(x,y) + d(y,z)$ across all $1{,}000$ ordered triples—and confirm exact Needleman–Wunsch scaling $F_{\mathrm{NW}}(x, y; 0, -\alpha, -\alpha) = -\alpha\,d_{\mathrm{edit}}(x, y)$.''',
        "ex1_code": r'''heading("Exercise 1: Metric-space axioms of edit distance and Needleman-Wunsch score duality")
corpus = [
    "",
    "A",
    "ACGTACGT",
    "ACGTCGT",
    "ACGGACGT",
    "TACGTACG",
    "ACGTACGA",
    "TTCGATCG",
    "GCGTACGT",
    "ACGT_CGT",
]
n_seq = len(corpus)
dist_mat = np.zeros((n_seq, n_seq), dtype=int)
for i in range(n_seq):
    for j in range(n_seq):
        dist_mat[i, j] = dynamic_optimality.edit_distance_dp(corpus[i], corpus[j])

# 1. Identity of indiscernibles & strict positivity off-diagonal:
assert np.all(np.diag(dist_mat) == 0)
for i in range(n_seq):
    for j in range(n_seq):
        if i != j:
            assert corpus[i] != corpus[j] and dist_mat[i, j] > 0

# 2. Exact symmetry d(x, y) == d(y, x):
assert np.array_equal(dist_mat, dist_mat.T)

# 3. Triangle inequality d(x, z) <= d(x, y) + d(y, z) across all 10^3 = 1,000 triples:
slacks_tri = []
for i in range(n_seq):
    for j in range(n_seq):
        for k in range(n_seq):
            slack = int(dist_mat[i, j] + dist_mat[j, k] - dist_mat[i, k])
            assert slack >= 0, f"Triangle inequality violated at ({i}, {j}, {k})"
            slacks_tri.append(slack)

# 4. Needleman-Wunsch (0, -alpha, -alpha) scaling duality:
for alpha in [0.5, 1.0, 3.7]:
    for i in range(5):
        for j in range(5):
            nw = dynamic_optimality.sequence_alignment_dp(
                corpus[i], corpus[j], match_score=0.0, mismatch_penalty=-alpha, gap_penalty=-alpha
            )
            assert np.isclose(nw["score"], -alpha * dist_mat[i, j], atol=1e-12)

print(f"Verified all 4 metric axioms on {n_seq}x{n_seq} pairwise matrix and {len(slacks_tri)} ordered triples")
print(f"Minimum triangle slack min(d(x,y) + d(y,z) - d(x,z)) = {min(slacks_tri)} (tight equality achieved)")

fig, ax = plt.subplots(figsize=(6.8, 4.3))
im = ax.imshow(dist_mat, cmap="Blues")
ax.set_xticks(range(n_seq))
ax.set_yticks(range(n_seq))
ax.set_xlabel("Sequence index $j$")
ax.set_ylabel("Sequence index $i$")
ax.set_title("Edit distances $d(s_i, s_j)$")
ax.grid(False)
fig.colorbar(im, ax=ax, label="Edit distance [edits]")
plt.show()''',
        "ex1_explain": r'''**Explanation.** Every valid edit script transforming $x \to y$ ($d(x,y)$ operations) followed by an edit script transforming $y \to z$ ($d(y,z)$ operations) composes into a valid transformation $x \to z$ of length $d(x,y) + d(y,z)$; since $d(x,z)$ is the *minimum* over all valid scripts $x \to z$, $d(x,z) \leq d(x,y) + d(y,z)$ holds universally whenever single-character insertion and deletion costs are equal (guaranteeing symmetry as well).''',
        "ex2_problem": r'''Verify all `ValueError` input guards on `knapsack_01_dp` and `seam_carving_min_energy`, then demonstrate quantitatively (a) why sweeping capacity *forward* in 1-D Knapsack DP corrupts 0/1 uniqueness into Unbounded Knapsack item cloning, and (b) why greedy local top-to-bottom seam stepping gets trapped by downstream barriers that global DP easily routes around.''',
        "ex2_code": r'''heading("Exercise 2: Failure-mode audit — forward-sweep knapsack cloning and greedy seam trapping")
# 0. Input guard checks:
caught_guards = 0
for fn, bad_args in [
    (dynamic_optimality.knapsack_01_dp, (np.array([0, 2]), np.array([5.0, 6.0]), 5)),
    (dynamic_optimality.knapsack_01_dp, (np.array([2, 3]), np.array([5.0]), 5)),
    (dynamic_optimality.knapsack_01_dp, (np.array([2, 3]), np.array([5.0, 6.0]), -1)),
    (dynamic_optimality.seam_carving_min_energy, (np.ones((1, 5)),)),
    (dynamic_optimality.seam_carving_min_energy, (np.array([[1.0, -0.5], [2.0, 1.0]]),)),
]:
    try:
        fn(*bad_args)
    except ValueError:
        caught_guards += 1
assert caught_guards == 5

# (a) 1-D Knapsack sweep-direction bug:
w_test = np.array([3, 4, 5], dtype=int)
v_test = np.array([16.0, 15.0, 18.0], dtype=float)  # Item 0 has high density 16/3 = 5.33
cap_t = 10

def knapsack_1d_backward_correct(w: np.ndarray, v: np.ndarray, cap: int) -> float:
    dp = np.zeros(cap + 1, dtype=float)
    for wi, vi in zip(w, v):
        for c in range(cap, int(wi) - 1, -1):  # Reads strictly from previous iteration i-1
            dp[c] = max(dp[c], dp[c - int(wi)] + float(vi))
    return float(dp[cap])

def knapsack_1d_forward_buggy(w: np.ndarray, v: np.ndarray, cap: int) -> float:
    dp = np.zeros(cap + 1, dtype=float)
    for wi, vi in zip(w, v):
        for c in range(int(wi), cap + 1):  # BUG: reads already-updated dp[c - wi] in same row i
            dp[c] = max(dp[c], dp[c - int(wi)] + float(vi))
    return float(dp[cap])

v_ref = dynamic_optimality.knapsack_01_dp(w_test, v_test, cap_t)["max_value"]
v_bwd = knapsack_1d_backward_correct(w_test, v_test, cap_t)
v_fwd_bug = knapsack_1d_forward_buggy(w_test, v_test, cap_t)

assert np.isclose(v_bwd, v_ref, atol=1e-12) and np.isclose(v_ref, 34.0, atol=1e-12)  # w=3+5 -> 16+18 = 34
assert np.isclose(v_fwd_bug, 48.0, atol=1e-12)  # Cloned unique item 0 (w=3, v=16) THREE times: 3*16 = 48

# (b) Greedy myopic seam vs. global Avidan-Shamir DP on a bait-and-barrier energy landscape:
e_trap = np.full((12, 12), 2.0)
e_trap[0, 2] = 0.05                    # Low-energy bait at top column c=2
e_trap[1:6, 2] = 0.10                  # Low-energy funnel leading down column 2...
e_trap[7, 0:6] = 250.0                 # ...straight into an inescapable wide high-energy wall
e_trap[:, 9] = 0.40                    # Safe low-energy corridor on the right (column 9)

def greedy_top_down_seam(e_map: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = e_map.shape
    cols = np.zeros(h, dtype=int)
    cols[0] = int(np.argmin(e_map[0, :]))
    for r in range(1, h):
        c_lo, c_hi = max(0, cols[r - 1] - 1), min(w - 1, cols[r - 1] + 1)
        cols[r] = c_lo + int(np.argmin(e_map[r, c_lo : c_hi + 1]))
    return cols, float(np.sum(e_map[np.arange(h), cols]))

g_cols, g_energy = greedy_top_down_seam(e_trap)
dp_trap = dynamic_optimality.seam_carving_min_energy(e_trap)

assert g_energy > 250.0
assert np.isclose(dp_trap["min_total_energy"], 12 * 0.40, atol=1e-12)

print(f"Knapsack 1-D audit : True 0/1 = {v_ref:.1f} (backward = {v_bwd:.1f}) vs. Forward-sweep bug = {v_fwd_bug:.1f} (cloned item 3x)")
print(f"Seam Carving audit : Global DP energy = {dp_trap['min_total_energy']:.2f} vs. Greedy top-down trap = {g_energy:.2f} ({g_energy / dp_trap['min_total_energy']:.1f}x worse)")''',
        "ex2_explain": r'''**Explanation.** (a) In 1-D Knapsack, `dp[c - w_i]` must hold $V(i-1, c - w_i)$ from the *previous* item row. Sweeping `c` upward overwrites `dp[3] = 16`, then uses that updated `dp[3]` at `c = 6` (`dp[6] = 32`) and `c = 9` (`dp[9] = 48`), turning `0/1` into **Unbounded Knapsack**. (b) Because an 8-connected seam can drift laterally by at most $\pm 1$ column per row, entering the left bait at `(0, 2)` leaves the greedy walker trapped inside columns `0..5` when row `7`'s `250.0` barrier arrives—whereas global DP integrates future row costs before committing at row `0`.''',
        "ex3_problem": r'''Implement `remove_k_vertical_seams(image_2d, k_seams)` using centered finite-difference gradient energy $E = |\partial_x \phi| + |\partial_y \phi|$ and `dynamic_optimality.seam_carving_min_energy` at each step. On a $36 \times 64$ two-plume scalar field with `k_seams = 16`, verify exact output shape `(36, 48)`, exact preservation of both plume maxima, and $>5\times$ better preservation of high-intensity plume mass than right-side cropping.''',
        "ex3_code": r'''heading("Exercise 3: Implement it yourself — iterative multi-seam scientific field retargeting")
def compute_grad_energy(field: np.ndarray) -> np.ndarray:
    """Compute non-negative L1 finite-difference gradient energy |df/dx| + |df/dy|."""
    gx = np.zeros_like(field, dtype=float)
    gy = np.zeros_like(field, dtype=float)
    gx[:, 1:-1] = 0.5 * (field[:, 2:] - field[:, :-2])
    gx[:, 0] = field[:, 1] - field[:, 0]
    gx[:, -1] = field[:, -1] - field[:, -2]
    gy[1:-1, :] = 0.5 * (field[2:, :] - field[:-2, :])
    gy[0, :] = field[1, :] - field[0, :]
    gy[-1, :] = field[-1, :] - field[-2, :]
    return np.abs(gx) + np.abs(gy)

def remove_k_vertical_seams(image_2d: np.ndarray, k_seams: int) -> dict:
    """Iteratively carve k_seams minimum-energy 8-connected vertical seams from a 2-D array."""
    cur = np.asarray(image_2d, dtype=float).copy()
    h, w = cur.shape
    if k_seams < 0 or k_seams >= w - 1:
        raise ValueError("Require 0 <= k_seams <= width - 2.")
    energies = []
    for _ in range(k_seams):
        e_map = compute_grad_energy(cur)
        sol = dynamic_optimality.seam_carving_min_energy(e_map)
        seam = sol["seam_cols"]
        energies.append(sol["min_total_energy"])
        # Remove exactly 1 column per row using a boolean mask:
        keep_mask = np.ones_like(cur, dtype=bool)
        keep_mask[np.arange(h), seam] = False
        cur = cur[keep_mask].reshape(h, cur.shape[1] - 1)
    return {"retargeted": cur, "seam_energies": np.array(energies, dtype=float)}

h0, w0, k_rem = 36, 64, 16
yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h0), np.linspace(0.0, 1.0, w0), indexing="ij")
twin_plumes = (
    2.0 * np.exp(-((xx - 0.24) ** 2 + (yy - 0.45) ** 2) / 0.006)
    + 1.8 * np.exp(-((xx - 0.80) ** 2 + (yy - 0.55) ** 2) / 0.006)
)

res_carve = remove_k_vertical_seams(twin_plumes, k_seams=k_rem)
carved_img = res_carve["retargeted"]
cropped_img = twin_plumes[:, : w0 - k_rem]  # Naive right-border crop slices right through plume #2

assert carved_img.shape == (h0, w0 - k_rem)
# Both peak maxima (2.0 on left half, 1.8 on right half) survive intact in carved_img:
peak_orig_left = float(np.max(twin_plumes[:, : w0 // 2]))
peak_orig_right = float(np.max(twin_plumes[:, w0 // 2 :]))
peak_carv_left = float(np.max(carved_img[:, : (w0 - k_rem) // 2]))
peak_carv_right = float(np.max(carved_img[:, (w0 - k_rem) // 2 :]))
assert np.isclose(peak_carv_left, peak_orig_left, atol=1e-12)
assert np.isclose(peak_carv_right, peak_orig_right, atol=1e-12)

# High-concentration plume mass (phi > 0.25) preserved to >99.5% by seam carving vs. lost by cropping:
high_orig = float(np.sum(twin_plumes[twin_plumes > 0.25]))
loss_carve = abs(high_orig - float(np.sum(carved_img[carved_img > 0.25]))) / high_orig
loss_crop = abs(high_orig - float(np.sum(cropped_img[cropped_img > 0.25]))) / high_orig
assert loss_carve < 0.01 and loss_crop > 0.30

print(f"Original shape {twin_plumes.shape} -> Carved shape {carved_img.shape}")
print(f"Left/Right plume peaks : Original ({peak_orig_left:.3f}, {peak_orig_right:.3f}) -> Carved ({peak_carv_left:.3f}, {peak_carv_right:.3f})")
print(f"Plume core mass loss   : Seam Carving = {100.0 * loss_carve:.3f}% vs. Naive Border Crop = {100.0 * loss_crop:.1f}%")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.8))
ax1.imshow(twin_plumes, cmap="inferno", aspect="auto", vmin=0.0, vmax=2.0)
ax1.set_title(f"Original twin-plume field ({h0}x{w0})")
ax1.set_xlabel("Column $c$")
ax1.set_ylabel("Row $r$")
ax1.grid(False)

ax2.imshow(carved_img, cmap="inferno", aspect="auto", vmin=0.0, vmax=2.0)
ax2.set_title(f"Seam-carved field ({h0}x{w0 - k_rem}, both peaks intact)")
ax2.set_xlabel("Column $c$")
ax2.set_ylabel("Row $r$")
ax2.grid(False)
label_panels(fig)
plt.show()''',
        "ex3_takeaway": r'''**Summary.** Recomputing the gradient energy field after each vertical seam removal prevents multiple seams from collapsing onto neighboring high-gradient shoulders, so the 16 seams remove 25 % of the width from the calm background: the plume core loses 0.000 % of its mass, against 38.8 % for cropping the right-hand border.''',
    },
    {
        "num": r'''07''',
        "slug": r'''07_sequential_decisions_uncertainty_stochastic_bellman_storage''',
        "title": r'''7. Decisions under uncertainty: stochastic dynamic programming for energy storage''',
        "hook": r'''Suppose you operate a grid-scale battery or pumped-hydro reservoir at 17:00: wholesale power sells for $65\ \mathrm{USD/MWh}$ right now, whereas tomorrow evening could either spike to $220\ \mathrm{USD/MWh}$ if cloud cover stalls solar generation or stay moderate if wind inflows surge. Should you discharge now, hold, or charge? Forward greedy rules fail because every MWh discharged today changes the state-of-charge available tomorrow; brute-force scenario trees grow exponentially with horizon $T$. Bellman's (1952) **principle of optimality** (**Mental Move #16, Induct Backward Under Future Uncertainty**) solves the sequential problem backward from $t = T$ to $t = 0$. In this lecture, you will build and audit **Stochastic Bellman DP** (`dynamic_optimality.stochastic_bellman_storage`) across 24-hour duck-curve electricity markets, quantify the **Expected Value of Perfect Information (EVPI)**, uncover why round-trip efficiency $\eta < 1$ creates a wide **no-trade price deadband** ($P_{\mathrm{sell}}/P_{\mathrm{buy}} > 1/\eta^2$), and check the **Banach contraction** of infinite-horizon value iteration numerically.''',
        "objectives": [
            r'''Formulate multi-stage sequential control under exogenous uncertainty via Bellman's backward optimality equation, and expose why certainty-equivalent planning ('Flaw of Averages') misprices physical capacity bounds.''',
            r'''Compute optimal value tables $V_t(\mathrm{SOC})$ and feedback control policies $a^*(t, \mathrm{SOC})$ on 24-hour duck-curve markets using `dynamic_optimality.stochastic_bellman_storage`.''',
            r'''Quantify the Expected Value of Perfect Information ($\mathrm{EVPI} = \mathbb{E}[V_{\mathrm{clairvoyant}}] - V_{\mathrm{Bellman}} \geq 0$) and derive the round-trip efficiency deadband threshold $P_{\mathrm{sell}}/P_{\mathrm{buy}} > 1/\eta^2$.''',
            r'''Verify Banach fixed-point contraction $\|V^{(k+1)} - V^{(k)}\|_\infty \leq \gamma \|V^{(k)} - V^{(k-1)}\|_\infty$ for infinite-horizon discounted MDPs and evaluate closed-loop Bellman policies via Monte Carlo simulation.''',
        ],
        "sec1_md": r'''## 1. Backward Induction Under Uncertainty & The Flaw of Averages

Consider a storage asset with state-of-charge $s_t \in [0, S_{\max}]$, control action $a_t \in [-R_{\max}, +R_{\max}]$ ($a_t > 0$ charges from the grid at cost $P_t a_t$ adding $\eta a_t$ to storage; $a_t < 0$ withdraws $|a_t| \leq s_t$ from storage delivering $\eta |a_t|$ to the grid at revenue $\eta P_t |a_t|$), and random renewable inflow $W_t \sim p(w)$:

$$s_{t+1} = \mathrm{clip}\!\Big(s_t + \Delta s_{\mathrm{ctrl}}(a_t) + W_t,\; 0,\; S_{\max}\Big), \qquad \Delta s_{\mathrm{ctrl}}(a) = \begin{cases} \eta\, a, & a \geq 0, \\ a, & a < 0. \end{cases} \tag{1.1}$$

Why must we induct **backward** from terminal value $V_T(s) = v_{\mathrm{term}}\, s$? At $t = T - 1$, $V_T$ is already known for *every* state $s_T$, so for each $s_{T-1}$ we immediately maximize immediate reward plus expected continuation value:

$$V_t(s) = \max_{a \in \mathcal{A}(s)} \left\{ r_t(s, a) + \sum_{k} p_k\, V_{t+1}\!\Big(\mathrm{clip}\big(s + \Delta s_{\mathrm{ctrl}}(a) + w_k,\; 0,\; S_{\max}\big)\Big) \right\} \tag{1.2}$$

Notice why **Certainty-Equivalent Planning**—replacing random inflow $W_t$ with its mean $\bar{w} = \mathbb{E}[W_t]$—commits the **Flaw of Averages**: because `clip(..., 0, S_max)` and concave continuation values $V_{t+1}(s)$ satisfy **Jensen's Inequality** $\mathbb{E}[V_{t+1}(s + W)] \leq V_{t+1}(s + \mathbb{E}[W])$, deterministic mean-inflow planning ignores spillage risk at $S_{\max}$ and systematically overestimates value.''',
        "demo1_code": r'''heading("Demonstration 1: Stochastic backward induction against brute-force policy tree and flaw of averages")
mm16 = [m for m in constants_benchmarks.MENTAL_MOVES_DB if m["id"] == 16][0]
print(f"Mental Move #{mm16['id']} ({mm16['name']}): {mm16['invariant']}")

# 1. Exact verification on a 2-stage micro-benchmark against exhaustive contingent policy enumeration:
prices_2 = np.array([30.0, 95.0])
inf_scen = np.array([0.0, 20.0])       # Dry (0 MWh) vs. Stormy wind burst (+20 MWh), 50/50
inf_prob = np.array([0.5, 0.5])

sol_2 = dynamic_optimality.stochastic_bellman_storage(
    prices_2, inf_scen, inf_prob, n_soc_states=21, max_capacity=40.0, max_rate=20.0, efficiency=0.90
)

# Exhaustively enumerate all feasible (a0, a1_if_dry, a1_if_wet) policies from s0 = 20 MWh on the discrete action grid:
acts_2 = np.linspace(-20.0, 20.0, 11)
s0_test = 20.0
idx_s0 = int(np.argmin(np.abs(sol_2["soc_grid"] - s0_test)))

def immediate_step(s: float, a: float, price: float, w: float, cap: float = 40.0, eta: float = 0.90) -> tuple[float, float]:
    if a >= 0.0:
        rew = -price * a
        s_next = min(cap, max(0.0, s + eta * a + w))
    else:
        rew = price * eta * (-a)
        s_next = min(cap, max(0.0, s + a + w))
    return rew, s_next

best_brute = -np.inf
for a0 in acts_2:
    if -a0 > s0_test + 1e-12:
        continue
    r0_d, s1_d = immediate_step(s0_test, float(a0), prices_2[0], inf_scen[0])
    r0_w, s1_w = immediate_step(s0_test, float(a0), prices_2[0], inf_scen[1])
    best_d = max(immediate_step(s1_d, float(a1), prices_2[1], 0.0)[0] for a1 in acts_2 if -a1 <= s1_d + 1e-12)
    best_w = max(immediate_step(s1_w, float(a1), prices_2[1], 0.0)[0] for a1 in acts_2 if -a1 <= s1_w + 1e-12)
    best_brute = max(best_brute, 0.5 * (r0_d + best_d) + 0.5 * (r0_w + best_w))

assert np.isclose(sol_2["value_table"][0, idx_s0], best_brute, atol=1e-10)

# 2. Demonstrate Jensen's Flaw of Averages near full capacity across 6 stages:
prices_6 = np.array([25.0, 30.0, 28.0, 40.0, 110.0, 130.0])
w_scen_6 = np.array([0.0, 35.0])
w_prob_6 = np.array([0.5, 0.5])
w_mean_6 = np.array([float(w_scen_6 @ w_prob_6)])  # Mean inflow = 17.5 MWh

sol_stoch = dynamic_optimality.stochastic_bellman_storage(
    prices_6, w_scen_6, w_prob_6, n_soc_states=41, max_capacity=100.0, max_rate=25.0, efficiency=0.92
)
sol_mean_ce = dynamic_optimality.stochastic_bellman_storage(
    prices_6, w_mean_6, np.array([1.0]), n_soc_states=41, max_capacity=100.0, max_rate=25.0, efficiency=0.92
)

# By Jensen's inequality on concave V_t(s), E[V] <= V(E[w]) everywhere:
gap_jensen = sol_mean_ce["value_table"][0, :] - sol_stoch["value_table"][0, :]
assert np.all(gap_jensen >= -1e-9) and float(np.max(gap_jensen)) > 400.0

print(f"2-Stage s0=20 MWh: Bellman DP = ${sol_2['value_table'][0, idx_s0]:.2f} vs. Exhaustive Policy Tree = ${best_brute:.2f}")
print(f"6-Stage Flaw of Averages max overestimation max_s [V_CE(s) - V_Bellman(s)] = +${np.max(gap_jensen):.2f} (spillage blindness)")

fig, ax = plt.subplots(figsize=(7.4, 4.0))
ax.plot(sol_stoch["soc_grid"], sol_mean_ce["value_table"][0, :], lw=2.1, ls="--", color="#C0392B", label=r"Certainty-equivalent $V_0^{\mathrm{CE}}(s)$ using $\mathbb{E}[W]$ (overoptimistic)")
ax.plot(sol_stoch["soc_grid"], sol_stoch["value_table"][0, :], lw=2.3, color="#2166AC", label=r"Exact stochastic Bellman $V_0^*(s)$")
ax.fill_between(sol_stoch["soc_grid"], sol_stoch["value_table"][0, :], sol_mean_ce["value_table"][0, :], color="#C0392B", alpha=0.14, label="Flaw-of-averages spillage illusion")
ax.set_xlabel("Initial state of charge $s_0$ [MWh]")
ax.set_ylabel("Expected 6-stage profit [USD]")
ax.set_title("Stochastic value against the certainty-equivalent plan")
ax.legend(fontsize=8.3)
plt.show()''',
        "post1_sec2_md": r'''**What Demonstration 1 shows.** At high initial state-of-charge ($s_0 \approx 75\ \mathrm{MWh}$), a deterministic planner using average inflow $\bar{w} = 17.5\ \mathrm{MWh}$ assumes all $17.5\ \mathrm{MWh}$ fits inside the $100\ \mathrm{MWh}$ tank ($75 + 17.5 = 92.5 \leq 100$). In reality, half the time $W_t = 35\ \mathrm{MWh}$ spills $10\ \mathrm{MWh}$ over the $100\ \mathrm{MWh}$ dam crest while the other half delivers $0\ \mathrm{MWh}$. Over the six stages the certainty-equivalent value exceeds the stochastic Bellman value by up to $1{,}123$ USD (the largest difference over the initial states). The stochastic policy accounts for the spillage by discharging earlier to make room.

---

## 2. 24-Hour Duck-Curve Optimal Dispatch & Feedback Policy Maps

Modern solar-heavy power grids exhibit the **duck curve**: cheap midday wholesale prices (10:00–15:00) when rooftop PV floods the grid, a small morning shoulder (07:00–08:00), and a steep evening scarcity peak (18:00–21:00) as the sun sets just when residential load peaks. Notice what `dynamic_optimality.stochastic_bellman_storage` produces: not a single brittle open-loop schedule, but a complete **state-feedback policy lookup table** $a^*(t, \mathrm{SOC})$ for every hour $t \in \{0,\dots,23\}$ and every storage level.''',
        "demo2_code": r'''heading("Demonstration 2: 24-hour duck-curve Bellman value and optimal policy map")
hours_24 = np.arange(24)
duck_prices = np.array([
    28.0, 24.0, 22.0, 21.0, 24.0, 34.0, 48.0, 54.0,   # 00..07 (overnight + morning shoulder)
    38.0, 22.0, 14.0, 10.0,  9.0, 11.0, 15.0, 26.0,   # 08..15 (deep solar midday belly)
    52.0, 96.0, 145.0, 162.0, 138.0, 92.0, 54.0, 36.0 # 16..23 (steep evening scarcity ramp)
], dtype=float)
w_duck_scen = np.array([0.0, 3.0, 9.0], dtype=float)
w_duck_prob = np.array([0.35, 0.45, 0.20], dtype=float)

duck_sol = dynamic_optimality.stochastic_bellman_storage(
    duck_prices,
    w_duck_scen,
    w_duck_prob,
    n_soc_states=41,
    max_capacity=100.0,
    max_rate=25.0,
    efficiency=0.92,
    terminal_value_per_unit=25.0,
)
soc_g = duck_sol["soc_grid"]
act_map = duck_sol["optimal_action_table"]  # shape (24, 41)

# Verify physically sensible optimal actions:
# At midday solar trough (t=12, price=$9/MWh) and low SOC (s=10 MWh), optimal policy charges at max rate +25 MW
assert np.isclose(act_map[12, 4], +25.0, atol=1e-12)
# At evening scarcity peak (t=19, price=$162/MWh) and high SOC (s=80 MWh), optimal policy discharges at max rate -25 MW
assert np.isclose(act_map[19, 32], -25.0, atol=1e-12)
assert duck_sol["expected_optimal_profit_from_zero"] > 6000.0

print(f"Expected 24h optimal profit from s0 =  0 MWh : ${duck_sol['expected_optimal_profit_from_zero']:,.2f}")
print(f"Expected 24h optimal profit from s0 = 50 MWh : ${duck_sol['value_table'][0, 20]:,.2f}")
print(f"Midday trough action a*(t=12h, SOC=10 MWh)   : {act_map[12, 4]:+.1f} MW (charge hard at $9/MWh)")
print(f"Evening peak action  a*(t=19h, SOC=80 MWh)   : {act_map[19, 32]:+.1f} MW (discharge hard at $162/MWh)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
ax1.step(hours_24, duck_prices, where="mid", lw=2.3, color="#C0392B")
ax1.fill_between(hours_24, 0.0, duck_prices, step="mid", color="#C0392B", alpha=0.12)
ax1.set_xlabel("Hour of day $t$ [h]")
ax1.set_ylabel("Wholesale price $P_t$ [USD/MWh]")
ax1.set_title("24-hour duck-curve price profile")

im = ax2.imshow(
    act_map.T,
    origin="lower",
    aspect="auto",
    extent=[-0.5, 23.5, 0.0, 100.0],
    cmap="RdBu",
    vmin=-25.0,
    vmax=25.0,
)
ax2.set_xlabel("Hour of day $t$ [h]")
ax2.set_ylabel("State of charge $\\mathrm{SOC}$ [MWh]")
ax2.set_title(r"Optimal feedback policy $a^*(t, \mathrm{SOC})$ [MW]")
ax2.grid(False)
fig.colorbar(im, ax=ax2, label="Action (+charge / -discharge) [MW]")
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''**What Demonstration 2 shows.** In the map of $a^*(t, \mathrm{SOC})$, blue zones ($+25\ \mathrm{MW}$) absorb cheap $9\text{–}15\ \mathrm{USD/MWh}$ midday solar energy (while tapering off near $\mathrm{SOC} \to 100\ \mathrm{MWh}$ to leave headroom for random renewable inflows), white zones ($0\ \mathrm{MW}$) hold energy through the moderate hours, and deep red zones ($-25\ \mathrm{MW}$) discharge into the $145\text{–}162\ \mathrm{USD/MWh}$ evening peak.

---

## 3. Expected Value of Perfect Information (EVPI)

How much would an ideal **clairvoyant weather oracle**—predicting every hour's exact inflow $w_0, w_1, \dots, w_{T-1}$ in advance—be worth in dollars per day? Let $V_{\mathrm{clair}}(w_{0:T-1})$ denote optimal hindsight DP profit for a specific realized weather sequence $w_{0:T-1}$, and let $V_{\mathrm{Bellman}}$ denote expected profit under non-anticipative Stochastic Bellman control. For any myopic heuristic $V_{\mathrm{myopic}}$:

$$\mathbb{E}[V_{\mathrm{myopic}}] \;\leq\; V_{\mathrm{Bellman}} \;\leq\; \mathbb{E}[V_{\mathrm{clairvoyant}}], \qquad \mathrm{EVPI} \equiv \mathbb{E}[V_{\mathrm{clairvoyant}}] - V_{\mathrm{Bellman}} \geq 0 \tag{3.1}$$

$\mathrm{EVPI}$ places a **hard economic ceiling** on how much you should ever pay for better weather-forecasting sensors or ML models.''',
        "demo3_code": r'''heading("Demonstration 3: Clairvoyant hindsight oracle against stochastic Bellman against myopic heuristic (EVPI)")
def solve_hindsight_trajectory_dp(
    prices: np.ndarray,
    realized_inflows: np.ndarray,
    soc_grid: np.ndarray,
    max_rate: float = 25.0,
    efficiency: float = 0.92,
    terminal_val: float = 25.0,
) -> float:
    """Exact deterministic backward DP when realized time-varying inflows w[0..T-1] are known in advance."""
    t_hor = prices.size
    cap = float(soc_grid[-1])
    actions = np.linspace(-max_rate, max_rate, 11)
    v_next = terminal_val * soc_grid
    for t in range(t_hor - 1, -1, -1):
        p_t = float(prices[t])
        w_t = float(realized_inflows[t])
        v_cur = np.empty_like(soc_grid)
        for si, s_c in enumerate(soc_grid):
            best_q = -np.inf
            for a in actions:
                if a >= 0.0:
                    rew = -p_t * a
                    s_nx = min(cap, max(0.0, s_c + efficiency * a + w_t))
                else:
                    if -a > s_c + 1e-12:
                        continue
                    rew = p_t * efficiency * (-a)
                    s_nx = min(cap, max(0.0, s_c + a + w_t))
                q_val = rew + float(np.interp(s_nx, soc_grid, v_next))
                if q_val > best_q:
                    best_q = q_val
            v_cur[si] = best_q
        v_next = v_cur
    return float(v_next[0])

# Sanity check: constant inflow trajectory matches stochastic_bellman_storage(probs=[1.0]) to machine precision
chk_const = dynamic_optimality.stochastic_bellman_storage(
    duck_prices, np.array([3.0]), np.array([1.0]), n_soc_states=41, max_capacity=100.0, max_rate=25.0, efficiency=0.92, terminal_value_per_unit=25.0
)
assert np.isclose(solve_hindsight_trajectory_dp(duck_prices, np.full(24, 3.0), soc_g), chk_const["expected_optimal_profit_from_zero"], atol=1e-12)

# Monte Carlo evaluation across 250 random 24-hour weather trajectories from s0 = 0 MWh
# Use an integer-aligned dispatch testbed (n_soc_states=101, efficiency=0.80, w in {0, 5, 10}) so discrete actions
# a in {-25,-20,...,+25} map every state transition s + ds + w onto exact grid integers with zero interpolation drift
w_ev_scen = np.array([0.0, 5.0, 10.0], dtype=float)
w_ev_prob = np.array([0.35, 0.45, 0.20], dtype=float)
ev_sol = dynamic_optimality.stochastic_bellman_storage(
    duck_prices,
    w_ev_scen,
    w_ev_prob,
    n_soc_states=101,
    max_capacity=100.0,
    max_rate=25.0,
    efficiency=0.80,
    terminal_value_per_unit=25.0,
)
soc_101 = ev_sol["soc_grid"]
act_101 = ev_sol["optimal_action_table"]

rng_ev = np.random.default_rng(7)
n_mc = 250
w_draws = rng_ev.choice(w_ev_scen, size=(n_mc, 24), p=w_ev_prob)

v_clair_mc = np.zeros(n_mc)
v_bell_mc = np.zeros(n_mc)
v_myop_mc = np.zeros(n_mc)
p_med = float(np.median(duck_prices))

for m in range(n_mc):
    w_seq = w_draws[m]
    v_clair_mc[m] = solve_hindsight_trajectory_dp(duck_prices, w_seq, soc_101, max_rate=25.0, efficiency=0.80, terminal_val=25.0)

    # Exact closed-loop Stochastic Bellman rollout on integer SOC grid:
    s_b = 0
    prof_b = 0.0
    for t in range(24):
        a_b = float(act_101[t, s_b])
        if a_b >= 0.0:
            prof_b -= duck_prices[t] * a_b
            s_b = min(100, s_b + int(round(0.80 * a_b + w_seq[t])))
        else:
            prof_b += duck_prices[t] * 0.80 * (-a_b)
            s_b = min(100, max(0, s_b + int(round(a_b + w_seq[t]))))
    v_bell_mc[m] = prof_b + 25.0 * s_b

    # Naive myopic rule using the same discrete 5-MW action increments:
    s_m = 0
    prof_m = 0.0
    for t in range(24):
        a_m = 25.0 if duck_prices[t] < 0.75 * p_med else (-float(min(s_m - (s_m % 5), 25)) if duck_prices[t] > 1.05 * p_med else 0.0)
        if a_m >= 0.0:
            prof_m -= duck_prices[t] * a_m
            s_m = min(100, s_m + int(round(0.80 * a_m + w_seq[t])))
        else:
            prof_m += duck_prices[t] * 0.80 * (-a_m)
            s_m = min(100, max(0, s_m + int(round(a_m + w_seq[t]))))
    v_myop_mc[m] = prof_m + 25.0 * s_m

mean_myop = float(np.mean(v_myop_mc))
mean_bell = float(np.mean(v_bell_mc))
mean_clair = float(np.mean(v_clair_mc))
evpi_dollars = mean_clair - mean_bell

# On every single trajectory, hindsight clairvoyance >= any feasible policy, so EVPI >= 0:
assert np.all(v_clair_mc >= v_bell_mc - 1e-9)
assert mean_myop < mean_bell <= mean_clair
assert evpi_dollars > 0.0

print(f"Myopic Price-Rule Mean Profit     : ${mean_myop:,.2f} / day")
print(f"Stochastic Bellman Mean Profit    : ${mean_bell:,.2f} / day (Theoretical DP = ${ev_sol['expected_optimal_profit_from_zero']:,.2f})")
print(f"Clairvoyant Hindsight Mean Profit : ${mean_clair:,.2f} / day")
print(f"Expected Value of Perfect Info    : EVPI = ${evpi_dollars:,.2f} / day ({100.0 * evpi_dollars / mean_bell:.2f}% forecast ceiling)")

fig, ax = plt.subplots(figsize=(7.2, 4.0))
labels_p = ["Myopic threshold", "Stochastic Bellman", "Clairvoyant oracle"]
means_p = [mean_myop, mean_bell, mean_clair]
bars = ax.bar(labels_p, means_p, color=["#C0392B", "#2166AC", "#2E8B57"], width=0.52)
ax.set_ylabel("Expected daily profit [USD/day]")
ax.set_title(f"Three policies; EVPI = {evpi_dollars:.1f} USD/day over {n_mc} weather realizations")
ax.set_ylim(0.0, 1.15 * mean_clair)
for b_rect, v_num in zip(bars, means_p):
    ax.text(b_rect.get_x() + 0.5 * b_rect.get_width(), v_num + 120.0, f"{v_num:,.0f}", ha="center", fontsize=9)
plt.show()''',
        "post3_sec4_md": r'''**What Demonstration 3 shows.** Stochastic Bellman earns 98.4 % of the clairvoyant profit ($13{,}208$ USD against $13{,}429$ USD per day) without knowing the future inflows, and $2{,}076$ USD per day more than the myopic rule. $\mathrm{EVPI} = 220$ USD per day is the most that a perfect inflow forecast could be worth in this model.

---

## 4. Round-Trip Efficiency $\eta$ & the No-Trade Deadband

Why do lower-efficiency storage technologies (such as hydrogen power-to-gas-to-power, here assumed to have one-way $\eta = 0.65$ and round-trip $\eta_{\mathrm{RT}} = \eta^2 \approx 0.42$) sit idle during moderate price swings where Li-ion batteries (assumed $\eta = 0.94$, $\eta_{\mathrm{RT}} \approx 0.88$) cycle actively?

Trace $1\ \mathrm{MWh}$ bought from the grid at $P_{\mathrm{buy}}$: charging stores $\eta\ \mathrm{MWh}$ inside the reservoir, and discharging delivers $\eta \cdot (\eta\ \mathrm{MWh}) = \eta^2\ \mathrm{MWh}$ back to the grid at $P_{\mathrm{sell}}$. Net profit per MWh bought is $\eta^2 P_{\mathrm{sell}} - P_{\mathrm{buy}}$, which is strictly positive **if and only if**:

$$\frac{P_{\mathrm{sell}}}{P_{\mathrm{buy}}} > \frac{1}{\eta^2} = \frac{1}{\eta_{\mathrm{RT}}} \tag{4.1}$$

Whenever price ratios fall inside $[1,\; 1/\eta^2]$, thermodynamic conversion losses exceed arbitrage revenue, so the optimal action is to do nothing ($a^* = 0$) over a wide band of prices.''',
        "demo4_code": r'''heading("Demonstration 4: One-way efficiency sweep — profit erosion and deadband widening")
eta_grid = np.linspace(0.60, 1.00, 17)
profits_eta = np.zeros_like(eta_grid)
idle_frac_eta = np.zeros_like(eta_grid)

for idx, eta_v in enumerate(eta_grid):
    s_eta = dynamic_optimality.stochastic_bellman_storage(
        duck_prices,
        w_duck_scen,
        w_duck_prob,
        n_soc_states=41,
        max_capacity=100.0,
        max_rate=25.0,
        efficiency=float(eta_v),
        terminal_value_per_unit=25.0,
    )
    profits_eta[idx] = s_eta["expected_optimal_profit_from_zero"]
    # Fraction of (t, SOC > 0) policy cells choosing strict hold a* == 0:
    sub_act = s_eta["optimal_action_table"][:, 1:-1]
    idle_frac_eta[idx] = float(np.mean(np.isclose(sub_act, 0.0, atol=1e-12)))

assert np.all(np.diff(profits_eta) > 0.0)       # Higher efficiency strictly increases value
assert idle_frac_eta[0] > idle_frac_eta[-1]     # Lower efficiency widens the hold deadband

print(f"eta = 0.60 (RT = 36%, P_sell/P_buy > {1.0/0.60**2:.2f}x): Profit = ${profits_eta[0]:,.1f}, Idle policy cells = {100.0 * idle_frac_eta[0]:.1f}%")
print(f"eta = 0.90 (RT = 81%, P_sell/P_buy > {1.0/0.90**2:.2f}x): Profit = ${profits_eta[12]:,.1f}, Idle policy cells = {100.0 * idle_frac_eta[12]:.1f}%")
print(f"eta = 1.00 (RT =100%, P_sell/P_buy > {1.0/1.00**2:.2f}x): Profit = ${profits_eta[-1]:,.1f}, Idle policy cells = {100.0 * idle_frac_eta[-1]:.1f}%")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.9))
ax1.plot(eta_grid ** 2, profits_eta, marker="o", lw=2.2, color="#2166AC")
ax1.set_xlabel(r"Round-trip efficiency $\eta_{\mathrm{RT}} = \eta^2$")
ax1.set_ylabel("Expected daily profit [USD/day]")
ax1.set_title("Value sensitivity to round-trip efficiency")

ax2.plot(eta_grid ** 2, 100.0 * idle_frac_eta, marker="s", lw=2.2, color="#E08214")
ax2.set_xlabel(r"Round-trip efficiency $\eta_{\mathrm{RT}} = \eta^2$")
ax2.set_ylabel("Hold / deadband cells $a^* = 0$ [%]")
ax2.set_title("Share of hold actions")
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

What if a system operates continuously over an **infinite horizon** ($t = 0, 1, 2, \dots$) with discount factor $\gamma \in (0, 1)$, transition tensor $P(s' \mid s, a)$, and reward matrix $R(s, a)$? Define the **Bellman Optimality Operator** $\mathcal{T}$:

$$(\mathcal{T}V)(s) = \max_{a} \left\{ R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V(s') \right\} \tag{5.1}$$

Because $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$ and $\sum_{s'} P(s' \mid s, a) = 1$, $\mathcal{T}$ is a **$\gamma$-contraction in the supremum norm $\|\cdot\|_\infty$**:

$$\|\mathcal{T}u - \mathcal{T}v\|_\infty \;\leq\; \gamma\, \|u - v\|_\infty \quad \implies \quad \|V^{(k+1)} - V^{(k)}\|_\infty \;\leq\; \gamma\, \|V^{(k)} - V^{(k-1)}\|_\infty \tag{5.2}$$

By the **Banach Fixed-Point Theorem**, iterating $V^{(k+1)} = \mathcal{T}V^{(k)}$ from *any* initial vector $V^{(0)}$ converges geometrically to a **unique** global fixed point $V^* = \mathcal{T}V^*$. We inspect `stochastic_bellman_storage` and verify Banach contraction numerically.''',
        "inside_code": r'''heading("Inside the algorithm: stochastic_bellman_storage and infinite-horizon Banach contraction")
print(show_source(dynamic_optimality.stochastic_bellman_storage))

def infinite_horizon_bellman_value_iteration(
    P_trans: np.ndarray,
    R_mat: np.ndarray,
    gamma: float = 0.92,
    tol: float = 1e-12,
    max_iter: int = 500,
) -> dict:
    """Solve V* = T(V*) via Bellman Value Iteration and record step-by-step sup-norm deltas."""
    n_states, n_actions, _ = P_trans.shape
    v = np.zeros(n_states, dtype=float)
    deltas = []
    for _ in range(max_iter):
        # Q[s, a] = R[s, a] + gamma * sum_{s'} P[s, a, s'] * v[s']
        q_mat = R_mat + gamma * (P_trans @ v)
        v_next = np.max(q_mat, axis=1)
        diff = float(np.max(np.abs(v_next - v)))
        deltas.append(diff)
        v = v_next
        if diff < tol:
            break
    q_final = R_mat + gamma * (P_trans @ v)
    pi_star = np.argmax(q_final, axis=1)
    bellman_res = float(np.max(np.abs( np.max(q_final, axis=1) - v )))
    return {"V_star": v, "policy": pi_star, "deltas": np.array(deltas), "bellman_residual": bellman_res}

# Construct a 6-state, 3-action stationary microgrid MDP (SOC levels x regime states):
rng_mdp = np.random.default_rng(19)
n_s, n_a = 6, 3
raw_p = rng_mdp.uniform(0.05, 1.0, size=(n_s, n_a, n_s))
P_mdp = raw_p / np.sum(raw_p, axis=2, keepdims=True)
R_mdp = np.array([
    [10.0,  2.0, -8.0],
    [14.0,  6.0, -5.0],
    [18.0, 12.0, -2.0],
    [22.0, 19.0,  8.0],
    [20.0, 26.0, 17.0],
    [15.0, 29.0, 31.0],
], dtype=float)
gamma_test = 0.92

vi_res = infinite_horizon_bellman_value_iteration(P_mdp, R_mdp, gamma=gamma_test, tol=1e-11)
d_seq = vi_res["deltas"]
# Measure contraction ratios well above float64 ulp rounding floor (~1e-3):
above_ulp = d_seq[:-1] > 1e-3
ratios = d_seq[1:][above_ulp] / d_seq[:-1][above_ulp]

# 1. Verify strict Banach contraction factor ||V^{(k+1)} - V^{(k)}||_inf <= gamma * ||V^{(k)} - V^{(k-1)}||_inf
assert np.all(ratios <= gamma_test + 1e-7)
assert vi_res["bellman_residual"] < 1e-11

# 2. Verify exact agreement with linear-system policy evaluation (I - gamma P^{pi*}) V = r^{pi*}:
pi_opt = vi_res["policy"]
P_pi = P_mdp[np.arange(n_s), pi_opt, :]
r_pi = R_mdp[np.arange(n_s), pi_opt]
v_exact_lin = np.linalg.solve(np.eye(n_s) - gamma_test * P_pi, r_pi)
assert np.allclose(vi_res["V_star"], v_exact_lin, atol=1e-11)

print(f"Converged in {len(d_seq)} iterations | Final Bellman residual ||TV* - V*||_inf = {vi_res['bellman_residual']:.3e}")
print(f"Max empirical contraction ratio max_k (d_{{k+1}} / d_k) = {np.max(ratios):.6f} <= gamma = {gamma_test:.6f}")

fig, ax = plt.subplots(figsize=(7.2, 3.9))
k_idx = np.arange(len(d_seq))
ax.semilogy(k_idx, d_seq, marker="o", ms=3.5, lw=2.0, color="#2166AC", label=r"Actual $\|V^{(k+1)} - V^{(k)}\|_\infty$")
ax.semilogy(k_idx, d_seq[0] * (gamma_test ** k_idx), lw=1.8, ls="--", color="#C0392B", label=r"Banach bound $\|V^{(1)} - V^{(0)}\|_\infty \cdot \gamma^k$")
ax.set_xlabel("Value iteration step $k$")
ax.set_ylabel(r"Sup-norm step change $\| \Delta V^{(k)} \|_\infty$")
ax.set_title(r"Value iteration contracts by $\gamma = 0.92$ per step")
ax.legend(fontsize=8.5)
plt.show()''',
        "check_code": r'''heading("Self-check for the exercises")
assert np.isclose(sol_2["value_table"][0, idx_s0], best_brute, atol=1e-10)
assert mean_myop < mean_bell <= mean_clair and evpi_dollars > 0.0
assert np.all(ratios <= gamma_test + 1e-7) and np.allclose(vi_res["V_star"], v_exact_lin, atol=1e-11)
print("All checks passed.")''',
        "ex1_problem": r'''Verify numerically that (a) $V_0(s)$ on an evening peak stochastic dispatch horizon is monotonically non-decreasing ($\Delta V_0 \geq 0$) and concave ($\Delta^2 V_0 \leq 0$) across `soc_grid`, and (b) on a 2-period pure arbitrage test ($P_0 = 40\ \mathrm{USD/MWh}$, $\eta = 0.80 \implies P^* = P_0 / \eta^2 = 62.5\ \mathrm{USD/MWh}$), `stochastic_bellman_storage` holds ($a_0^*(0) = 0$) for every $P_1 < 62.5$ and charges at full rate ($a_0^*(0) = +25\ \mathrm{MW}$) for every $P_1 > 62.5$.''',
        "ex1_code": r'''heading("Exercise 1: Monotonicity and concavity of V_0(s) and exact 1/eta^2 arbitrage threshold")
p_day = np.array([150.0, 125.0, 95.0, 65.0, 40.0, 28.0])
sol_v = dynamic_optimality.stochastic_bellman_storage(
    p_day,
    inflow_scenarios=np.array([0.0, 5.0, 10.0]),
    inflow_probs=np.array([0.3, 0.5, 0.2]),
    n_soc_states=21,
    max_capacity=100.0,
    max_rate=25.0,
    efficiency=0.90,
    terminal_value_per_unit=20.0,
)
v0 = sol_v["value_table"][0, :]
s_grid = sol_v["soc_grid"]
dv1 = np.diff(v0)
dv2 = np.diff(v0, n=2)

# 1. Verify monotonicity (dV/ds >= 0) and concavity (d^2V/ds^2 <= 0 on action-aligned 5 MWh grid):
assert np.all(dv1 >= -1e-10)
assert np.all(dv2 <= 1e-9)

# 2. Verify exact round-trip arbitrage threshold P_sell / P_buy > 1 / eta^2:
p_buy = 40.0
eta_arb = 0.80
p_crit = p_buy / (eta_arb ** 2)  # 40.0 / 0.64 = 62.50 $/MWh exact
p1_scan = np.linspace(45.0, 80.0, 36)
p1_scan = p1_scan[~np.isclose(p1_scan, p_crit)]  # Test strictly below and strictly above 62.5

a0_actions = []
v0_profits = []
for p_sell in p1_scan:
    s_arb = dynamic_optimality.stochastic_bellman_storage(
        np.array([p_buy, float(p_sell)]),
        inflow_scenarios=np.array([0.0]),
        inflow_probs=np.array([1.0]),
        n_soc_states=21,
        max_capacity=100.0,
        max_rate=25.0,
        efficiency=eta_arb,
        terminal_value_per_unit=0.0,
    )
    a0_actions.append(s_arb["optimal_action_table"][0, 0])
    v0_profits.append(s_arb["expected_optimal_profit_from_zero"])

a0_actions = np.array(a0_actions)
v0_profits = np.array(v0_profits)
below = p1_scan < p_crit
above = p1_scan > p_crit
assert np.allclose(a0_actions[below], 0.0, atol=1e-12)
assert np.allclose(v0_actions := v0_profits[below], 0.0, atol=1e-12)
assert np.allclose(a0_actions[above], 25.0, atol=1e-12)
assert np.allclose(v0_profits[above], 25.0 * (eta_arb ** 2 * p1_scan[above] - p_buy), atol=1e-10)

print(f"V0(s) monotonicity min(dV) = {np.min(dv1):+.2f} >= 0 | concavity max(d^2V) = {np.max(dv2):+.3e} <= 0")
print(f"Exact arbitrage threshold P* = P_buy / eta^2 = {p_crit:.2f} USD/MWh verified across all {len(p1_scan)} prices")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
ax1.plot(s_grid[:-1], dv1 / (s_grid[1] - s_grid[0]), marker="o", ms=3.5, lw=2.0, color="#2166AC")
ax1.set_xlabel("State of charge $s$ [MWh]")
ax1.set_ylabel(r"Marginal value $\Delta V_0 / \Delta s$ [USD/MWh]")
ax1.set_title("Marginal value of stored energy")

ax2.step(p1_scan, a0_actions, where="mid", lw=2.2, color="#C0392B", label=r"Optimal charge $a_0^*(0)$ [MW]")
ax2.axvline(p_crit, color="#2E8B57", ls="--", lw=1.8, label=rf"Threshold $P_0/\eta^2 = {p_crit:.1f}$ USD/MWh")
ax2.set_xlabel(r"Period-1 selling price $P_{\mathrm{sell}}$ [USD/MWh]")
ax2.set_ylabel("Optimal period-0 action [MW]")
ax2.set_title(r"Charging starts at $P_{\mathrm{sell}} = P_{\mathrm{buy}}/\eta^2$")
ax2.legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex1_explain": r'''**Explanation.** Each additional MWh of initial charge can only be sold during progressively *less* lucrative hours once the highest-price peak discharge slots ($R_{\max}$) are saturated, making marginal storage value $\partial V_0/\partial s \geq 0$ monotonically non-increasing ($V_0$ concave). Meanwhile, buying $a$ MWh at $P_{\mathrm{buy}}$ yields $\eta^2 a$ MWh sold at $P_{\mathrm{sell}}$, so net gain $a(\eta^2 P_{\mathrm{sell}} - P_{\mathrm{buy}})$ switches sign sharply at $P_{\mathrm{sell}} = P_{\mathrm{buy}} / \eta^2$.''',
        "ex2_problem": r'''Verify `ValueError` guards on `stochastic_bellman_storage`, then audit (a) how forward myopic greedy dispatch empties a $50\ \mathrm{MWh}$ battery on a $48\ \mathrm{USD/MWh}$ morning bump right before a $240\ \mathrm{USD/MWh}$ evening spike, and (b) how tabular grid DP memory $|S|^d |A|^d T$ grows across $d = 1 \dots 6$ coupled reservoirs.''',
        "ex2_code": r'''heading("Exercise 2: Failure-mode audit — forward myopic trap and multi-reservoir curse of dimensionality")
# 0. Input guard checks:
caught = 0
for bad_kw in [
    {"prices": np.array([]), "inflow_scenarios": np.array([0.0]), "inflow_probs": np.array([1.0])},
    {"prices": np.array([30.0]), "inflow_scenarios": np.array([0.0, 5.0]), "inflow_probs": np.array([0.4, 0.4])},
    {"prices": np.array([30.0]), "inflow_scenarios": np.array([0.0, 5.0]), "inflow_probs": np.array([1.2, -0.2])},
    {"prices": np.array([30.0]), "inflow_scenarios": np.array([0.0]), "inflow_probs": np.array([1.0]), "efficiency": 1.1},
    {"prices": np.array([30.0]), "inflow_scenarios": np.array([0.0]), "inflow_probs": np.array([1.0]), "n_soc_states": 2},
]:
    try:
        dynamic_optimality.stochastic_bellman_storage(**bad_kw)
    except ValueError:
        caught += 1
assert caught == 5

# (a) Forward myopic dispatch trap: s0 = 50 MWh, max_rate = 25 MW, zero inflows
# Morning bump (t=0,1: $48/MWh), midday ($35/MWh), evening spike (t=3,4: $240/MWh)
p_spike = np.array([48.0, 48.0, 35.0, 240.0, 240.0])
eta_sp = 0.90
sol_sp = dynamic_optimality.stochastic_bellman_storage(
    p_spike, np.array([0.0]), np.array([1.0]), n_soc_states=21, max_capacity=50.0, max_rate=25.0, efficiency=eta_sp
)
v_bellman_50 = sol_sp["value_table"][0, -1]  # s0 = 50 MWh

# Myopic controller sells whenever P_t > $40/MWh (looks profitable locally), dumping all 50 MWh at $48/MWh in t=0,1:
s_myop = 50.0
v_myop_50 = 0.0
for p_t in p_spike:
    a_m = -min(s_myop, 25.0) if p_t > 40.0 else 0.0
    v_myop_50 += p_t * eta_sp * (-a_m)
    s_myop += a_m

# Bellman waits through $48, charges or holds at $35, and discharges all 50 MWh into the two $240/MWh peak hours
assert np.isclose(v_myop_50, 50.0 * eta_sp * 48.0, atol=1e-12)
assert np.isclose(v_bellman_50, 50.0 * eta_sp * 240.0, atol=1e-12)
assert np.isclose(v_bellman_50 / v_myop_50, 5.0, atol=1e-12)

# (b) Curse of Dimensionality across d = 1..6 coupled reservoirs (|S| = 21 states/dim, |A| = 11 actions/dim, T = 24):
dims = np.arange(1, 7)
states_d = 21 ** dims
q_evals_d = (21 ** dims) * (11 ** dims) * 24
ram_gb_value_table = (25 * states_d * 8) / 1e9
assert states_d[0] == 21 and states_d[-1] == 85_766_121

print(f"Forward Myopic Profit (s0=50 MWh) : ${v_myop_50:,.2f} (dumped early at $48/MWh)")
print(f"Bellman Optimal Profit (s0=50 MWh): ${v_bellman_50:,.2f} (5.0x higher; held for the $240/MWh peak)")
print(f"Curse of Dimensionality (d=1 -> d=6): states grow from {states_d[0]:,d} -> {states_d[-1]:,d}; Q-evaluations/sweep -> {q_evals_d[-1]:.2e}")''',
        "ex2_explain": r'''**Explanation.** (a) Selling at $48\ \mathrm{USD/MWh}$ has positive *immediate* cash flow, blinding any zero-lookahead greedy rule to the **opportunity cost** $\partial V_{t+1}/\partial s = 0.90 \times 240 = 216\ \mathrm{USD/MWh}$ encoded in Bellman's continuation value. (b) Bellman coined the phrase **Curse of Dimensionality** precisely because tensor-product grids scale as $|S|^d$: at $d = 6$ coupled reservoirs, one 24-hour backward sweep requires $3.65 \times 10^{15}$ inner Q-evaluations, motivating approximate/dual dynamic programming (SDDP) in high dimensions.''',
        "ex3_problem": r'''Implement `simulate_closed_loop_bellman_fleet(prices, bellman_sol, inflow_samples, max_capacity=100.0, efficiency=0.92, terminal_value_per_unit=25.0)` to evaluate closed-loop Bellman control across `500` random 24-hour weather trajectories (`inflow_samples` of shape `(500, 24)`), verifying convergence to theoretical expected DP profit and strict superiority over fixed price-threshold rules.''',
        "ex3_code": r'''heading("Exercise 3: Implement it yourself — Monte Carlo closed-loop Bellman fleet simulator")
def simulate_closed_loop_bellman_fleet(
    prices: np.ndarray,
    bellman_sol: dict,
    inflow_samples: np.ndarray,
    max_capacity: float = 100.0,
    efficiency: float = 0.92,
    terminal_value_per_unit: float = 25.0,
) -> dict:
    """Simulate a fleet/ensemble of closed-loop storage trajectories following bellman_sol['optimal_action_table']."""
    pr = np.asarray(prices, dtype=float).ravel()
    w_mat = np.asarray(inflow_samples, dtype=float)
    n_trials, t_hor = w_mat.shape
    assert t_hor == pr.size
    soc_grid = bellman_sol["soc_grid"]
    act_tbl = bellman_sol["optimal_action_table"]

    s_vec = np.zeros(n_trials, dtype=float)
    profits = np.zeros(n_trials, dtype=float)
    soc_hist = np.zeros((n_trials, t_hor + 1), dtype=float)

    for t in range(t_hor):
        a_cmd = np.interp(s_vec, soc_grid, act_tbl[t])
        # Enforce physical discharge limit -a <= s_vec:
        a_exec = np.maximum(-s_vec, a_cmd)
        charging = a_exec >= 0.0
        profits[charging] -= pr[t] * a_exec[charging]
        profits[~charging] += pr[t] * efficiency * (-a_exec[~charging])
        ds = np.where(charging, efficiency * a_exec, a_exec)
        s_vec = np.clip(s_vec + ds + w_mat[:, t], 0.0, max_capacity)
        soc_hist[:, t + 1] = s_vec

    profits += terminal_value_per_unit * s_vec
    return {
        "profits": profits,
        "mean_profit": float(np.mean(profits)),
        "std_error": float(np.std(profits, ddof=1) / np.sqrt(n_trials)),
        "soc_trajectories": soc_hist,
    }

prices_24 = np.array([
    28.0, 24.0, 22.0, 21.0, 24.0, 34.0, 48.0, 54.0,
    38.0, 22.0, 14.0, 10.0,  9.0, 11.0, 15.0, 26.0,
    52.0, 96.0, 145.0, 162.0, 138.0, 92.0, 54.0, 36.0,
])
w_sc = np.array([0.0, 3.0, 9.0])
w_pr = np.array([0.35, 0.45, 0.20])
b_sol = dynamic_optimality.stochastic_bellman_storage(
    prices_24, w_sc, w_pr, n_soc_states=41, max_capacity=100.0, max_rate=25.0, efficiency=0.92, terminal_value_per_unit=25.0
)

rng_fl = np.random.default_rng(2026)
w_samples_500 = rng_fl.choice(w_sc, size=(500, 24), p=w_pr)
mc_bell = simulate_closed_loop_bellman_fleet(prices_24, b_sol, w_samples_500)

# Compare against heuristic price-band policy (charge < $25/MWh, discharge > $85/MWh):
heur_act = np.zeros_like(b_sol["optimal_action_table"])
for t in range(24):
    if prices_24[t] < 25.0:
        heur_act[t, :] = 25.0
    elif prices_24[t] > 85.0:
        heur_act[t, :] = -np.minimum(b_sol["soc_grid"], 25.0)
mc_heur = simulate_closed_loop_bellman_fleet(
    prices_24, {"soc_grid": b_sol["soc_grid"], "optimal_action_table": heur_act}, w_samples_500
)

dp_theory = b_sol["expected_optimal_profit_from_zero"]
assert abs(mc_bell["mean_profit"] - dp_theory) < 3.5 * mc_bell["std_error"]
assert mc_bell["mean_profit"] > mc_heur["mean_profit"] + 400.0
assert np.mean(mc_bell["profits"] >= mc_heur["profits"]) > 0.95

print(f"Theoretical Bellman V_0(0)    : ${dp_theory:,.2f}")
print(f"Closed-Loop MC Mean (N = 500) : ${mc_bell['mean_profit']:,.2f} +/- ${mc_bell['std_error']:.2f}")
print(f"Heuristic Price-Band Mean     : ${mc_heur['mean_profit']:,.2f} (Bellman wins on {100.0 * np.mean(mc_bell['profits'] >= mc_heur['profits']):.1f}% of days)")

fig, ax = plt.subplots(figsize=(7.4, 4.0))
t_grid = np.arange(25)
p10, p50, p90 = np.percentile(mc_bell["soc_trajectories"], [10, 50, 90], axis=0)
ax.fill_between(t_grid, p10, p90, color="#2166AC", alpha=0.22, label="10th-90th percentile SOC envelope")
ax.plot(t_grid, p50, lw=2.4, color="#2166AC", label="Median closed-loop SOC trajectory")
ax.set_xlabel("Hour $t$ [h]")
ax.set_ylabel("Battery state of charge [MWh]")
ax.set_title("Closed-loop state of charge over 500 days")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.5)
plt.show()''',
        "ex3_takeaway": r'''**Summary.** The closed-loop Monte Carlo mean over 500 synthetic weather days, $15{,}051 \pm 30$ USD, agrees with the backward Bellman value $15{,}002$ USD to within 1.7 standard errors. The feedback policy adjusts its charging to the realised inflows and beats the fixed price-band rule on every one of the 500 days.''',
    },
    {
        "num": r'''08''',
        "slug": r'''08_greedy_exchange_proofs_belady_optimal_caching_anomalies''',
        "title": r'''8. Greedy algorithms: exchange arguments, optimal caching and Bélády's anomaly''',
        "hook": r'''A greedy algorithm takes the locally most attractive choice, never backtracks, and is usually a few lines of code. Sometimes, as in **earliest-finish-time interval scheduling** and **Bélády's furthest-in-future cache eviction**, the greedy choice is provably optimal. Other plausible greedy rules fail, and in **Bélády's FIFO anomaly** (Bélády, Nelson & Shedler 1969) more memory (`4` page frames instead of `3`) gives more cache misses. This lecture covers **Mental Move #17, Prove Greedy via an Exchange Argument (or Break It)**: testing `greedy_heuristic_search.interval_scheduling_greedy` against three other plausible rules (including an 11-interval trap for *fewest conflicts*), comparing offline optimal caching with `greedy_heuristic_search.belady_optimal_cache`, reproducing the FIFO anomaly and checking why LRU cannot show it, and building an automated counterexample search.''',
        "objectives": [
            r'''Prove global optimality of Earliest-Finish-Time (`greedy_heuristic_search.interval_scheduling_greedy`) via the Stay-Ahead / Exchange Argument, and construct minimal counterexamples breaking Earliest-Start, Shortest-Duration, and Fewest-Conflicts.''',
            r'''Evaluate Bélády's Furthest-in-Future offline optimal cache (`greedy_heuristic_search.belady_optimal_cache`) as a tight lower bound on page misses for online LRU and FIFO across realistic Zipfian and cyclic traces.''',
            r'''Reproduce Bélády's (1969) FIFO Anomaly ($M_{\mathrm{FIFO}}(k=4) > M_{\mathrm{FIFO}}(k=3)$) and prove why LRU's Stack Inclusion Property ($\mathcal{C}_k(t) \subseteq \mathcal{C}_{k+1}(t)$) guarantees monotone miss rates.''',
            r'''Automate counterexample discovery for non-canonical greedy coin change and implement $\mathcal{O}(N \log N)$ weighted interval scheduling DP where unit-weight greedy breaks down.''',
        ],
        "sec1_md": r'''## 1. Greedy Interval Scheduling: One Rule with an Exchange Proof and Three Without

Given $N$ telescope observation or spectrometer requests $[s_i, f_i]$, we seek a **maximum-cardinality subset** of mutually non-overlapping intervals. Consider four natural greedy rules:
1. **Earliest Start Time ($\min s_i$):** Hijacked by one marathon request $[0, 100]$ blocking dozens of short jobs.
2. **Shortest Duration ($\min (f_i - s_i)$):** Fooled by one short bridge $[4, 6]$ straddling $[0, 5]$ and $[5, 10]$.
3. **Fewest Conflicts ($\min \deg(i)$):** Even this clever rule fails on a symmetric **11-interval bottleneck graph**.
4. **Earliest Finish Time ($\min f_i$, `interval_scheduling_greedy`):** **Always globally optimal.**

**Stay-Ahead & Exchange Proof:** Let greedy select $g_1, g_2, \dots, g_k$ sorted by finish time, and let *any* compatible schedule be $o_1, o_2, \dots, o_m$ sorted by finish time.
- *Base case ($r=1$):* Greedy picks minimum finish time overall, so $f(g_1) \leq f(o_1)$.
- *Inductive step:* Since $f(g_{r-1}) \leq f(o_{r-1}) \leq s(o_r)$, interval $o_r$ is compatible with $g_{r-1}$ and available when greedy chooses $g_r$; because greedy minimizes finish time among compatible candidates, **$f(g_r) \leq f(o_r)$ for every $r$**. If $m > k$, then $s(o_{k+1}) \geq f(o_k) \geq f(g_k)$, so greedy would have selected at least one more interval—contradiction. Hence $k = m^*$.''',
        "demo1_code": r'''heading("Demonstration 1: Earliest finish time against three other greedy rules")
mm17 = [m for m in constants_benchmarks.MENTAL_MOVES_DB if m["id"] == 17][0]
print(f"Mental Move #{mm17['id']} ({mm17['name']}): {mm17['invariant']}")

def greedy_by_key(intervals: list[tuple[float, float]], mode: str) -> list[tuple[float, float]]:
    rem = list(intervals)
    chosen = []
    while rem:
        if mode == "earliest_start":
            best = min(rem, key=lambda iv: (iv[0], iv[1]))
        elif mode == "shortest_duration":
            best = min(rem, key=lambda iv: (iv[1] - iv[0], iv[0]))
        elif mode == "fewest_conflicts":
            def deg(cand):
                return sum(1 for other in rem if not (other[1] <= cand[0] + 1e-12 or other[0] >= cand[1] - 1e-12))
            best = min(rem, key=lambda iv: (deg(iv), iv[0]))
        else:
            raise ValueError(mode)
        chosen.append(best)
        rem = [iv for iv in rem if iv[1] <= best[0] + 1e-12 or iv[0] >= best[1] - 1e-12]
    return sorted(chosen)

# Counterexample 1 (Earliest Start): [0, 10] blocks [1, 3], [3, 5], [5, 7], [7, 9]
ivs_est = [(0.0, 10.0), (1.0, 3.0), (3.0, 5.0), (5.0, 7.0), (7.0, 9.0)]
# Counterexample 2 (Shortest Duration): [4, 6] blocks [0, 5] and [5, 10]
ivs_short = [(0.0, 5.0), (4.0, 6.0), (5.0, 10.0)]
# Counterexample 3 (Fewest Conflicts — Classic 11-interval graph):
# Top optimal row of 4 disjoint jobs: (0,2), (3,5), (6,8), (9,11)
# Middle trap (4.5, 6.5) has unique minimum conflict degree = 2, whereas 3 left & 3 right blockers give all others degree >= 3
ivs_fc11 = [
    (0.0, 2.0), (3.0, 5.0), (6.0, 8.0), (9.0, 11.0),
    (4.5, 6.5),
    (1.5, 3.5), (1.6, 3.6), (1.7, 3.7),
    (7.5, 9.5), (7.6, 9.6), (7.7, 9.7),
]

for label, ivs, bad_mode, expected_opt, expected_bad in [
    ("Earliest start (5 jobs)", ivs_est, "earliest_start", 4, 1),
    ("Shortest duration (3 jobs)", ivs_short, "shortest_duration", 2, 1),
    ("Fewest conflicts (11 jobs)", ivs_fc11, "fewest_conflicts", 4, 3),
]:
    opt_eft = greedy_heuristic_search.interval_scheduling_greedy(ivs)
    bad_sel = greedy_by_key(ivs, bad_mode)
    assert opt_eft["count"] == expected_opt
    assert len(bad_sel) == expected_bad
    print(f"{label:33s}: EFT Optimal = {opt_eft['count']} jobs vs. {bad_mode:18s} = {len(bad_sel)} jobs")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8), sharex=True)
eft_11 = set(greedy_heuristic_search.interval_scheduling_greedy(ivs_fc11)["selected_intervals"])
fc_11 = set(greedy_by_key(ivs_fc11, "fewest_conflicts"))

for y_i, (s, f) in enumerate(ivs_fc11):
    c1 = "#2E8B57" if (s, f) in eft_11 else "#C5CCD3"
    c2 = "#C0392B" if (s, f) in fc_11 else "#C5CCD3"
    ax1.plot([s, f], [y_i, y_i], lw=5.0, solid_capstyle="butt", color=c1)
    ax2.plot([s, f], [y_i, y_i], lw=5.0, solid_capstyle="butt", color=c2)

ax1.set_title("Earliest finish time: 4 disjoint jobs (optimal)")
ax1.set_xlabel("Time $t$")
ax1.set_ylabel("Request index")
ax2.set_title("Fewest conflicts: takes (4.5, 6.5), 3 jobs")
ax2.set_xlabel("Time $t$")
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''**What Demonstration 1 shows.** A greedy rule needs an exchange proof or a counterexample. On `ivs_fc11`, `(4.5, 6.5)` conflicts with only 2 intervals while every optimal interval `(0,2), (3,5), (6,8), (9,11)` conflicts with 3 or 4—yet picking `(4.5, 6.5)` splits the schedule in the middle and leaves room for `3` jobs instead of EFT's `4`.

---

## 2. Offline Optimal Caching: Bélády's Furthest-in-Future Bound vs. LRU & FIFO

When a CPU cache, GPU tensor buffer, or database page pool of capacity $k$ suffers a cache miss on request $r_t$, which resident item should it evict?
- **FIFO (First-In, First-Out):** Evict the oldest arrival (ignores whether that item is heavily reused).
- **LRU (Least Recently Used):** Evict the item whose *past* access was furthest back—using past recency as an online proxy for future demand.
- **Bélády's MIN (Furthest-in-Future, 1966):** Evict the cached item whose *next future appearance* in $r_{t+1}, \dots, r_T$ is furthest away (or never occurs again). An exchange argument shows that, for a known request sequence, this policy gives the fewest misses of any policy (Mattson et al. 1970), so `greedy_heuristic_search.belady_optimal_cache` is the benchmark against which online policies are measured.''',
        "demo2_code": r'''heading("Demonstration 2: Bélády furthest-in-future lower bound against LRU and FIFO on Zipfian workload")
rng_z = np.random.default_rng(42)
n_pages = 32
ranks = np.arange(1, n_pages + 1, dtype=float)
zipf_probs = (1.0 / ranks ** 1.12)
zipf_probs /= np.sum(zipf_probs)

# 600-access Zipfian trace with localized bursty hot-set phases:
trace_zipf: list[int] = []
for phase in range(4):
    shifted_p = np.roll(zipf_probs, 4 * phase)
    trace_zipf.extend(int(x) for x in rng_z.choice(n_pages, size=150, p=shifted_p))

k_sizes = np.arange(1, 17)
m_bel = np.zeros_like(k_sizes)
m_lru = np.zeros_like(k_sizes)
m_fif = np.zeros_like(k_sizes)

for idx, k_val in enumerate(k_sizes):
    res_c = greedy_heuristic_search.belady_optimal_cache(trace_zipf, cache_size=int(k_val))
    m_bel[idx] = res_c["belady_misses"]
    m_lru[idx] = res_c["lru_misses"]
    m_fif[idx] = res_c["fifo_misses"]

# Verify Belady optimality bound M_Belady(k) <= min(M_LRU(k), M_FIFO(k)) for EVERY k:
assert np.all(m_bel <= m_lru)
assert np.all(m_bel <= m_fif)
assert int(m_bel[7]) < int(m_lru[7]) <= int(m_fif[7])

print("600-request Zipfian phase-shifting trace at cache_size k = 8:")
print(f"  Belady MIN (Offline Optimal) : {m_bel[7]:3d} misses (hit rate = {100.0 * (1.0 - m_bel[7]/600):.1f}%)")
print(f"  Online LRU                   : {m_lru[7]:3d} misses (hit rate = {100.0 * (1.0 - m_lru[7]/600):.1f}%)")
print(f"  Online FIFO                  : {m_fif[7]:3d} misses (hit rate = {100.0 * (1.0 - m_fif[7]/600):.1f}%)")

fig, ax = plt.subplots(figsize=(7.4, 4.1))
ax.plot(k_sizes, m_fif, marker="^", lw=1.9, ls="--", color="#C0392B", label="Online FIFO misses")
ax.plot(k_sizes, m_lru, marker="s", lw=2.1, color="#E08214", label="Online LRU misses")
ax.plot(k_sizes, m_bel, marker="o", lw=2.4, color="#2166AC", label="Bélády furthest-in-future (global optimum)")
ax.set_xlabel("Cache capacity $k$ [pages]")
ax.set_ylabel("Total cache misses (out of 600)")
ax.set_title("Bélády's optimum against LRU and FIFO")
ax.legend(fontsize=8.5)
plt.show()''',
        "post2_sec3_md": r'''- On this phase-shifting Zipf trace, LRU has 232 misses and FIFO 263, against Bélády's 143. The Bélády count separates two causes of a high miss rate: a poor eviction policy (a large gap $M_{\mathrm{LRU}} - M_{\mathrm{B\acute{e}l\acute{a}dy}}$, here 89 misses) and a cache that is too small (a high $M_{\mathrm{B\acute{e}l\acute{a}dy}}$ itself).

---

## 3. Bélády's (1969) FIFO Anomaly vs. Mattson's Stack Inclusion Property

Common sense says giving a program **more cache memory** ($k + 1$ slots instead of $k$) can never *increase* its cache misses. Bélády, Nelson and Shedler (1969) showed that this fails for FIFO, with a 12-request trace:

$$\mathbf{r}_{\mathrm{anomaly}} = [1,\, 2,\, 3,\, 4,\, 1,\, 2,\, 5,\, 1,\, 2,\, 3,\, 4,\, 5] \quad \implies \quad M_{\mathrm{FIFO}}(k=3) = 9 \;<\; M_{\mathrm{FIFO}}(k=4) = 10 \tag{3.1}$$

Why is **LRU** immune to Bélády's Anomaly on *every* conceivable reference string? Because at every instant $t$, LRU's cache of size $k$ consists of the **$k$ most recently referenced distinct pages**, which is an exact subset of the $k + 1$ most recently referenced distinct pages (**Stack Inclusion Property**, Mattson et al., 1970):

$$\mathcal{C}_k^{\mathrm{LRU}}(t) \;\subseteq\; \mathcal{C}_{k+1}^{\mathrm{LRU}}(t) \quad \forall t \quad \implies \quad \text{Every hit in } k \text{ is guaranteed to be a hit in } k + 1 \tag{3.2}$$''',
        "demo3_code": r'''heading("Demonstration 3: Reproducing Bélády's (1969) FIFO anomaly and verifying LRU stack inclusion")
trace_belady_1969 = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]
ks_anom = np.arange(1, 6)
f_m = [greedy_heuristic_search.belady_optimal_cache(trace_belady_1969, int(k))["fifo_misses"] for k in ks_anom]
l_m = [greedy_heuristic_search.belady_optimal_cache(trace_belady_1969, int(k))["lru_misses"] for k in ks_anom]
b_m = [greedy_heuristic_search.belady_optimal_cache(trace_belady_1969, int(k))["belady_misses"] for k in ks_anom]

# 1. Exact reproduction of Belady, Nelson & Shedler (1969): FIFO(k=3) = 9 < FIFO(k=4) = 10
assert f_m[2] == 9 and f_m[3] == 10 and f_m[3] > f_m[2]
# 2. Both LRU and Belady MIN are monotonically non-increasing:
assert np.all(np.diff(l_m) <= 0) and np.all(np.diff(b_m) <= 0)

# 3. Direct step-by-step verification of Stack Inclusion C_3(t) <= C_4(t) for LRU vs. violation for FIFO:
def trace_caches_step_by_step(requests: list[int], k: int) -> tuple[list[set[int]], list[set[int]]]:
    lru: list[int] = []
    fifo: list[int] = []
    lru_snaps, fifo_snaps = [], []
    for r in requests:
        if r in lru:
            lru.remove(r)
            lru.append(r)
        else:
            if len(lru) == k:
                lru.pop(0)
            lru.append(r)
        if r not in fifo:
            if len(fifo) == k:
                fifo.pop(0)
            fifo.append(r)
        lru_snaps.append(set(lru))
        fifo_snaps.append(set(fifo))
    return lru_snaps, fifo_snaps

lru_3, fifo_3 = trace_caches_step_by_step(trace_belady_1969, 3)
lru_4, fifo_4 = trace_caches_step_by_step(trace_belady_1969, 4)

assert all(s3.issubset(s4) for s3, s4 in zip(lru_3, lru_4))
fifo_subset_violations = [t for t, (s3, s4) in enumerate(zip(fifo_3, fifo_4)) if not s3.issubset(s4)]
assert len(fifo_subset_violations) > 0

print(f"Reference string (len=12): {trace_belady_1969}")
print(f"  FIFO misses for k = 1..5   : {f_m}  <-- anomaly: k=3 has 9 misses, k=4 jumps to 10 misses")
print(f"  LRU misses for k = 1..5    : {l_m}  (monotone via Stack Inclusion C_3(t) <= C_4(t) at 12/12 steps)")
print(f"  Belady misses for k = 1..5 : {b_m}  (monotone optimal lower bound)")
print(f"  FIFO violates C_3(t) <= C_4(t) at steps t = {fifo_subset_violations} (e.g. t={fifo_subset_violations[0]}: FIFO_3={sorted(fifo_3[fifo_subset_violations[0]])} not in FIFO_4={sorted(fifo_4[fifo_subset_violations[0]])})")

fig, ax = plt.subplots(figsize=(7.0, 4.0))
ax.plot(ks_anom, f_m, marker="^", ms=7, lw=2.3, color="#C0392B", label="FIFO (anomaly at $k=3 \\rightarrow 4$)")
ax.plot(ks_anom, l_m, marker="s", ms=6, lw=2.1, color="#E08214", label="LRU (stack inclusion monotone)")
ax.plot(ks_anom, b_m, marker="o", ms=6, lw=2.2, color="#2166AC", label="Bélády furthest-in-future")
ax.annotate("More frames, more misses", xy=(4, 10), xytext=(2.55, 11.1), arrowprops={"arrowstyle": "->", "color": "#C0392B", "lw": 1.6}, color="#C0392B", fontsize=9)
ax.set_xticks(ks_anom)
ax.set_ylim(4.0, 12.3)
ax.set_xlabel("Cache capacity $k$ [frames]")
ax.set_ylabel("Page faults / misses")
ax.set_title("The FIFO anomaly of Bélády, Nelson and Shedler (1969)")
ax.legend(fontsize=8.5)
plt.show()''',
        "post3_sec4_md": r'''**Why FIFO Violated Inclusion at Step $t = 6$ (`r = 5`):** Look at `FIFO_3` vs. `FIFO_4` right after `5` arrives: in `k = 3`, pages `1` and `2` had been evicted earlier and **re-inserted fresh** at steps 4–5 (`FIFO_3 = {1, 2, 5}`), whereas in `k = 4`, page `1` never left at step 3 so it remained the *oldest* arrival and got evicted at step 6 (`FIFO_4 = {2, 3, 4, 5}`—missing `1`, which arrives immediately at step 7).

---

## 4. When Greedy Breaks: Canonical vs. Non-Canonical Coin Systems

Making change for integer target $A$ using US coins $\{1, 5, 10, 25\}$ by repeatedly grabbing the largest coin $\leq A$ is optimal for *every* $A \geq 1$ (**canonical** coin system). For an invented system $\{1, 15, 25\}$ the greedy rule fails for many amounts: $30 = 25 + 5 \times 1$ takes 6 greedy coins, against $15 + 15$, 2 coins.''',
        "demo4_code": r'''heading("Demonstration 4: Canonical [1, 5, 10, 25] against non-canonical [1, 15, 25] greedy change-making")
def coin_change_dp_and_greedy(coins: list[int], max_amount: int) -> tuple[np.ndarray, np.ndarray]:
    c_sorted = sorted(coins, reverse=True)
    dp = np.full(max_amount + 1, 10**9, dtype=int)
    dp[0] = 0
    for a in range(1, max_amount + 1):
        dp[a] = min(dp[a - c] + 1 for c in c_sorted if c <= a)
    grd = np.zeros(max_amount + 1, dtype=int)
    for a in range(1, max_amount + 1):
        rem = a
        cnt = 0
        for c in c_sorted:
            q, rem = divmod(rem, c)
            cnt += q
        grd[a] = cnt
    return dp, grd

dp_us, grd_us = coin_change_dp_and_greedy([1, 5, 10, 25], 80)
dp_nc, grd_nc = coin_change_dp_and_greedy([1, 15, 25], 80)

assert np.array_equal(dp_us, grd_us)         # [1, 5, 10, 25] is 100% canonical
assert grd_nc[30] == 6 and dp_nc[30] == 2    # 25+1+1+1+1+1 (6) vs. 15+15 (2): 3x too many coins

fail_amounts = np.flatnonzero(grd_nc > dp_nc)
print(f"US [1, 5, 10, 25] greedy failures in 1..80   : {int(np.sum(grd_us != dp_us))} (provably canonical)")
print(f"Invented [1, 15, 25] greedy failures in 1..80 : {len(fail_amounts)} targets (e.g. A=30: greedy={grd_nc[30]} vs. DP={dp_nc[30]} coins)")

amounts = np.arange(1, 81)
fig, ax = plt.subplots(figsize=(7.5, 4.0))
ax.plot(amounts, grd_nc[1:] - dp_nc[1:], lw=2.0, color="#C0392B", label="Non-canonical [1, 15, 25] excess coins ($C_{\\mathrm{greedy}} - C^*$)")
ax.plot(amounts, grd_us[1:] - dp_us[1:], lw=2.2, ls="--", color="#2166AC", label="Canonical [1, 5, 10, 25] excess coins ($0$ everywhere)")
ax.set_xlabel("Target amount $A$")
ax.set_ylabel("Greedy suboptimality gap [extra coins]")
ax.set_title("One changed coin breaks the greedy rule")
ax.legend(fontsize=8.5)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

Before spending hours trying to write an exchange proof for a brand-new greedy idea, search for a counterexample by computer: compare the candidate greedy rule with an exact solution on all small instances. If a counterexample with three coins or three intervals exists, an exhaustive search finds the smallest one in a fraction of a second. We inspect `interval_scheduling_greedy` and `belady_optimal_cache`, then run `automated_greedy_counterexample_search()`.''',
        "inside_code": r'''heading("Inside the algorithm: Greedy interval and Bélády cache + automated counterexample hunter")
print(show_source(greedy_heuristic_search.interval_scheduling_greedy))
print(show_source(greedy_heuristic_search.belady_optimal_cache))

def automated_greedy_counterexample_search() -> dict:
    """Discover minimal 3-coin and 3-interval counterexamples breaking plausible greedy heuristics."""
    # 1. Lexicographically smallest 3-coin system (1 < c2 < c3) where greedy fails, plus minimal target A:
    min_coin_ce = None
    for c3 in range(3, 12):
        for c2 in range(2, c3):
            dp_c, gr_c = coin_change_dp_and_greedy([1, c2, c3], 2 * c3)
            bad = np.flatnonzero(gr_c > dp_c)
            if bad.size > 0:
                a_min = int(bad[0])
                min_coin_ce = {"coins": [1, c2, c3], "amount": a_min, "greedy": int(gr_c[a_min]), "opt": int(dp_c[a_min])}
                break
        if min_coin_ce is not None:
            break

    # 2. Minimal integer 3-interval counterexample on [0..6] breaking Shortest-Duration greedy:
    min_iv_ce = None
    coords = [(s, f) for s in range(7) for f in range(s + 1, 7)]
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            for k in range(j + 1, len(coords)):
                tri = [coords[i], coords[j], coords[k]]
                c_opt = greedy_heuristic_search.interval_scheduling_greedy(tri)["count"]
                c_short = len(greedy_by_key(tri, "shortest_duration"))
                if c_short < c_opt:
                    min_iv_ce = {"intervals": tri, "shortest_count": c_short, "opt_count": c_opt}
                    break
            if min_iv_ce is not None:
                break
        if min_iv_ce is not None:
            break
    return {"coin_counterexample": min_coin_ce, "interval_counterexample": min_iv_ce}

ce_found = automated_greedy_counterexample_search()
assert ce_found["coin_counterexample"]["coins"] == [1, 3, 4]
assert ce_found["coin_counterexample"]["amount"] == 6
assert ce_found["interval_counterexample"]["opt_count"] == 2 and ce_found["interval_counterexample"]["shortest_count"] == 1

print(f"Minimal 3-coin counterexample     : {ce_found['coin_counterexample']} (4+1+1=3 vs. 3+3=2)")
print(f"Minimal 3-interval counterexample : {ce_found['interval_counterexample']}")''',
        "check_code": r'''heading("Self-check for the exercises")
assert greedy_heuristic_search.interval_scheduling_greedy(ivs_fc11)["count"] == 4
assert np.all(m_bel <= m_lru) and np.all(m_bel <= m_fif)
assert f_m[2] == 9 and f_m[3] == 10 and all(s3.issubset(s4) for s3, s4 in zip(lru_3, lru_4))
assert ce_found["coin_counterexample"]["coins"] == [1, 3, 4] and ce_found["coin_counterexample"]["amount"] == 6
print("All checks passed.")''',
        "ex1_problem": r'''Across 200 random 14-interval schedules, verify that (a) `interval_scheduling_greedy` matches an exact DP oracle on 100% of trials, and (b) against every compatible schedule $(o_1, \dots, o_m)$ sorted by finish time, greedy's sorted selections $(g_1, \dots, g_k)$ obey $f(g_r) \leq f(o_r)$ for all $1 \leq r \leq m$.''',
        "ex1_code": r'''heading("Exercise 1: 200-trial greedy stay-ahead invariant and exact DP verification")
def exact_unweighted_interval_dp(intervals: list[tuple[float, float]]) -> int:
    s_ivs = sorted(intervals, key=lambda x: (x[1], x[0]))
    n = len(s_ivs)
    dp = [0] * (n + 1)
    for j in range(1, n + 1):
        sj, _ = s_ivs[j - 1]
        pred = 0
        for i in range(j - 1, 0, -1):
            if s_ivs[i - 1][1] <= sj + 1e-12:
                pred = i
                break
        dp[j] = max(dp[j - 1], 1 + dp[pred])
    return dp[n]

rng_ex1 = np.random.default_rng(108)
n_trials = 200
stay_ahead_checks = 0
for _ in range(n_trials):
    starts = rng_ex1.uniform(0.0, 20.0, size=14)
    durs = rng_ex1.uniform(0.5, 6.0, size=14)
    ivs = [(float(s), float(s + d)) for s, d in zip(starts, durs)]

    grd_res = greedy_heuristic_search.interval_scheduling_greedy(ivs)
    dp_cnt = exact_unweighted_interval_dp(ivs)
    assert grd_res["count"] == dp_cnt

    g_finishes = [f for _, f in sorted(grd_res["selected_intervals"], key=lambda x: x[1])]
    # Sample 10 random compatible competitor schedules and check f(g_r) <= f(o_r) for every rank r:
    for _ in range(10):
        perm = rng_ex1.permutation(len(ivs))
        comp: list[tuple[float, float]] = []
        for idx in perm:
            cand = ivs[int(idx)]
            if all(cand[1] <= o[0] + 1e-12 or cand[0] >= o[1] - 1e-12 for o in comp):
                comp.append(cand)
        comp.sort(key=lambda x: x[1])
        assert len(comp) <= len(g_finishes)
        for r, (_, fo) in enumerate(comp):
            assert g_finishes[r] <= fo + 1e-12
            stay_ahead_checks += 1

print(f"Exact EFT == DP cardinality verified on {n_trials}/{n_trials} random 14-interval instances")
print(f"Stay-Ahead inequality f(g_r) <= f(o_r) verified across {stay_ahead_checks:,d} individual rank comparisons")''',
        "ex1_explain": r'''**Explanation.** Because $f(g_r) \leq f(o_r)$ holds inductively at every rank $r$, greedy always frees up the shared resource *at least as early* as any competing valid schedule—leaving a superset of remaining future intervals available after step $r$.''',
        "ex2_problem": r'''Verify `ValueError` guards on `interval_scheduling_greedy` and `belady_optimal_cache`, audit greedy coin-change suboptimality on `[1, 3, 4]` ($A = 6$) and `[1, 7, 10]` ($A = 14$), and prove numerically why cyclic scan `[0, 1, 2, 3] * 15` in a `cache_size = 3` buffer causes 100% misses (`60/60`) under LRU/FIFO vs. `22` misses under Bélády.''',
        "ex2_code": r'''heading("Exercise 2: Failure-mode audit — guards, coin-change traps and cyclic scan thrashing")
# 0. Input guard checks:
caught = 0
try:
    greedy_heuristic_search.interval_scheduling_greedy([(5.0, 2.0)])
except ValueError:
    caught += 1
try:
    greedy_heuristic_search.belady_optimal_cache([1, 2, 3], cache_size=0)
except ValueError:
    caught += 1
assert caught == 2
assert greedy_heuristic_search.belady_optimal_cache([], cache_size=3)["belady_hit_rate"] == 1.0

# 1. Non-canonical coin traps:
def greedy_vs_dp_single(coins: list[int], target: int) -> tuple[int, int]:
    dp = [10**9] * (target + 1)
    dp[0] = 0
    for a in range(1, target + 1):
        dp[a] = min(dp[a - c] + 1 for c in coins if c <= a)
    rem = target
    g_cnt = 0
    for c in sorted(coins, reverse=True):
        q, rem = divmod(rem, c)
        g_cnt += q
    return g_cnt, dp[target]

g_6, opt_6 = greedy_vs_dp_single([1, 3, 4], 6)
g_14, opt_14 = greedy_vs_dp_single([1, 7, 10], 14)
assert g_6 == 3 and opt_6 == 2      # 4+1+1 vs. 3+3
assert g_14 == 5 and opt_14 == 2    # 10+1+1+1+1 vs. 7+7

# 2. Cyclic scan thrashing: working set size M = 4 looping inside cache size k = 3
cyclic_trace = [0, 1, 2, 3] * 15  # 60 total accesses
cyc_k3 = greedy_heuristic_search.belady_optimal_cache(cyclic_trace, cache_size=3)
cyc_k4 = greedy_heuristic_search.belady_optimal_cache(cyclic_trace, cache_size=4)

assert cyc_k3["lru_misses"] == 60 and cyc_k3["fifo_misses"] == 60  # 100% miss rate (0 hits)
assert cyc_k3["belady_misses"] == 22                               # 3 warmup + 19*(1 miss per 3 steps) = 22
assert np.isclose(cyc_k3["belady_hit_rate"], 38.0 / 60.0, atol=1e-12)
assert cyc_k4["lru_misses"] == 4 and cyc_k4["belady_misses"] == 4  # Once k >= M=4, only 4 cold-start misses

print(f"Coin trap [1, 3, 4] at A=6   : Greedy = {g_6} coins vs. Optimal DP = {opt_6} coins")
print(f"Coin trap [1, 7, 10] at A=14 : Greedy = {g_14} coins vs. Optimal DP = {opt_14} coins")
print(f"Cyclic scan (M=4 in k=3)     : LRU = {cyc_k3['lru_misses']}/60 misses (100% thrashing) vs. Belady = {cyc_k3['belady_misses']}/60 misses ({100.0 * cyc_k3['belady_hit_rate']:.1f}% hits)")''',
        "ex2_explain": r'''**Explanation.** On a cyclic table scan `0, 1, 2, 3, 0, 1, 2, 3, ...` with cache size $k = 3 < 4$, when `3` arrives at `{0, 1, 2}`, the *least recently used* item is `0`—which is the **exact item needed on the very next step**. Thus LRU evicts the worst possible page on 100% of accesses (`k`-competitive worst case), whereas Bélády evicts `2` (needed 3 steps away), keeping two slots pinned and hitting $2/3$ of steady-state requests.''',
        "ex3_problem": r'''Implement `weighted_interval_scheduling_dp(intervals_with_weights)` in $\mathcal{O}(N \log N)$ time using finish-time sorting, binary search (`bisect_right`) for predecessor $p(j)$, and Bellman DP with backpointer subset reconstruction. Verify exact optimality against $2^N$ brute-force enumeration across 40 random weighted instances (`N = 12`) and verify that greedy EFT fails when weights vary.''',
        "ex3_code": r'''heading("Exercise 3: Implement it yourself — O(N log N) weighted interval scheduling DP")
import bisect

def weighted_interval_scheduling_dp(intervals_with_weights: list[tuple[float, float, float]]) -> dict:
    """Solve exact maximum-weight compatible interval subset in O(N log N) via binary search + Bellman DP."""
    indexed = []
    for orig_i, (s, f, w) in enumerate(intervals_with_weights):
        if f < s or w < 0.0:
            raise ValueError("Require finish >= start and non-negative weight.")
        indexed.append((float(f), float(s), float(w), orig_i))
    indexed.sort(key=lambda t: (t[0], t[1]))
    n = len(indexed)
    finishes = [t[0] for t in indexed]

    # p[j] in 0..j-1 (1-based count of compatible prefix items with finish <= start_j):
    p = np.zeros(n + 1, dtype=int)
    for j in range(1, n + 1):
        sj = indexed[j - 1][1]
        p[j] = bisect.bisect_right(finishes, sj + 1e-12, 0, j - 1)

    dp = np.zeros(n + 1, dtype=float)
    take = np.zeros(n + 1, dtype=bool)
    for j in range(1, n + 1):
        cand_take = indexed[j - 1][2] + dp[p[j]]
        if cand_take >= dp[j - 1]:
            dp[j] = cand_take
            take[j] = True
        else:
            dp[j] = dp[j - 1]

    chosen_orig: list[int] = []
    j_cur = n
    while j_cur > 0:
        if take[j_cur]:
            chosen_orig.append(indexed[j_cur - 1][3])
            j_cur = int(p[j_cur])
        else:
            j_cur -= 1
    chosen_orig.reverse()
    return {"max_weight": float(dp[n]), "selected_indices": chosen_orig}

def bruteforce_weighted_intervals(ivw: list[tuple[float, float, float]]) -> float:
    n = len(ivw)
    best = 0.0
    for mask in range(1 << n):
        sub = [ivw[k] for k in range(n) if (mask >> k) & 1]
        sub.sort(key=lambda t: t[0])
        if all(sub[i][1] <= sub[i + 1][0] + 1e-12 for i in range(len(sub) - 1)):
            best = max(best, sum(t[2] for t in sub))
    return best

# 1. Explicit example where EFT greedy picks 2 low-value jobs (weight 10+10=20) blocking 1 high-value job (weight 95):
demo_w = [(0.0, 4.0, 10.0), (2.0, 8.0, 95.0), (5.0, 9.0, 10.0)]
eft_idx = greedy_heuristic_search.interval_scheduling_greedy([(s, f) for s, f, _ in demo_w])["selected_indices"]
eft_val = sum(demo_w[i][2] for i in eft_idx)
dp_demo = weighted_interval_scheduling_dp(demo_w)
assert np.isclose(eft_val, 20.0) and np.isclose(dp_demo["max_weight"], 95.0)

# 2. 40 random 12-interval tests against 2^12 = 4,096 brute-force subset oracle + unit-weight EFT parity:
rng_w = np.random.default_rng(808)
for _ in range(40):
    st = rng_w.uniform(0.0, 15.0, size=12)
    du = rng_w.uniform(0.5, 5.0, size=12)
    wt = rng_w.uniform(1.0, 50.0, size=12)
    inst = [(float(s), float(s + d), float(w)) for s, d, w in zip(st, du, wt)]
    res_dp = weighted_interval_scheduling_dp(inst)
    res_bf = bruteforce_weighted_intervals(inst)
    assert np.isclose(res_dp["max_weight"], res_bf, atol=1e-11)

    unit_inst = [(float(s), float(s + d), 1.0) for s, d in zip(st, du)]
    assert int(round(weighted_interval_scheduling_dp(unit_inst)["max_weight"])) == greedy_heuristic_search.interval_scheduling_greedy([(s, f) for s, f, _ in unit_inst])["count"]

print(f"Weighted trap : EFT Greedy = {eft_val:.1f} vs. Weighted Bellman DP = {dp_demo['max_weight']:.1f} (selected {dp_demo['selected_indices']})")
print("Verified O(N log N) Weighted Interval DP against 2^N brute-force oracle across 40/40 random instances")''',
        "ex3_takeaway": r'''**Summary.** Adding arbitrary weights $w_i$ breaks the greedy Stay-Ahead exchange argument (here the greedy choice of two jobs of weight 10 blocks one job of weight 95), yet sorting by finish time *still* provides the topological DAG order needed for binary-search Bellman DP to solve the weighted problem exactly in $\mathcal{O}(N \log N)$ time.''',
    },
    {
        "num": r'''09''',
        "slug": r'''09_informed_exploration_bfs_dijkstra_admissible_astar_terrain''',
        "title": r'''9. Shortest paths on terrain: breadth-first search, Dijkstra and A*''',
        "hook": r'''How does an autonomous Mars rover or subsea pipeline router thread through a rugged mountain saddle pass to find the **exact** global minimum-energy corridor—while inspecting **less than a third** of the terrain explored by blind Dijkstra? The answer is Hart, Nilsson & Raphael's (1968) **$A^*$ Search** (**Mental Move #18, Guide Search with an Admissible Lower Bound**): priority-ordering frontier states by $f(u) = g(u) + h(u)$, where $g(u)$ is exact cost-so-far and $h(u)$ is a physically **admissible** ($0 \leq h(u) \leq h^*(u)$) lower bound on remaining cost. In this lecture, you will route across 2-D mountain topography (`constants_benchmarks.make_topographic_terrain`) using `greedy_heuristic_search.grid_shortest_path_search`, contrast unweighted BFS, blind Dijkstra, admissible $A^*$, and bounded-suboptimal **Weighted $A^*$**, compare 4-neighbor taxicab vs. 8-neighbor Euclidean geometry, and build a **Bidirectional Dijkstra** solver.''',
        "objectives": [
            r'''Contrast unweighted Breadth-First Search (`method='bfs'`) against uniform-cost Dijkstra (`method='dijkstra'`) on variable-elevation terrain (`constants_benchmarks.make_topographic_terrain`).''',
            r'''Prove why an admissible ($h(u) \leq h^*(u)$) and consistent ($h(u) \leq c(u,v) + h(v)$) heuristic guarantees exact optimal paths in `grid_shortest_path_search(method='astar')` while focusing wavefront expansions toward the goal.''',
            r'''Quantify Pohl's Weighted $A^*$ speed-vs.-optimality Pareto trade-off ($C(w) \leq w\,C^*$ for $w \geq 1$) and eliminate 4-neighbor Manhattan staircase bias using 8-neighbor Euclidean geometry (`allow_diagonal=True`).''',
            r'''Implement Bidirectional Dijkstra on asymmetric cell-entry grids and combine pairwise $A^*$ terrain costs with exact Held–Karp subset DP for multi-waypoint autonomous rover routing.''',
        ],
        "sec1_md": r'''## 1. Unweighted BFS vs. Variable-Cost Dijkstra on Mountain Topography

Suppose a 2-D elevation map $z(r, c)$ induces a positive cell-traversal energy cost $C(r, c) \geq c_{\min} > 0$ (for example, $C = 1 + 9.5\,\tilde{z}^2$ penalizing steep alpine ridges). Moving from cell $u$ to neighbor $v$ incurs edge weight $w(u \to v) = \ell(u, v)\, C(v)$, where step length $\ell(u, v) = 1$ for 4-cardinal moves and $\sqrt{2}$ for diagonal moves.

- **Breadth-First Search (`method="bfs"`):** Explores FIFO layers by **hop count**, finding a path with minimum *number of steps* while ignoring $C(v)$, so its path may cross the highest ridges.
- **Dijkstra's Algorithm (`method="dijkstra"`):** Expands open cells in increasing order of exact accumulated cost $g(u)$ via a binary min-heap. Because all edge weights $w(u \to v) > 0$, the first time the goal $g$ pops from the priority queue, $g(\mathrm{goal}) = C^*$ is **provably globally minimum**.''',
        "demo1_code": r'''heading("Demonstration 1: Step-minimal BFS against energy-minimal Dijkstra on mountain terrain")
mm18 = [m for m in constants_benchmarks.MENTAL_MOVES_DB if m["id"] == 18][0]
print(f"Mental Move #{mm18['id']} ({mm18['name']}): {mm18['invariant']}")

terrain = constants_benchmarks.make_topographic_terrain(nx=56, ny=56, seed=42)
elev_m = terrain["elevation_m"]
cost_grid = terrain["cost_grid"]
start_ab, goal_ab = (6, 6), (48, 48)

res_bfs = greedy_heuristic_search.grid_shortest_path_search(cost_grid, start_ab, goal_ab, method="bfs")
res_dijk = greedy_heuristic_search.grid_shortest_path_search(cost_grid, start_ab, goal_ab, method="dijkstra")

assert res_bfs["found"] and res_dijk["found"]
assert len(res_bfs["path"]) <= len(res_dijk["path"])            # BFS minimizes step count (85 cells = 84 Manhattan steps)
assert res_dijk["total_cost"] < 0.80 * res_bfs["total_cost"]    # Dijkstra saves >20% traversal energy via the saddle pass

print(f"Unweighted BFS (min hops) : {len(res_bfs['path']) - 1:3d} steps | Terrain Energy Cost = {res_bfs['total_cost']:.2f}")
print(f"Exact Dijkstra (min cost) : {len(res_dijk['path']) - 1:3d} steps | Terrain Energy Cost = {res_dijk['total_cost']:.2f} (saves {100.0 * (1.0 - res_dijk['total_cost']/res_bfs['total_cost']):.1f}% energy)")

bfs_rc = np.array(res_bfs["path"])
dijk_rc = np.array(res_dijk["path"])

fig, ax = plt.subplots(figsize=(7.2, 5.0))
im = ax.imshow(elev_m, origin="lower", cmap="terrain")
ax.contour(elev_m, levels=8, colors="black", linewidths=0.45, alpha=0.45)
ax.plot(bfs_rc[:, 1], bfs_rc[:, 0], lw=2.3, ls="--", color="#C0392B", label=f"Unweighted BFS (cost = {res_bfs['total_cost']:.1f})")
ax.plot(dijk_rc[:, 1], dijk_rc[:, 0], lw=2.6, color="#19D3C5", label=f"Optimal Dijkstra (cost = {res_dijk['total_cost']:.1f})")
ax.scatter([start_ab[1], goal_ab[1]], [start_ab[0], goal_ab[0]], s=75, c=["white", "#F2C744"], edgecolors="black", zorder=5)
ax.set_xlabel("Grid column $c$")
ax.set_ylabel("Grid row $r$")
ax.set_title("Fewest steps (BFS) against least cost (Dijkstra)")
ax.grid(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8.5)
fig.colorbar(im, ax=ax, label="Elevation [m]")
plt.show()''',
        "post1_sec2_md": r'''**What Demonstration 1 shows.** Both paths have 84 steps, but the BFS path crosses the ridge (`135.8` energy units), whereas Dijkstra finds a lower route (`107.3` energy units), 21 % less energy. Dijkstra has no information about where the goal lies, so its frontier grows in all directions until every cell with $g(u) < C^*$ has been expanded.

---

## 2. Admissible $A^*$ Search: a Focused Search with the Same Optimal Cost

Hart, Nilsson & Raphael (1968) guided the priority queue using $f(u) = g(u) + h(u)$. Suppose $c_{\min} = \min_v C(v) > 0$ is the cheapest traversal cost anywhere on the map. Because every 4-neighbor path from $u = (r, c)$ to $\mathrm{goal} = (r_g, c_g)$ takes at least $|r_g - r| + |c_g - c|$ steps (or Euclidean distance $\sqrt{\Delta r^2 + \Delta c^2}$ for 8-neighbor moves), each costing at least $c_{\min}$:

$$h(u) = c_{\min}\, d_{\mathrm{geom}}(u, \mathrm{goal}) \;\leq\; h^*(u) \qquad \text{(admissible lower bound)} \tag{2.1}$$

**Why Admissibility Guarantees Exact Optimality:** Suppose $A^*$ pops $\mathrm{goal}$ with cost $g(\mathrm{goal}) = f(\mathrm{goal})$ (since $h(\mathrm{goal}) = 0$). Could an unexpanded frontier node $u$ lie on a strictly cheaper true path of cost $C^* < g(\mathrm{goal})$? On that optimal path, $f(u) = g(u) + h(u) \leq g^*(u) + h^*(u) = C^* < f(\mathrm{goal})$—meaning $u$ would have popped **before** $\mathrm{goal}$. Contradiction.''',
        "demo2_code": r'''heading("Demonstration 2: Dijkstra against admissible A* search wavefront geometry")
start_pass, goal_pass = (36, 6), (42, 42)
dijk_pass = greedy_heuristic_search.grid_shortest_path_search(
    cost_grid, start_pass, goal_pass, method="dijkstra", allow_diagonal=False
)
astar_pass = greedy_heuristic_search.grid_shortest_path_search(
    cost_grid, start_pass, goal_pass, method="astar", heuristic_weight=1.0, allow_diagonal=False
)

# Exact global optimality preserved to floating-point precision, with < 1/3 the node expansions
assert np.isclose(astar_pass["total_cost"], dijk_pass["total_cost"], atol=1e-12)
exp_ratio = astar_pass["nodes_expanded"] / dijk_pass["nodes_expanded"]
assert exp_ratio < 1.0 / 3.0

# Also verify exact parity on the full cross-ridge route (6,6) -> (48,48):
astar_ab = greedy_heuristic_search.grid_shortest_path_search(cost_grid, start_ab, goal_ab, method="astar", heuristic_weight=1.0)
assert np.isclose(astar_ab["total_cost"], res_dijk["total_cost"], atol=1e-12)
assert astar_ab["nodes_expanded"] < res_dijk["nodes_expanded"]

print(f"Saddle-Pass Corridor {start_pass} -> {goal_pass}:")
print(f"  Dijkstra        : Cost = {dijk_pass['total_cost']:.6f} | Expanded = {dijk_pass['nodes_expanded']:4d} cells")
print(f"  Admissible A*   : Cost = {astar_pass['total_cost']:.6f} | Expanded = {astar_pass['nodes_expanded']:4d} cells ({100.0 * exp_ratio:.1f}% of Dijkstra — {1.0/exp_ratio:.2f}x fewer)")

vo_dijk = np.ma.masked_where(dijk_pass["visited_order"] < 0, dijk_pass["visited_order"])
vo_astar = np.ma.masked_where(astar_pass["visited_order"] < 0, astar_pass["visited_order"])
p_pass = np.array(astar_pass["path"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.1))
ax1.contourf(elev_m, levels=12, cmap="Greys", alpha=0.35)
ax1.imshow(vo_dijk, origin="lower", cmap="plasma", alpha=0.82)
ax1.plot(p_pass[:, 1], p_pass[:, 0], color="#19D3C5", lw=2.3)
ax1.set_title(f"Dijkstra ({dijk_pass['nodes_expanded']} expanded)")
ax1.set_xlabel("Column $c$")
ax1.set_ylabel("Row $r$")
ax1.grid(False)

ax2.contourf(elev_m, levels=12, cmap="Greys", alpha=0.35)
ax2.imshow(vo_astar, origin="lower", cmap="plasma", alpha=0.82)
ax2.plot(p_pass[:, 1], p_pass[:, 0], color="#19D3C5", lw=2.3)
ax2.set_title(f"A* ({astar_pass['nodes_expanded']} expanded)")
ax2.set_xlabel("Column $c$")
ax2.set_ylabel("Row $r$")
ax2.grid(False)
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''**What Demonstration 2 shows.** In the two heatmaps, Dijkstra expands cells on every side of the start (`1,704` expansions), whereas admissible $A^*$ (`w = 1.0`) keeps to a narrow region along the corridor (`532` expansions, 31.2 % of Dijkstra) and returns the same cost, $63.314476$.

---

## 3. Bounded-Suboptimal Weighted $A^*$ ($f_w(u) = g(u) + w\,h(u)$)

In real-time robotics on $10^6$-cell maps, what if even admissible $A^*$ ($w = 1$) expands too many nodes because $c_{\min}$ is much smaller than typical mountain terrain costs? Pohl (1970) introduced **Weighted $A^*$** with $w \geq 1$: inflating $h(u)$ by $w$ sacrifices exact optimality in exchange for a **provable worst-case suboptimality bound**:

$$1 \;\leq\; \frac{C_{\mathrm{WA}^*}(w)}{C^*} \;\leq\; w \qquad (\forall w \geq 1,\text{ for admissible } h) \tag{3.1}$$''',
        "demo3_code": r'''heading("Demonstration 3: Weighted A* Pareto curve and verification of Pohl's w-suboptimality bound")
weights_w = np.array([0.0, 0.5, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0])
costs_w = np.zeros_like(weights_w)
nodes_w = np.zeros(weights_w.size, dtype=int)

for idx, w_val in enumerate(weights_w):
    rw = greedy_heuristic_search.grid_shortest_path_search(
        cost_grid, start_ab, goal_ab, method="astar", heuristic_weight=float(w_val)
    )
    costs_w[idx] = rw["total_cost"]
    nodes_w[idx] = rw["nodes_expanded"]

c_star = costs_w[0]
ratios_w = costs_w / c_star

# 1. For every w in [0, 1], heuristic w*h(u) remains admissible, so C(w) == C* to machine precision
assert np.allclose(costs_w[weights_w <= 1.0], c_star, atol=1e-12)
# 2. For every w >= 1, Pohl's bound 1 <= C(w)/C* <= w holds strictly
mask_ge1 = weights_w >= 1.0
assert np.all((ratios_w[mask_ge1] >= 1.0 - 1e-12) & (ratios_w[mask_ge1] <= weights_w[mask_ge1] + 1e-12))
assert nodes_w[-1] < 0.15 * nodes_w[0]

print(f"{'Weight w':>8s} | {'Nodes Expanded':>14s} | {'Path Cost C(w)':>14s} | {'Actual C(w)/C*':>14s} | {'Pohl Bound w':>12s}")
print("-" * 74)
for w_v, n_v, c_v, r_v in zip(weights_w, nodes_w, costs_w, ratios_w):
    ub = max(1.0, float(w_v))
    print(f"{w_v:8.2f} | {n_v:14d} | {c_v:14.3f} | {r_v:14.4f} | {ub:12.2f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.9))
ax1.plot(weights_w, nodes_w, marker="o", lw=2.2, color="#2166AC")
ax1.axvline(1.0, color="#2E8B57", ls="--", lw=1.5, label="Admissible boundary $w = 1$")
ax1.set_xlabel("Heuristic weight $w$")
ax1.set_ylabel("Expanded grid cells")
ax1.set_title("Expanded cells against the weight $w$")
ax1.legend(fontsize=8)

ax2.plot(weights_w[mask_ge1], weights_w[mask_ge1], lw=1.8, ls="--", color="#C0392B", label="Worst-case Pohl bound $w$")
ax2.plot(weights_w[mask_ge1], ratios_w[mask_ge1], marker="s", lw=2.3, color="#2E8B57", label="Empirical suboptimality $C(w)/C^*$")
ax2.set_xlabel(r"Heuristic weight $w \geq 1$")
ax2.set_ylabel("Cost ratio $C(w) / C^*$")
ax2.set_title("Cost ratio against Pohl's bound")
ax2.legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''**What Demonstration 3 shows.** the bound is far from tight here. At $w = 2.0$ it guarantees $C \leq 2.0\,C^*$, while the actual cost rises by 0.21 % (ratio `1.0021`) and the number of expansions falls from `2,447` at `w = 0` to `163`.

---

## 4. 4-Neighbor Manhattan Staircase Bias vs. 8-Neighbor Euclidean Geometry

On a 4-connected grid (`allow_diagonal=False`), travelling diagonally across a flat $L \times L$ plain requires $2L$ orthogonal zig-zag steps instead of $\sqrt{2}\,L$—a path $41.4\,\%$ too long. Enabling 8-neighbor diagonal moves (`allow_diagonal=True`, step length $\sqrt{2}$, paired with Euclidean heuristic $h(u) = c_{\min}\sqrt{\Delta r^2 + \Delta c^2}$) reduces this bias: on the flat plain the 8-neighbour path has the exact length $20\sqrt{2} = 28.284$, and on the mountain terrain its cost, 93.72, is 12.7 % below the 4-neighbour cost, 107.35.''',
        "demo4_code": r'''heading("Demonstration 4: 4-neighbor taxicab staircase bias against 8-neighbor diagonal routing")
# 1. Exact geometric check on a uniform flat plane (cost = 1.0 everywhere) from (0, 0) to (20, 20):
flat_grid = np.ones((25, 25), dtype=float)
flat_4 = greedy_heuristic_search.grid_shortest_path_search(flat_grid, (0, 0), (20, 20), method="astar", allow_diagonal=False)
flat_8 = greedy_heuristic_search.grid_shortest_path_search(flat_grid, (0, 0), (20, 20), method="astar", allow_diagonal=True)
assert np.isclose(flat_4["total_cost"], 40.0, atol=1e-12)
assert np.isclose(flat_8["total_cost"], 20.0 * math.sqrt(2.0), atol=1e-12)

# 2. Compare 4-neighbor vs. 8-neighbor optimal A* corridors on the mountain topography:
terr_4 = greedy_heuristic_search.grid_shortest_path_search(cost_grid, start_ab, goal_ab, method="astar", allow_diagonal=False)
terr_8 = greedy_heuristic_search.grid_shortest_path_search(cost_grid, start_ab, goal_ab, method="astar", allow_diagonal=True)
terr_8_dijk = greedy_heuristic_search.grid_shortest_path_search(cost_grid, start_ab, goal_ab, method="dijkstra", allow_diagonal=True)

assert np.isclose(terr_8["total_cost"], terr_8_dijk["total_cost"], atol=1e-12)
assert terr_8["total_cost"] < 0.95 * terr_4["total_cost"]

print(f"Flat 20x20 diagonal : 4-Neighbor = {flat_4['total_cost']:.3f} vs. 8-Neighbor = {flat_8['total_cost']:.3f} (exact 20*sqrt(2))")
print(f"Mountain (6,6)->(48,48): 4-Neighbor A* = {terr_4['total_cost']:.2f} vs. 8-Neighbor A* = {terr_8['total_cost']:.2f} (exact = {terr_8_dijk['total_cost']:.2f})")

p4 = np.array(terr_4["path"])
p8 = np.array(terr_8["path"])
fig, ax = plt.subplots(figsize=(7.0, 4.6))
ax.imshow(elev_m, origin="lower", cmap="terrain", alpha=0.88)
ax.plot(p4[:, 1], p4[:, 0], lw=2.1, ls="--", color="#F2C744", label=f"4-neighbor Manhattan A* (cost = {terr_4['total_cost']:.1f})")
ax.plot(p8[:, 1], p8[:, 0], lw=2.5, color="#19D3C5", label=f"8-neighbor Euclidean A* (cost = {terr_8['total_cost']:.1f})")
ax.set_xlabel("Column $c$")
ax.set_ylabel("Row $r$")
ax.set_title("4-neighbor staircase against 8-neighbor path")
ax.grid(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8.5)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

Even without a heuristic ($h \equiv 0$), the search region of Dijkstra can be reduced by searching from both ends. Two disks of radius $R/2$ around `start` and `goal` have combined area $2 \cdot \pi (R/2)^2 = \frac{1}{2} \pi R^2$—half the area of one disk of radius $R$.

Two details matter in **bidirectional Dijkstra** on our cell-entry cost grid ($w(u \to v) = \ell(u, v)\, C(v)$):
1. Forward search relaxes outgoing edges $u \to v$ with weight $\ell(u,v) C(v)$; backward search from `goal` relaxes *incoming* forward edges $u \to v$ (stepping backward from $v$ to $u$ adds $\ell(u,v) C(v)$), so at any meeting cell $m$, $g_F(m) + g_B(m)$ equals the **exact** path cost with zero double-counting of $C(m)$.
2. Search terminates only when $\min(\mathrm{open}_F) + \min(\mathrm{open}_B) \geq \mu^*$, where $\mu^*$ is the best complete path cost seen across any touched pair. We inspect `grid_shortest_path_search` and verify `bidirectional_dijkstra_grid`.''',
        "inside_code": r'''heading("Inside the algorithm: grid_shortest_path_search and exact bidirectional Dijkstra")
print(show_source(greedy_heuristic_search.grid_shortest_path_search))

import heapq

def bidirectional_dijkstra_grid(
    cost_grid: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> dict:
    """Exact 4-neighbor Bidirectional Dijkstra matching grid_shortest_path_search cell-entry costs."""
    h, w = cost_grid.shape
    sr, sc = start
    gr, gc = goal
    if (sr, sc) == (gr, gc):
        return {"total_cost": 0.0, "nodes_expanded": 1}

    moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    gf = np.full((h, w), math.inf)
    gb = np.full((h, w), math.inf)
    closed_f = np.zeros((h, w), dtype=bool)
    closed_b = np.zeros((h, w), dtype=bool)
    gf[sr, sc] = 0.0
    gb[gr, gc] = 0.0

    pq_f: list[tuple[float, int, int]] = [(0.0, sr, sc)]
    pq_b: list[tuple[float, int, int]] = [(0.0, gr, gc)]
    best_mu = math.inf
    expanded = 0

    while pq_f and pq_b:
        if pq_f[0][0] + pq_b[0][0] >= best_mu - 1e-13:
            break
        # Alternate expanding whichever frontier currently has the smaller top key:
        if pq_f[0][0] <= pq_b[0][0]:
            df, r, c = heapq.heappop(pq_f)
            if closed_f[r, c]:
                continue
            closed_f[r, c] = True
            expanded += 1
            if closed_b[r, c]:
                best_mu = min(best_mu, df + gb[r, c])
            for dr, dc in moves:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and math.isfinite(cost_grid[nr, nc]):
                    nd = df + float(cost_grid[nr, nc])
                    if nd < gf[nr, nc] - 1e-13:
                        gf[nr, nc] = nd
                        heapq.heappush(pq_f, (nd, nr, nc))
                        if math.isfinite(gb[nr, nc]):
                            best_mu = min(best_mu, nd + gb[nr, nc])
        else:
            db, r, c = heapq.heappop(pq_b)
            if closed_b[r, c]:
                continue
            closed_b[r, c] = True
            expanded += 1
            if closed_f[r, c]:
                best_mu = min(best_mu, gf[r, c] + db)
            # Stepping backward from (r, c) to predecessor (pr, pc) traverses forward edge (pr, pc) -> (r, c) of cost grid[r, c]
            w_edge = float(cost_grid[r, c])
            for dr, dc in moves:
                pr, pc = r + dr, c + dc
                if 0 <= pr < h and 0 <= pc < w and math.isfinite(cost_grid[pr, pc]):
                    nd = db + w_edge
                    if nd < gb[pr, pc] - 1e-13:
                        gb[pr, pc] = nd
                        heapq.heappush(pq_b, (nd, pr, pc))
                        if math.isfinite(gf[pr, pc]):
                            best_mu = min(best_mu, gf[pr, pc] + nd)

    return {"total_cost": float(best_mu), "nodes_expanded": expanded}

for s_pt, g_pt in [((10, 10), (22, 22)), ((14, 14), (24, 24)), ((36, 36), (48, 48))]:
    uni = greedy_heuristic_search.grid_shortest_path_search(cost_grid, s_pt, g_pt, method="dijkstra")
    bi = bidirectional_dijkstra_grid(cost_grid, s_pt, g_pt)
    assert np.isclose(bi["total_cost"], uni["total_cost"], atol=1e-12)
    assert bi["nodes_expanded"] < uni["nodes_expanded"]
    print(f"Route {s_pt} -> {g_pt}: Cost = {bi['total_cost']:.6f} (exact match) | Uni-Dijkstra = {uni['nodes_expanded']} vs. Bi-Dijkstra = {bi['nodes_expanded']} nodes")''',
        "check_code": r'''heading("Self-check for the exercises")
assert res_dijk["total_cost"] < 0.80 * res_bfs["total_cost"]
assert np.isclose(astar_pass["total_cost"], dijk_pass["total_cost"], atol=1e-12) and exp_ratio < 1.0 / 3.0
assert np.all(ratios_w[mask_ge1] <= weights_w[mask_ge1] + 1e-12)
assert np.isclose(bidirectional_dijkstra_grid(cost_grid, start_ab, goal_ab)["total_cost"], res_dijk["total_cost"], atol=1e-12)
print("All checks passed.")''',
        "ex1_problem": r'''Across every directed 4-neighbor and 8-neighbor edge $(u \to v)$ of `make_topographic_terrain(56, 56, seed=42)`, verify heuristic consistency $h(u) \leq w(u \to v) + h(v)$ and $h(\mathrm{goal}) = 0$, and verify that $f(u_k) = g(u_k) + h(u_k)$ is monotonically non-decreasing along admissible $A^*$'s expansion order.''',
        "ex1_code": r'''heading("Exercise 1: Exhaustive edge-consistency and monotone f-contour verification")
t56 = constants_benchmarks.make_topographic_terrain(nx=56, ny=56, seed=42)["cost_grid"]
h, w = t56.shape
gr, gc = 44, 46
c_min = float(np.min(t56))

r_idx, c_idx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
h4_map = c_min * (np.abs(gr - r_idx) + np.abs(gc - c_idx))
h8_map = c_min * np.hypot(gr - r_idx, gc - c_idx)
assert h4_map[gr, gc] == 0.0 and h8_map[gr, gc] == 0.0

moves_4 = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)]
moves_8 = moves_4 + [(-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0))]

min_slack_4 = math.inf
cnt_edges_4 = 0
for dr, dc, slen in moves_4:
    r0 = slice(max(0, -dr), min(h, h - dr))
    c0 = slice(max(0, -dc), min(w, w - dc))
    r1 = slice(max(0, dr), min(h, h + dr))
    c1 = slice(max(0, dc), min(w, w + dc))
    slack = slen * t56[r1, c1] + h4_map[r1, c1] - h4_map[r0, c0]
    min_slack_4 = min(min_slack_4, float(np.min(slack)))
    cnt_edges_4 += slack.size

min_slack_8 = math.inf
cnt_edges_8 = 0
for dr, dc, slen in moves_8:
    r0 = slice(max(0, -dr), min(h, h - dr))
    c0 = slice(max(0, -dc), min(w, w - dc))
    r1 = slice(max(0, dr), min(h, h + dr))
    c1 = slice(max(0, dc), min(w, w + dc))
    slack = slen * t56[r1, c1] + h8_map[r1, c1] - h8_map[r0, c0]
    min_slack_8 = min(min_slack_8, float(np.min(slack)))
    cnt_edges_8 += slack.size

assert min_slack_4 >= -1e-12 and min_slack_8 >= -1e-12

# Verify f(u) = g(u) + h(u) is monotonically non-decreasing in A* expansion order:
import heapq
g_arr = np.full((h, w), math.inf)
closed = np.zeros((h, w), dtype=bool)
g_arr[8, 8] = 0.0
pq = [(float(h8_map[8, 8]), 8, 8)]
popped_f = []
while pq:
    f_u, r, c = heapq.heappop(pq)
    if closed[r, c]:
        continue
    closed[r, c] = True
    popped_f.append(f_u)
    if (r, c) == (gr, gc):
        break
    for dr, dc, slen in moves_8:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w and not closed[nr, nc]:
            ng = g_arr[r, c] + slen * float(t56[nr, nc])
            if ng < g_arr[nr, nc] - 1e-13:
                g_arr[nr, nc] = ng
                heapq.heappush(pq, (ng + float(h8_map[nr, nc]), nr, nc))

popped_f_arr = np.array(popped_f)
assert np.all(np.diff(popped_f_arr) >= -1e-12)

print(f"4-neighbor consistency verified on {cnt_edges_4:,d} directed edges | min(w + h(v) - h(u)) = {min_slack_4:+.3e}")
print(f"8-neighbor consistency verified on {cnt_edges_8:,d} directed edges | min(w + h(v) - h(u)) = {min_slack_8:+.3e}")
print(f"Monotone non-decreasing f-sequence verified across all {len(popped_f_arr)} A* pops (min df = {np.min(np.diff(popped_f_arr)):+.3e})")''',
        "ex1_explain": r'''**Explanation.** By the norm triangle inequality $\|\mathbf{u} - \mathbf{g}\| - \|\mathbf{v} - \mathbf{g}\| \leq \|\mathbf{u} - \mathbf{v}\| = \ell(u, v)$ and $C(v) \geq c_{\min}$, we have $h(u) - h(v) \leq c_{\min}\,\ell(u,v) \leq \ell(u,v)\,C(v) = w(u \to v)$. Consistency forces $f(v) = g(u) + w(u\to v) + h(v) \geq g(u) + h(u) = f(u)$, guaranteeing that no closed vertex can ever be reached later with a smaller $g$-cost.''',
        "ex2_problem": r'''Verify `ValueError` guards on `grid_shortest_path_search`, then demonstrate quantitatively (a) how replacing $c_{\min}$ with $c_{\mathrm{mean}}$ or $c_{\max}$ in $h(u)$ breaks admissibility and returns a suboptimal path, and (b) how pairing a Manhattan heuristic $|\Delta r| + |\Delta c|$ with 8-neighbor diagonal moves returns a strictly suboptimal route.''',
        "ex2_code": r'''heading("Exercise 2: Failure-mode audit — inadmissible c_max scaling and Manhattan-on-diagonals bug")
t56 = constants_benchmarks.make_topographic_terrain(nx=56, ny=56, seed=42)["cost_grid"]

# 0. Input guard checks:
caught = 0
for bad_call in [
    lambda: greedy_heuristic_search.grid_shortest_path_search(np.ones((4,)), (0, 0), (1, 1)),
    lambda: greedy_heuristic_search.grid_shortest_path_search(t56, (-1, 0), (5, 5)),
    lambda: greedy_heuristic_search.grid_shortest_path_search(np.array([[1.0, 0.0], [1.0, 1.0]]), (0, 0), (1, 1)),
    lambda: greedy_heuristic_search.grid_shortest_path_search(t56, (0, 0), (5, 5), method="bellman"),
    lambda: greedy_heuristic_search.grid_shortest_path_search(t56, (0, 0), (5, 5), heuristic_weight=-0.5),
]:
    try:
        bad_call()
    except ValueError:
        caught += 1
assert caught == 5
obs_grid = np.ones((4, 4)); obs_grid[3, 3] = math.inf
assert greedy_heuristic_search.grid_shortest_path_search(obs_grid, (0, 0), (3, 3))["found"] is False

# (a) Using c_mean or c_max instead of c_min is equivalent to heuristic_weight = c_mean/c_min or c_max/c_min > 1:
c_min = float(np.min(t56))
c_max = float(np.max(t56))
opt_route = greedy_heuristic_search.grid_shortest_path_search(t56, (6, 6), (48, 48), method="astar", heuristic_weight=1.0)
bug_cmax = greedy_heuristic_search.grid_shortest_path_search(t56, (6, 6), (48, 48), method="astar", heuristic_weight=c_max / c_min)
assert bug_cmax["total_cost"] > opt_route["total_cost"] + 5.0

# (b) Buggy 8-neighbor A* mistakenly using Manhattan distance |dr| + |dc| instead of Euclidean hypot(dr, dc):
import heapq
def buggy_diagonal_astar_manhattan(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> float:
    h, w = grid.shape
    c0 = float(np.min(grid))
    s2 = math.sqrt(2.0)
    moves = [(-1,0,1.0),(1,0,1.0),(0,-1,1.0),(0,1,1.0),(-1,-1,s2),(-1,1,s2),(1,-1,s2),(1,1,s2)]
    g = np.full((h, w), math.inf)
    closed = np.zeros((h, w), dtype=bool)
    g[start] = 0.0
    pq = [(c0 * (abs(goal[0] - start[0]) + abs(goal[1] - start[1])), start[0], start[1])]
    while pq:
        _, r, c = heapq.heappop(pq)
        if closed[r, c]:
            continue
        closed[r, c] = True
        if (r, c) == goal:
            return float(g[r, c])
        for dr, dc, slen in moves:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not closed[nr, nc]:
                ng = g[r, c] + slen * float(grid[nr, nc])
                if ng < g[nr, nc] - 1e-13:
                    g[nr, nc] = ng
                    h_bad = c0 * (abs(goal[0] - nr) + abs(goal[1] - nc))  # BUG: 2.0 > sqrt(2) on diagonals
                    heapq.heappush(pq, (ng + h_bad, nr, nc))
    return math.inf

# Corridor benchmark: direct horizontal path has slight penalty (1.28), whereas diagonal detour costs 1.00 * sqrt(2):
g_diag_trap = np.ones((15, 15), dtype=float)
g_diag_trap[7, 1:14] = 1.28  # Direct horizontal row r=7 has mild mud; diagonal bypass uses clean 1.00 cells
c_true_8 = greedy_heuristic_search.grid_shortest_path_search(g_diag_trap, (7, 0), (7, 14), method="astar", allow_diagonal=True)["total_cost"]
c_bug_manh = buggy_diagonal_astar_manhattan(g_diag_trap, (7, 0), (7, 14))
assert c_bug_manh > c_true_8 + 0.3

print(f"(a) Inadmissible c_max scaling : True Optimal = {opt_route['total_cost']:.2f} vs. c_max Bug = {bug_cmax['total_cost']:.2f} (+{bug_cmax['total_cost'] - opt_route['total_cost']:.2f} penalty)")
print(f"(b) Manhattan on 8-neighbor    : True Optimal = {c_true_8:.4f} vs. Manhattan-Heuristic Bug = {c_bug_manh:.4f} (missed diagonal bypass)")''',
        "ex2_explain": r'''**Explanation.** On 8-neighbor grids, moving diagonally by $(\pm 1, \pm 1)$ decreases Manhattan distance $|\Delta r| + |\Delta c|$ by $2 c_{\min}$ while costing as little as $\sqrt{2}\, c_{\min} \approx 1.414\, c_{\min}$. That $41.4\%$ heuristic overestimate penalizes off-axis diagonal detours around mud/ridges, causing $A^*$ to pop the goal prematurely along a suboptimal axis-aligned route.''',
        "ex3_problem": r'''Implement `multi_waypoint_terrain_planner(cost_grid, depot, waypoints)` combining pairwise 8-neighbor admissible $A^*$ shortest paths with exact **Held–Karp subset DP** ($\mathcal{O}(K^2 2^K)$) to route an autonomous rover from `depot` through $K = 6$ geological targets and back to `depot`. Verify exact cost agreement against all $6! = 720$ permutations and compare against greedy Nearest-Neighbor.''',
        "ex3_code": r'''heading("Exercise 3: Implement it yourself — multi-waypoint rover terrain tour (A* + Held-Karp DP)")
import itertools

def multi_waypoint_terrain_planner(
    cost_grid: np.ndarray,
    depot: tuple[int, int],
    waypoints: list[tuple[int, int]],
) -> dict:
    """Compute exact minimum-energy closed rover tour over terrain via pairwise 8-neighbor A* + Held-Karp DP."""
    nodes = [depot] + list(waypoints)
    n = len(nodes)  # n = K + 1 (node 0 is depot, 1..K are waypoints)
    dist = np.zeros((n, n), dtype=float)
    seg_paths: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            res = greedy_heuristic_search.grid_shortest_path_search(
                cost_grid, nodes[i], nodes[j], method="astar", allow_diagonal=True
            )
            dist[i, j] = res["total_cost"]
            seg_paths[(i, j)] = res["path"]

    k = len(waypoints)
    full_mask = (1 << k) - 1
    # dp[mask, last] where last in 0..k-1 corresponds to node (last + 1):
    dp = np.full((1 << k, k), math.inf)
    parent = np.full((1 << k, k), -1, dtype=int)
    for j in range(k):
        dp[1 << j, j] = dist[0, j + 1]

    for mask in range(1, full_mask + 1):
        for j in range(k):
            if not ((mask >> j) & 1):
                continue
            prev_mask = mask ^ (1 << j)
            if prev_mask == 0:
                continue
            for i in range(k):
                if (prev_mask >> i) & 1:
                    cand = dp[prev_mask, i] + dist[i + 1, j + 1]
                    if cand < dp[mask, j]:
                        dp[mask, j] = cand
                        parent[mask, j] = i

    best_cost = math.inf
    best_last = -1
    for j in range(k):
        tot = dp[full_mask, j] + dist[j + 1, 0]
        if tot < best_cost:
            best_cost = tot
            best_last = j

    order_wp = []
    cur_m, cur_j = full_mask, best_last
    while cur_j != -1:
        order_wp.append(cur_j + 1)
        nxt_j = int(parent[cur_m, cur_j])
        cur_m ^= (1 << cur_j)
        cur_j = nxt_j
    order_wp.reverse()
    tour_nodes = [0] + order_wp + [0]

    stitched: list[tuple[int, int]] = []
    for a, b in zip(tour_nodes[:-1], tour_nodes[1:]):
        seg = seg_paths[(a, b)]
        stitched.extend(seg if not stitched else seg[1:])

    return {"tour_order": tour_nodes, "total_cost": float(best_cost), "dist_matrix": dist, "full_grid_path": stitched}

terr_rv = constants_benchmarks.make_topographic_terrain(nx=56, ny=56, seed=42)
cg_rv = terr_rv["cost_grid"]
depot_rv = (8, 8)
wps_rv = [(42, 10), (14, 46), (48, 44), (10, 28), (44, 28), (28, 50)]

plan = multi_waypoint_terrain_planner(cg_rv, depot_rv, wps_rv)
dmat = plan["dist_matrix"]

# 1. Verify Held-Karp exactness against all 6 = 720 permutations:
bf_min = min(
    dmat[0, perm[0]] + sum(dmat[perm[idx], perm[idx + 1]] for idx in range(5)) + dmat[perm[-1], 0]
    for perm in itertools.permutations(range(1, 7))
)
assert np.isclose(plan["total_cost"], bf_min, atol=1e-11)

# 2. Compare against Greedy Nearest-Neighbor tour from depot:
unvis = set(range(1, 7))
cur = 0
nn_cost = 0.0
while unvis:
    nxt = min(unvis, key=lambda j: dmat[cur, j])
    nn_cost += dmat[cur, nxt]
    cur = nxt
    unvis.remove(nxt)
nn_cost += dmat[cur, 0]
assert plan["total_cost"] < nn_cost - 5.0

print(f"Optimal Rover Tour Order  : {plan['tour_order']} ({len(plan['full_grid_path'])} terrain cells)")
print(f"Held-Karp Exact Tour Cost : {plan['total_cost']:.4f} (720-permutation oracle = {bf_min:.4f})")
print(f"Greedy Nearest-Neighbor   : {nn_cost:.4f} (Held-Karp saves {nn_cost - plan['total_cost']:.2f} energy units)")

fp = np.array(plan["full_grid_path"])
pts_all = np.array([depot_rv] + wps_rv)
fig, ax = plt.subplots(figsize=(7.0, 4.7))
ax.imshow(terr_rv["elevation_m"], origin="lower", cmap="terrain")
ax.plot(fp[:, 1], fp[:, 0], lw=2.2, color="#19D3C5", label=f"Optimal rover tour (cost = {plan['total_cost']:.1f})")
ax.scatter(pts_all[1:, 1], pts_all[1:, 0], s=65, c="#C0392B", edgecolors="black", zorder=5, label="6 science targets")
ax.scatter([depot_rv[1]], [depot_rv[0]], s=95, marker="*", c="#F2C744", edgecolors="black", zorder=6, label="Rover depot")
ax.set_xlabel("Column $c$")
ax.set_ylabel("Row $r$")
ax.set_title("Rover tour: A* legs ordered by Held-Karp")
ax.grid(False)
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
plt.show()''',
        "ex3_takeaway": r'''**Summary.** The problem splits into two parts: pairwise $A^*$ searches reduce the $56 \times 56$ terrain to a $7 \times 7$ table of exact energies between the depot and the targets, and Held–Karp dynamic programming orders the visits. The tour cost, 283.45, equals the best of all 720 permutations and is 35.05 units below the nearest-neighbour tour.''',
    },
    {
        "num": r'''10''',
        "slug": r'''10_problem_reduction_knuth_algorithm_x_exact_cover_synthesis''',
        "title": r'''10. Problem reduction: exact cover with Algorithm X''',
        "hook": r'''Suppose Monday brings a sensor-zone fault-isolation puzzle, Wednesday brings a partial experimental-design Latin square, and Friday brings a VLSI geometric placement or Sudoku constraint problem. One could write three backtracking solvers from scratch; alternatively, all three problems can be translated into **exact cover** and solved by Knuth's (2000) **Algorithm X**. This is **Mental Move #19, Compile New Constraints into Exact Cover**: express every 'must-happen-once' rule as a **primary element**, every 'at-most-once' mutex rule as a **secondary element**, and let **minimum-remaining-values (MRV)** branching prune the search tree. In this lecture, you will master `reductions_constraints.exact_cover_algorithm_x`, recover the OEIS $N$-Queens sequence via `reduce_n_queens_to_exact_cover`, complete partial experimental blocks via `reduce_latin_square_completion`, and quantify the power of MRV column selection.''',
        "objectives": [
            r'''Formulate Exact Cover ($\mathbf{A}\mathbf{x} = \mathbf{1},\; \mathbf{x} \in \{0,1\}^M$) and execute Knuth's Algorithm X (`reductions_constraints.exact_cover_algorithm_x`) on canonical set-partitioning benchmarks.''',
            r'''Distinguish primary ('covered exactly once') from secondary ('covered at most once') constraints in Generalized Exact Cover (`reduce_n_queens_to_exact_cover`).''',
            r'''Compile multi-rule combinatorial designs such as $N\times N$ Latin squares (`reduce_latin_square_completion`) and Sudoku into pure 0-1 incidence matrices without modifying a line of the solver.''',
            r'''Prove and benchmark why Knuth's S-heuristic (Minimum Remaining Values, MRV) reduces backtracking node expansions by orders of magnitude compared to fixed column ordering.''',
        ],
        "sec1_md": r'''## 1. Exact Cover & Knuth's Algorithm X: One Engine for Exact Partitioning

Given a finite universe of **primary elements** $\mathcal{U}_P$ and a collection of candidate subsets $\{S_k \subseteq \mathcal{U}_P\}_{k=1}^M$, the **Exact Cover Problem** asks for a subcollection of subsets that partitions $\mathcal{U}_P$—covering every primary element **once and only once**. Stacking subsets as rows of a binary matrix $\mathbf{A} \in \{0, 1\}^{M \times |\mathcal{U}_P|}$, we seek $\mathbf{x} \in \{0, 1\}^M$ such that:

$$\mathbf{A}^\top \mathbf{x} = \mathbf{1}_{|\mathcal{U}_P|} \qquad \text{(every primary column has column sum } 1\text{)} \tag{1.1}$$

Knuth's **Algorithm X** solves Equation (1.1) recursively:
1. If $\mathcal{U}_P = \emptyset$, record the current subset selection as an exact cover.
2. **MRV Branching (S-heuristic):** Pick an uncovered primary column $e^* \in \mathcal{U}_P$ covered by the **fewest** remaining active rows (if $0$ rows cover $e^*$, backtrack immediately).
3. For each candidate row $k$ covering $e^*$, include $k$, delete all columns in $S_k$ **and** every competing row sharing any element with $S_k$, and recurse.''',
        "demo1_code": r'''heading("Demonstration 1: Knuth's (2000) canonical {1..7} trace and sensor-zone partitioning")
mm19 = [m for m in constants_benchmarks.MENTAL_MOVES_DB if m["id"] == 19][0]
print(f"Mental Move #{mm19['id']} ({mm19['name']}): {mm19['invariant']}")

# 1. Donald Knuth's (2000) 'Dancing Links' paper exact example on universe {1, 2, 3, 4, 5, 6, 7}:
knuth_u = [1, 2, 3, 4, 5, 6, 7]
knuth_subs = {
    "A": [1, 4, 7],
    "B": [1, 4],
    "C": [4, 5, 7],
    "D": [3, 5, 6],
    "E": [2, 3, 6, 7],
    "F": [2, 7],
}
res_knuth = reductions_constraints.exact_cover_algorithm_x(knuth_u, knuth_subs)
assert res_knuth["solution_count"] == 1
assert sorted(res_knuth["solutions"][0]) == ["B", "D", "F"]  # {1,4} U {3,5,6} U {2,7} = {1..7}!

# 2. Engineering reduction: Partitioning 8 reactor monitoring zones across non-interfering sensor modules:
zones = [f"Z{i}" for i in range(1, 9)]
radio_channels = ["CH_alpha", "CH_beta", "CH_gamma", "CH_delta"]  # Secondary mutex: at most 1 module per channel
sensor_modules = {
    "Mod_NorthA": ["Z1", "Z2", "Z5", "CH_alpha"],
    "Mod_NorthB": ["Z1", "Z2", "CH_beta"],
    "Mod_EastA":  ["Z3", "Z4", "CH_beta"],
    "Mod_EastB":  ["Z3", "Z4", "Z6", "CH_alpha"],
    "Mod_SouthA": ["Z5", "Z7", "Z8", "CH_gamma"],
    "Mod_SouthB": ["Z6", "Z7", "Z8", "CH_delta"],
    "Mod_WestA":  ["Z5", "Z6", "CH_gamma"],
    "Mod_Core":   ["Z7", "Z8", "CH_delta"],
}
res_sens = reductions_constraints.exact_cover_algorithm_x(zones, sensor_modules, secondary_elements=radio_channels)
assert res_sens["solution_count"] == 2
for sol in res_sens["solutions"]:
    covered_z = [e for k in sol for e in sensor_modules[k] if e.startswith("Z")]
    used_ch = [e for k in sol for e in sensor_modules[k] if e.startswith("CH_")]
    assert sorted(covered_z) == sorted(zones)              # Every zone covered ONCE
    assert len(used_ch) == len(set(used_ch))               # Every radio channel used AT MOST ONCE

print(f"Knuth {{1..7}} exact cover : {res_knuth['solutions']} found in {res_knuth['search_nodes']} search nodes")
print(f"Reactor sensor deployments : {res_sens['solutions']} (verified zero zone overlap & zero radio collisions)")

# Visualize Knuth's binary incidence matrix A and highlight exact-cover rows B, D, F:
row_names = list(knuth_subs.keys())
inc_mat = np.zeros((len(row_names), len(knuth_u)), dtype=int)
for r_i, rk in enumerate(row_names):
    for elem in knuth_subs[rk]:
        inc_mat[r_i, elem - 1] = 2 if rk in ("B", "D", "F") else 1

fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.imshow(inc_mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=2)
ax.set_xticks(range(7))
ax.set_xticklabels([str(x) for x in knuth_u])
ax.set_yticks(range(len(row_names)))
ax.set_yticklabels([f"{rk} {'<- COVER' if rk in ('B','D','F') else ''}" for rk in row_names])
ax.set_xlabel(r"Primary universe element $e \in \{1..7\}$")
ax.set_ylabel("Candidate subset")
ax.set_title("Knuth's example: rows B, D and F cover every column once")
ax.grid(False)
plt.show()''',
        "post1_sec2_md": r'''**What Demonstration 1 shows.** Column `1` is covered only by `A` and `B` (branching factor `2`), so the first decision considers two of the six rows, and the whole search takes 5 nodes.

---

## 2. Primary vs. Secondary Constraints: Compiling $N$-Queens (`reduce_n_queens_to_exact_cover`)

How do you place $N$ non-attacking queens on an $N \times N$ board without writing a custom chessboard solver? Look at the constraints on placing a queen at $(r, c)$:
- **Primary constraints ($2N$ columns, covered *exactly once*):** Every row `R0..R{N-1}` must hold a queen, and every column `C0..C{N-1}` must hold a queen.
- **Secondary constraints ($4N - 2$ diagonals, covered *at most once*):** Each $(r - c)$ diagonal and $(r + c)$ anti-diagonal can hold $0$ or $1$ queen—many diagonals remain empty ($2N - 1 > N$).

$$\text{Row } Q(r, c) \;=\; \big\{\underbrace{R_r,\; C_c}_{\text{primary (exact 1)}},\; \underbrace{D^+_{r-c},\; D^-_{r+c}}_{\text{secondary }(\leq 1)}\big\} \tag{2.1}$$''',
        "demo2_code": r'''heading("Demonstration 2: Compiling N-queens into generalized exact cover (OEIS A000170)")
oeis_a000170 = [1, 0, 0, 2, 10, 4, 40, 92]  # Exact N-Queens counts for N = 1..8
counts_nq = []
nodes_nq = []

for n_val in range(1, 9):
    nq_res = reductions_constraints.reduce_n_queens_to_exact_cover(n_val, max_solutions=500)
    counts_nq.append(nq_res["solution_count"])
    nodes_nq.append(nq_res["search_nodes"])

assert counts_nq == oeis_a000170

# Extract and verify one 8-Queens solution board:
sol8 = reductions_constraints.reduce_n_queens_to_exact_cover(8, max_solutions=1)["solutions"][0]
board8 = np.zeros((8, 8), dtype=int)
rc_list = []
for tok in sol8:
    r_s, c_s = tok.strip("Q()").split(",")
    ri, ci = int(r_s), int(c_s)
    board8[ri, ci] = 1
    rc_list.append((ri, ci))

assert np.all(np.sum(board8, axis=0) == 1) and np.all(np.sum(board8, axis=1) == 1)
assert len({r - c for r, c in rc_list}) == 8 and len({r + c for r, c in rc_list}) == 8

print("N = 1..8 Exact Cover solutions :", counts_nq, "(100% match with OEIS A000170)")
print("N = 1..8 Algorithm X nodes     :", nodes_nq)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.8))
checker = (np.arange(8)[:, None] + np.arange(8)[None, :]) % 2
ax1.imshow(checker, cmap="Greys", vmin=-0.5, vmax=2.0)
for ri, ci in rc_list:
    ax1.scatter([ci], [ri], s=180, marker="*", c="#C0392B", edgecolors="black", zorder=5)
ax1.set_title("First 8-queens solution")
ax1.set_xlabel("Column $c$")
ax1.set_ylabel("Row $r$")
ax1.grid(False)

ns_arr = np.arange(1, 9)
ax2.bar(ns_arr, counts_nq, color="#2166AC", width=0.6)
ax2.set_xticks(ns_arr)
ax2.set_xlabel("Board dimension $N$")
ax2.set_ylabel("Exact distinct solutions")
ax2.set_title("Number of solutions (OEIS A000170)")
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''**What Demonstration 2 shows.** No `abs(r1 - r2) == abs(c1 - c2)` check is written: the secondary diagonal sets `D1_{r-c}` and `D2_{r+c}` turned geometric queen attacks into pure set disjointness.

---

## 3. Compiling Partial Latin Squares for Experimental Design (`reduce_latin_square_completion`)

In industrial Taguchi / ANOVA experimental design and multi-wavelength optical switching, an $N \times N$ **Latin Square** assigns each treatment $v \in \{1,\dots,N\}$ once per row and once per column. How do we compile a partially filled $N \times N$ table into Exact Cover? Every assignment `(r, c) = v` simultaneously satisfies **three** primary obligations out of $3N^2$ total columns:
1. `cell(r, c)`: cell $(r, c)$ receives *exactly one* symbol ($N^2$ columns).
2. `row(r, v)`: row $r$ contains symbol $v$ *exactly once* ($N^2$ columns).
3. `col(c, v)`: column $c$ contains symbol $v$ *exactly once* ($N^2$ columns).

Pre-filled experimental clues restrict cell $(r, c)$ to emit `1` row instead of $N$ rows.''',
        "demo3_code": r'''heading("Demonstration 3: Completing 6x6 partial experimental-design Latin squares")
partial_6x6 = np.array([
    [1, 0, 3, 0, 5, 0],
    [0, 3, 0, 5, 0, 1],
    [3, 0, 5, 0, 1, 0],
    [0, 5, 0, 1, 0, 3],
    [5, 0, 1, 0, 3, 0],
    [0, 1, 0, 3, 0, 5],
], dtype=int)

lat_res = reductions_constraints.reduce_latin_square_completion(partial_6x6, max_solutions=200)
assert lat_res["solution_count"] == 144  # Two independent 3x3 Latin squares on {2, 4, 6}: 12^2 = 144

g0 = lat_res["completed_grids"][0]
# Verify every pre-assigned clue is preserved and every row & column is a permutation of {1..6}:
mask_clue = partial_6x6 > 0
assert np.array_equal(g0[mask_clue], partial_6x6[mask_clue])
for idx in range(6):
    assert sorted(g0[idx, :].tolist()) == [1, 2, 3, 4, 5, 6]
    assert sorted(g0[:, idx].tolist()) == [1, 2, 3, 4, 5, 6]

print(f"6x6 partial block design solutions found : {lat_res['solution_count']} (explored only {lat_res['search_nodes']} search nodes)")
print("Completed Latin Square #1:\n", g0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.7))
for ax, mat, ttl in [(ax1, partial_6x6, "Given clues (dot = open cell)"), (ax2, g0, "Completed Latin square")]:
    ax.imshow(mat, cmap="Pastel1", vmin=0, vmax=6)
    for r in range(6):
        for c in range(6):
            val_str = "." if mat[r, c] == 0 else str(mat[r, c])
            ax.text(c, r, val_str, ha="center", va="center", fontsize=11, fontweight="bold")
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_title(ttl)
    ax.grid(False)
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''**What Demonstration 3 shows.** An unconstrained $6 \times 6$ grid has $6^{18} \approx 1.0 \times 10^{14}$ ways to fill its 18 blank cells, yet Algorithm X finds all 144 completions, and shows that there are no others, in `1,150` search nodes. The count can be checked by hand: the blank cells form two independent $3 \times 3$ Latin squares on the symbols $\{2, 4, 6\}$ (even rows with odd columns, odd rows with even columns), and there are $3! \cdot 2! = 12$ Latin squares of order 3, so $12^2 = 144$.

---

## 4. Why MRV Branching Reduces the Search Tree

What happens if we turn **off** Knuth's MRV heuristic and instead branch on uncovered primary columns in arbitrary lexicographic order? If the first uncovered column has 6 candidate options while another uncovered column already has **0** options (a dead end) or **1** forced option (unit propagation), blind fixed-order branching multiplies that dead end by $6\times$ at every level.''',
        "demo4_code": r'''heading("Demonstration 4: MRV (minimum remaining values) against fixed-column branching")
def fixed_order_exact_cover_nodes(primary_elements: list, subsets: dict[str, list], max_solutions: int = 50) -> tuple[int, int]:
    """Algorithm X WITHOUT MRV: always branches on the first uncovered primary element in list order."""
    elem_to_keys = {e: set() for e in primary_elements}
    sub_sets = {k: set(v) for k, v in subsets.items()}
    for k, s in sub_sets.items():
        for e in s:
            if e in elem_to_keys:
                elem_to_keys[e].add(k)
    sols = [0]
    nodes = [0]

    def _dfs(uncov: list, active: set[str]) -> None:
        if sols[0] >= max_solutions:
            return
        nodes[0] += 1
        if not uncov:
            sols[0] += 1
            return
        e = uncov[0]  # Blind fixed choice: ignores dead ends or unit-forced columns elsewhere
        cands = sorted(k for k in elem_to_keys[e] if k in active)
        for k in cands:
            cov = sub_sets[k]
            conf = set()
            for x in cov:
                if x in elem_to_keys:
                    conf |= elem_to_keys[x]
            _dfs([u for u in uncov if u not in cov], active - conf)
            if sols[0] >= max_solutions:
                return

    _dfs(list(primary_elements), set(sub_sets.keys()))
    return sols[0], nodes[0]

# Compare MRV vs. Fixed-Order across 5x5 Latin-square clue densities (putting clues in bottom rows so top cells branch blindly):
clue_benchmarks = []
base_5 = np.array([
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 3, 4, 5],
    [4, 5, 1, 2, 3],
    [5, 1, 2, 3, 4],
], dtype=int)
# Also test a 4x4 grid with a bottom-row contradiction (two 3s, zero 4s in row 3) where fixed-order blindly explores top rows first:
infeas_4 = np.zeros((4, 4), dtype=int)
infeas_4[3, :] = [1, 2, 3, 3]  # Row 3 has no candidate for symbol 4

def build_latin_instance(grid: np.ndarray):
    n = grid.shape[0]
    prim = (
        [f"cell({r},{c})" for r in range(n) for c in range(n)]
        + [f"row({r},{v})" for r in range(n) for v in range(1, n + 1)]
        + [f"col({c},{v})" for c in range(n) for v in range(1, n + 1)]
    )
    subs = {}
    for r in range(n):
        for c in range(n):
            vs = [int(grid[r, c])] if grid[r, c] > 0 else list(range(1, n + 1))
            for v in vs:
                subs[f"({r},{c})={v}"] = [f"cell({r},{c})", f"row({r},{v})", f"col({c},{v})"]
    return prim, subs

cases_mrv = [
    ("4x4, sparse clues", np.array([[0,0,0,0],[0,0,0,0],[3,4,1,2],[4,3,2,1]])),
    ("5x5, clues at the bottom", base_5),
    ("4x4, contradictory clues", infeas_4),
]

labels_b, mrv_n, fix_n = [], [], []
for name_c, g_c in cases_mrv:
    pr_c, sb_c = build_latin_instance(g_c)
    r_mrv = reductions_constraints.exact_cover_algorithm_x(pr_c, sb_c, max_solutions=50)
    s_fix, n_fix = fixed_order_exact_cover_nodes(pr_c, sb_c, max_solutions=50)
    assert r_mrv["solution_count"] == s_fix
    labels_b.append(name_c)
    mrv_n.append(r_mrv["search_nodes"])
    fix_n.append(n_fix)
    print(f"{name_c:25s}: Solutions = {s_fix:2d} | MRV Nodes = {r_mrv['search_nodes']:4d} vs. Fixed-Column Nodes = {n_fix:6d} ({n_fix / r_mrv['search_nodes']:6.1f}x speedup)")

assert fix_n[1] > 10 * mrv_n[1]
assert mrv_n[2] <= 5 and fix_n[2] > 3000  # MRV unit-propagates forced clues and aborts in 4 nodes vs. 3,593

x_pos = np.arange(len(labels_b))
fig, ax = plt.subplots(figsize=(7.4, 4.0))
ax.bar(x_pos - 0.18, fix_n, width=0.35, color="#C0392B", label="Fixed-column ordering (no MRV)")
ax.bar(x_pos + 0.18, mrv_n, width=0.35, color="#2166AC", label="Knuth Algorithm X (MRV S-heuristic)")
ax.set_yscale("log")
ax.set_xticks(x_pos)
ax.set_xticklabels(labels_b)
ax.set_ylabel("Search tree nodes visited (log scale)")
ax.set_title("Search nodes with and without MRV branching")
ax.legend(fontsize=8.5)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

Look at `4x4, contradictory clues` in Demonstration 4: fixed-order branching explores `3,593` nodes near the top of the board before it meets the contradiction at the bottom, whereas MRV takes the forced clues first and finds the column with `0` candidates after `4` nodes. This is the fail-first principle of constraint satisfaction: since every primary constraint must be satisfied eventually, take the tightest one now. We inspect `exact_cover_algorithm_x` and verify a clean standalone solver.''',
        "inside_code": r'''heading("Inside the algorithm: reductions_constraints.exact_cover_algorithm_x")
print(show_source(reductions_constraints.exact_cover_algorithm_x))

def naive_fixed_column_exact_cover(
    primary_elements: list,
    subsets: dict[str, list],
    secondary_elements: list | None = None,
    max_solutions: int = 100,
) -> dict:
    """Reference Generalized Exact Cover solver using lexicographic (non-MRV) primary branching."""
    prim_sorted = sorted(set(primary_elements), key=str)
    all_valid = set(prim_sorted) | (set() if secondary_elements is None else set(secondary_elements))
    sub_sets = {k: set(v) for k, v in subsets.items()}
    elem_to_keys = {e: set() for e in all_valid}
    for k, s in sub_sets.items():
        for e in s:
            elem_to_keys[e].add(k)

    solutions: list[list[str]] = []
    nodes = [0]

    def _solve(uncov_prim: set, active_keys: set[str], chosen: list[str]) -> None:
        if len(solutions) >= max_solutions:
            return
        nodes[0] += 1
        if not uncov_prim:
            solutions.append(list(chosen))
            return
        # Pick lexicographically first uncovered primary element (NO MRV):
        e_pick = min(uncov_prim, key=str)
        cands = sorted(k for k in elem_to_keys[e_pick] if k in active_keys)
        for k in cands:
            cov = sub_sets[k]
            conf = set()
            for e in cov:
                conf |= elem_to_keys[e]
            chosen.append(k)
            _solve(uncov_prim - cov, active_keys - conf, chosen)
            chosen.pop()

    _solve(set(prim_sorted), set(sub_sets.keys()), [])
    return {"solutions": solutions, "solution_count": len(solutions), "search_nodes": nodes[0]}

# Verify exact solution-set equivalence on N-Queens (N = 6) while comparing search nodes:
prim6 = [f"R{r}" for r in range(6)] + [f"C{c}" for c in range(6)]
sec6 = [f"D1_{d}" for d in range(-5, 6)] + [f"D2_{s}" for s in range(11)]
subs6 = {f"Q({r},{c})": [f"R{r}", f"C{c}", f"D1_{r-c}", f"D2_{r+c}"] for r in range(6) for c in range(6)}

mrv_q6 = reductions_constraints.exact_cover_algorithm_x(prim6, subs6, secondary_elements=sec6, max_solutions=100)
lex_q6 = naive_fixed_column_exact_cover(prim6, subs6, secondary_elements=sec6, max_solutions=100)

set_mrv = {tuple(sorted(s)) for s in mrv_q6["solutions"]}
set_lex = {tuple(sorted(s)) for s in lex_q6["solutions"]}
assert set_mrv == set_lex and len(set_mrv) == 4
assert mrv_q6["search_nodes"] < lex_q6["search_nodes"]
print(f"6-Queens exact solution parity verified (4 solutions): MRV = {mrv_q6['search_nodes']} nodes vs. Lexicographic = {lex_q6['search_nodes']} nodes")''',
        "check_code": r'''heading("Self-check for the exercises")
assert sorted(res_knuth["solutions"][0]) == ["B", "D", "F"]
assert counts_nq == [1, 0, 0, 2, 10, 4, 40, 92]
assert lat_res["solution_count"] == 144
assert mrv_n[2] <= 5 and fix_n[2] > 3000
print("All checks passed.")''',
        "ex1_problem": r'''Compile $1\times 2$ domino and 3-cell L-tromino tilings of $4\times 4$ boards into `exact_cover_algorithm_x`. Verify (a) Kasteleyn's exact count of `36` domino tilings on $4\times 4$, (b) `0` domino tilings when opposite same-color corners `(0,0)` and `(3,3)` are deleted vs. `>0` when `(0,0)` and `(0,3)` are deleted, and (c) exact L-tromino tilability of all 16 single-defect $4\times 4$ boards.''',
        "ex1_code": r'''heading("Exercise 1: Domino and L-tromino exact cover + mutilated checkerboard parity invariant")
def build_domino_exact_cover(n_rows: int, n_cols: int, forbidden: set[tuple[int, int]] | None = None) -> dict:
    forb = set() if forbidden is None else set(forbidden)
    cells = [(r, c) for r in range(n_rows) for c in range(n_cols) if (r, c) not in forb]
    subs: dict[str, list] = {}
    for r, c in cells:
        if (r, c + 1) in cells:
            subs[f"H({r},{c})"] = [(r, c), (r, c + 1)]
        if (r + 1, c) in cells:
            subs[f"V({r},{c})"] = [(r, c), (r + 1, c)]
    return reductions_constraints.exact_cover_algorithm_x(cells, subs, max_solutions=200)

# (a) Intact 4x4 domino tilings == Kasteleyn (1961) closed-form analytical formula (36):
kast_4x4 = 1.0
for j in range(1, 3):
    for k in range(1, 3):
        kast_4x4 *= 4.0 * math.cos(j * math.pi / 5.0) ** 2 + 4.0 * math.cos(k * math.pi / 5.0) ** 2
dom_intact = build_domino_exact_cover(4, 4)
assert int(round(kast_4x4)) == 36 and dom_intact["solution_count"] == 36

# (b) Mutilated 4x4 board: removing same-color corners (0,0) and (3,3) leaves 6 even-parity and 8 odd-parity cells
cells_same = [(r, c) for r in range(4) for c in range(4) if (r, c) not in {(0, 0), (3, 3)}]
white_cnt = sum(1 for r, c in cells_same if (r + c) % 2 == 0)
black_cnt = sum(1 for r, c in cells_same if (r + c) % 2 == 1)
assert white_cnt == 6 and black_cnt == 8  # Every domino covers 1 white + 1 black -> impossible

dom_mutilated_same = build_domino_exact_cover(4, 4, forbidden={(0, 0), (3, 3)})
dom_mutilated_opp = build_domino_exact_cover(4, 4, forbidden={(0, 0), (0, 3)})
assert dom_mutilated_same["solution_count"] == 0
assert dom_mutilated_opp["solution_count"] > 0

# (c) Golomb's L-tromino theorem: every 2^k x 2^k board missing ANY 1 cell can be tiled by L-trominoes
l_orientations = [
    [(0, 0), (0, 1), (1, 0)],
    [(0, 0), (0, 1), (1, 1)],
    [(0, 0), (1, 0), (1, 1)],
    [(0, 1), (1, 0), (1, 1)],
]
for r_def in range(4):
    for c_def in range(4):
        active_cells = [(r, c) for r in range(4) for c in range(4) if (r, c) != (r_def, c_def)]
        cell_set = set(active_cells)
        t_subs = {}
        for r in range(3):
            for c in range(3):
                for o_i, offsets in enumerate(l_orientations):
                    tri = [(r + dr, c + dc) for dr, dc in offsets]
                    if all(pt in cell_set for pt in tri):
                        t_subs[f"L{o_i}({r},{c})"] = tri
        res_t = reductions_constraints.exact_cover_algorithm_x(active_cells, t_subs, max_solutions=10)
        assert res_t["solution_count"] >= 1

print(f"Intact 4x4 domino tilings          : {dom_intact['solution_count']} (Kasteleyn analytical formula = {kast_4x4:.1f})")
print(f"Mutilated same-color (0,0)&(3,3)   : {dom_mutilated_same['solution_count']} solutions (W={white_cnt}, B={black_cnt} parity obstruction)")
print(f"Mutilated opposite-color (0,0)&(0,3): {dom_mutilated_opp['solution_count']} solutions")
print("Golomb L-tromino tilability verified across all 16 single-cell defect positions on 4x4")''',
        "ex1_explain": r'''**Explanation.** Coloring cell $(r, c)$ by $(r + c) \bmod 2$ forces every $1 \times 2$ domino to cover **one white and one black cell** ($\Delta(W - B) = 0$). Deleting opposite corners `(0,0)` and `(3,3)` removes two white cells ($0 + 0$ and $3 + 3$ are both even), leaving 6 white and 8 black cells. Seven dominoes would have to cover 7 white cells, so no tiling exists.''',
        "ex2_problem": r'''Verify all `ValueError` input guards on `exact_cover_algorithm_x`, `reduce_n_queens_to_exact_cover`, and `reduce_latin_square_completion`, then demonstrate (a) why making $N$-Queens diagonals *primary* constraints returns `0` solutions for all $N \geq 2$, and (b) how omitting `cell(r,c)` constraints in Latin-square reduction produces multi-symbol cell collisions.''',
        "ex2_code": r'''heading("Exercise 2: Failure-mode audit — guards, primary-diagonal bug and missing cell constraints")
# 0. Input guard checks:
caught = 0
for bad_fn in [
    lambda: reductions_constraints.exact_cover_algorithm_x([1, 2], {"A": [1]}, max_solutions=0),
    lambda: reductions_constraints.exact_cover_algorithm_x([1, 2], {"A": [1]}, secondary_elements=[2]),
    lambda: reductions_constraints.exact_cover_algorithm_x([1, 2], {"A": [1, 99]}),
    lambda: reductions_constraints.reduce_n_queens_to_exact_cover(0),
    lambda: reductions_constraints.reduce_latin_square_completion(np.zeros((1, 1), dtype=int)),
    lambda: reductions_constraints.reduce_latin_square_completion(np.array([[0, 5], [1, 2]])),
]:
    try:
        bad_fn()
    except ValueError:
        caught += 1
assert caught == 6

# (a) Buggy N-Queens reduction: putting diagonals into primary_elements instead of secondary_elements
for n_q in [4, 5, 6, 8]:
    prim_bug = (
        [f"R{r}" for r in range(n_q)]
        + [f"C{c}" for c in range(n_q)]
        + [f"D1_{d}" for d in range(-(n_q - 1), n_q)]
        + [f"D2_{s}" for s in range(2 * n_q - 1)]
    )
    subs_q = {f"Q({r},{c})": [f"R{r}", f"C{c}", f"D1_{r-c}", f"D2_{r+c}"] for r in range(n_q) for c in range(n_q)}
    res_bug = reductions_constraints.exact_cover_algorithm_x(prim_bug, subs_q, max_solutions=10)
    res_ok = reductions_constraints.reduce_n_queens_to_exact_cover(n_q, max_solutions=10)
    assert res_bug["solution_count"] == 0 and res_ok["solution_count"] > 0

# (b) Buggy Latin-square reduction omitting cell(r, c) primary uniqueness constraints:
n_lat = 3
prim_no_cell = [f"row({r},{v})" for r in range(n_lat) for v in range(1, n_lat + 1)] + [f"col({c},{v})" for c in range(n_lat) for v in range(1, n_lat + 1)]
# Fix clues forcing (0,0)=1 AND (0,0)=2 simultaneously if cell(0,0) mutex is forgotten
subs_no_cell = {
    f"({r},{c})={v}": [f"row({r},{v})", f"col({c},{v})"]
    for r in range(n_lat) for c in range(n_lat) for v in range(1, n_lat + 1)
}
res_nc = reductions_constraints.exact_cover_algorithm_x(prim_no_cell, subs_no_cell, max_solutions=200)
# Find a 'solution' that stacked MULTIPLE values into the same cell (r, c) while leaving another cell empty
corrupted = [
    sol for sol in res_nc["solutions"]
    if len({tok.split("=")[0] for tok in sol}) < n_lat * n_lat
]
assert len(corrupted) > 0

print("Guard checks passed : 6/6 invalid Exact Cover / N-Queens / Latin inputs raised ValueError.")
print("Bug (a) Primary diagonals on 8-Queens : 0 solutions (2*8 - 1 = 15 diagonals cannot all hold 1 of 8 queens)")
print(f"Bug (b) Omitting cell(r,c) on 3x3     : Produced {len(corrupted)} corrupted grids stacking multiple symbols in one cell (e.g. {corrupted[0][:4]})")''',
        "ex2_explain": r'''**Explanation.** (a) An $N \times N$ board has $2N - 1$ main diagonals, yet row/column uniqueness allows **at most $N$ queens** on the entire board. Marking diagonals *primary* demands $2N - 1$ queens simultaneously with $N$ queens—an instant pigeonhole contradiction for every $N \geq 2$. (b) Without `cell(r,c)` primary columns, placing `1`, `2`, and `3` all inside `(0,0)`, `(1,1)`, and `(2,2)` while leaving the other 6 cells **blank** satisfies every `row(r,v)` and `col(c,v)` sum.''',
        "ex3_problem": r'''Implement `reduce_mini_sudoku_4x4(clue_grid, max_solutions=300)` compiling $4\times 4$ Mini-Sudoku into **64 primary columns** (`16 cell + 16 row + 16 col + 16 box`) and solving via `exact_cover_algorithm_x`. Verify: (i) an empty $4\times 4$ grid has exactly `288` valid Sudoku completions, (ii) a 6-clue puzzle has two completions and becomes unique (`solution_count == 1`) when a seventh clue is added, and (iii) a box-conflict grid yields `0` solutions.''',
        "ex3_code": r'''heading("Exercise 3: Implement it yourself — compiling 4x4 mini-Sudoku into 64-column exact cover")
def reduce_mini_sudoku_4x4(clue_grid: np.ndarray, max_solutions: int = 300) -> dict:
    """Compile a 4x4 Mini-Sudoku (0 = blank, 1..4 = clue) into 64 Exact Cover primary constraints."""
    g = np.asarray(clue_grid, dtype=int)
    if g.shape != (4, 4) or np.any((g < 0) | (g > 4)):
        raise ValueError("Require (4, 4) integer clue_grid with entries in 0..4.")

    primary = (
        [f"cell({r},{c})" for r in range(4) for c in range(4)]
        + [f"row({r},{v})" for r in range(4) for v in range(1, 5)]
        + [f"col({c},{v})" for c in range(4) for v in range(1, 5)]
        + [f"box({b},{v})" for b in range(4) for v in range(1, 5)]
    )
    assert len(primary) == 64

    subsets: dict[str, list[str]] = {}
    for r in range(4):
        for c in range(4):
            b = 2 * (r // 2) + (c // 2)
            vals = [int(g[r, c])] if g[r, c] > 0 else [1, 2, 3, 4]
            for v in vals:
                subsets[f"({r},{c})={v}"] = [f"cell({r},{c})", f"row({r},{v})", f"col({c},{v})", f"box({b},{v})"]

    res = reductions_constraints.exact_cover_algorithm_x(primary, subsets, max_solutions=max_solutions)
    grids = []
    for sol in res["solutions"]:
        mat = np.zeros((4, 4), dtype=int)
        for tok in sol:
            rc_s, v_s = tok.split("=")
            r_i, c_i = rc_s.strip("()").split(",")
            mat[int(r_i), int(c_i)] = int(v_s)
        grids.append(mat)
    return {"grids": grids, "solution_count": res["solution_count"], "search_nodes": res["search_nodes"]}

# 1. Exact enumerative combinatorics benchmark: empty 4x4 Mini-Sudoku has 4 * 12 = 288 valid grids
all_4x4 = reduce_mini_sudoku_4x4(np.zeros((4, 4), dtype=int), max_solutions=350)
assert all_4x4["solution_count"] == 288

# 2. Under-constrained 6-clue puzzle (2 completions) vs. disambiguated 7-clue unique puzzle (1 completion):
puzzle_two = np.array([
    [1, 2, 3, 0],
    [3, 0, 1, 0],
    [2, 0, 0, 0],
    [0, 0, 0, 0],
], dtype=int)
res_two = reduce_mini_sudoku_4x4(puzzle_two)
assert res_two["solution_count"] == 2  # Exactly 2 symmetric bottom-half completions

puzzle_unique = puzzle_two.copy()
puzzle_unique[3, 3] = 1
res_uniq = reduce_mini_sudoku_4x4(puzzle_unique)
assert res_uniq["solution_count"] == 1
sol_u = res_uniq["grids"][0]
for i in range(4):
    assert sorted(sol_u[i, :].tolist()) == [1, 2, 3, 4]
    assert sorted(sol_u[:, i].tolist()) == [1, 2, 3, 4]
for br in (0, 2):
    for bc in (0, 2):
        assert sorted(sol_u[br : br + 2, bc : bc + 2].ravel().tolist()) == [1, 2, 3, 4]

# 3. Box-conflict invalid puzzle (valid Latin clues, but two 1s inside top-left 2x2 box):
bad_box = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
], dtype=int)
assert reduce_mini_sudoku_4x4(bad_box)["solution_count"] == 0

print(f"Total valid 4x4 Mini-Sudoku boards : {all_4x4['solution_count']} (exact combinatorics = 288)")
print(f"7-clue unique puzzle solved in     : {res_uniq['search_nodes']} search nodes ->\n{sol_u}")
print("2x2 box-conflict detection         : 0 solutions returned in 1 root check")''',
        "ex3_takeaway": r'''**Summary.** Upgrading a Latin-Square solver into a full Sudoku solver needs no change to `exact_cover_algorithm_x`, only the addition of `'box(b, v)'` to each candidate tuple. The value of `solution_count` also classifies the puzzle (`0` = inconsistent clues, `1` = well-posed unique puzzle, `>1` = under-constrained).''',
    },
    {
        "num": r'''11''',
        "slug": r'''11_dependency_dags_critical_path_slack_network_bottlenecks''',
        "title": r'''11. Dependency graphs: critical paths, maximum flow and Braess's paradox''',
        "hook": r'''Why can paying overtime to speed up most of the tasks in a chemical plant turnaround save no time at all on the restart date? And how can a new road with zero travel time make every commuter slower (Braess 1968)? Both questions are answered by **Mental Move #20, Optimize Only Zero-Slack Critical Bottlenecks**. In this lecture, you will compute topological schedules, slack floats, and critical paths on dependency DAGs (`reductions_constraints.critical_path_dag`), uncover the **Critical Path Shift** trap during task crashing, pinpoint single-point-of-failure network bridges, simulate **Braess's Paradox** (selfish Nash equilibrium vs. social optimum), and check **max-flow / min-cut duality**.''',
        "objectives": [
            r'''Execute Kahn's topological sort plus forward/backward pass relaxation (`reductions_constraints.critical_path_dag`) to compute earliest/latest schedules, total slack floats, and zero-slack critical paths.''',
            r'''Explain why expediting positive-slack tasks saves zero project time and identify exact 'Critical Path Shift' knees when crashing bottleneck tasks.''',
            r'''Audit infrastructure networks for single-point-of-failure cut-edges and reproduce Braess's (1968) Paradox where adding network capacity degrades selfish Wardrop/Nash equilibrium.''',
            r'''Verify Edmonds–Karp Max-Flow == Min-Cut duality and implement stochastic PERT Monte Carlo scheduling to quantify Jensen's merge-bias delay ($\mathbb{E}[\max_P L_P] > \max_P \mathbb{E}[L_P]$).''',
        ],
        "sec1_md": r'''## 1. Dependency DAGs, Kahn's Topological Sort & Critical Path Slack

A complex engineering build consists of tasks $u \in V$ with durations $d_u \geq 0$ and precedence edges $(u \to v) \in E$ ("$u$ must finish before $v$ can start"). If $(V, E)$ has a directed cycle, the schedule **deadlocks**; otherwise Kahn's in-degree algorithm yields a topological order $(u_1, \dots, u_N)$ enabling two linear-time $\mathcal{O}(|V| + |E|)$ passes:

1. **Forward Pass (Earliest Start / Finish):**
   $$\mathrm{ES}(u) = \max_{p \in \mathrm{Pred}(u)} \mathrm{EF}(p) \quad (\text{default } 0), \qquad \mathrm{EF}(u) = \mathrm{ES}(u) + d_u, \qquad T^* = \max_{u \in V} \mathrm{EF}(u) \tag{1.1}$$
2. **Backward Pass (Latest Start / Finish without delaying $T^*$):**
   $$\mathrm{LF}(u) = \min_{v \in \mathrm{Succ}(u)} \mathrm{LS}(v) \quad (\text{default } T^*), \qquad \mathrm{LS}(u) = \mathrm{LF}(u) - d_u \tag{1.2}$$

The difference $\mathrm{Slack}(u) = \mathrm{LS}(u) - \mathrm{ES}(u) = \mathrm{LF}(u) - \mathrm{EF}(u) \geq 0$ is the **total float** task $u$ can slip without delaying $T^*$. Tasks with **$\mathrm{Slack}(u) = 0$** form the **Critical Path**—the longest path in the DAG.''',
        "demo1_code": r'''heading("Demonstration 1: Plant turnaround critical path, Gantt schedule and slack floats")
mm20 = [m for m in constants_benchmarks.MENTAL_MOVES_DB if m["id"] == 20][0]
print(f"Mental Move #{mm20['id']} ({mm20['name']}): {mm20['invariant']}")

tasks_turnaround = {
    "A_Purge":       6.0,
    "B_Scaffold":    4.0,
    "C_ReactorOpen": 8.0,
    "D_Catalyst":   14.0,
    "E_Exchanger":  10.0,
    "F_PipingWeld":  7.0,
    "G_ValveCalib":  5.0,
    "H_HydroTest":   6.0,
    "I_Startup":     5.0,
}
deps_turnaround = [
    ("A_Purge", "C_ReactorOpen"),
    ("A_Purge", "E_Exchanger"),
    ("B_Scaffold", "C_ReactorOpen"),
    ("B_Scaffold", "F_PipingWeld"),
    ("C_ReactorOpen", "D_Catalyst"),
    ("E_Exchanger", "H_HydroTest"),
    ("F_PipingWeld", "G_ValveCalib"),
    ("D_Catalyst", "H_HydroTest"),
    ("G_ValveCalib", "H_HydroTest"),
    ("H_HydroTest", "I_Startup"),
]

cpm = reductions_constraints.critical_path_dag(tasks_turnaround, deps_turnaround)
assert np.isclose(cpm["project_duration"], 39.0, atol=1e-12)  # A(6)->C(8)->D(14)->H(6)->I(5) = 39 h
assert cpm["critical_path"] == ["A_Purge", "C_ReactorOpen", "D_Catalyst", "H_HydroTest", "I_Startup"]

print(f"{'Task':15s} | {'Dur [h]':>7s} | {'ES [h]':>7s} | {'EF [h]':>7s} | {'LS [h]':>7s} | {'Slack [h]':>9s} | {'Status'}")
print("-" * 76)
for t_name in cpm["topological_order"]:
    es_t = cpm["earliest_start"][t_name]
    ef_t = cpm["earliest_finish"][t_name]
    ls_t = cpm["latest_start"][t_name]
    sl_t = cpm["slack"][t_name]
    tag = "CRITICAL" if t_name in cpm["critical_path"] else "buffered"
    print(f"{t_name:15s} | {tasks_turnaround[t_name]:7.1f} | {es_t:7.1f} | {ef_t:7.1f} | {ls_t:7.1f} | {sl_t:9.1f} | {tag}")

fig, ax = plt.subplots(figsize=(8.0, 4.3))
order_plot = list(reversed(cpm["topological_order"]))
for y_i, u in enumerate(order_plot):
    es_u = cpm["earliest_start"][u]
    dur_u = tasks_turnaround[u]
    sl_u = cpm["slack"][u]
    is_crit = u in cpm["critical_path"]
    ax.barh(y_i, dur_u, left=es_u, height=0.55, color="#C0392B" if is_crit else "#2166AC")
    if sl_u > 1e-9:
        ax.barh(y_i, sl_u, left=es_u + dur_u, height=0.25, color="#A9C9E8", hatch="//")
ax.set_yticks(range(len(order_plot)))
ax.set_yticklabels(order_plot)
ax.set_xlabel("Turnaround elapsed time [hours]")
ax.set_title(f"Critical path Gantt chart (total = {cpm['project_duration']:.0f} h; red = zero slack, hatched = float)")
plt.show()''',
        "post1_sec2_md": r'''**What Demonstration 1 shows.** Out of 9 turnaround tasks, 4 (`B_Scaffold`, `E_Exchanger`, `F_PipingWeld`, `G_ValveCalib`) carry **2 to 12 hours of slack float**. Paying double-time emergency crews to finish `E_Exchanger` 5 hours early saves **0.0 hours** on plant restart because `H_HydroTest` is still waiting on `D_Catalyst` (`EF = 28 h`).

---

## 2. Task Crashing Sensitivity & The Bottleneck Knee

What happens as we progressively **crash** (expedite) critical task `D_Catalyst` ($14\ \mathrm{h} \to 2\ \mathrm{h}$)? Look at the parallel paths feeding `H_HydroTest`:
- Primary critical branch `A -> C -> D`: $6 + 8 + 14 = 28\ \mathrm{h}$.
- Secondary branch `A -> E`: $6 + 10 = 16\ \mathrm{h}$ (slack $= 12\ \mathrm{h}$), and `B -> F -> G`: $4 + 7 + 5 = 16\ \mathrm{h}$ (slack $= 12\ \mathrm{h}$).

So `D_Catalyst` can be shortened by up to $12\ \mathrm{h}$ before `A -> C -> D` ties with `A -> E` and `B -> F -> G` at $t = 16\ \mathrm{h}$. Beyond $\Delta d_D = 12\ \mathrm{h}$ it is no longer the only bottleneck, and the project duration stays at $27\ \mathrm{h}$.''',
        "demo2_code": r'''heading("Demonstration 2: Crashing non-critical tasks (0 savings) against critical bottleneck knee")
# 1. Crash ALL 4 non-critical tasks by 50% simultaneously -> saves 0.0 hours
tasks_noncrit_crashed = dict(tasks_turnaround)
for u_nc in ["B_Scaffold", "E_Exchanger", "F_PipingWeld", "G_ValveCalib"]:
    tasks_noncrit_crashed[u_nc] *= 0.5
cpm_nc = reductions_constraints.critical_path_dag(tasks_noncrit_crashed, deps_turnaround)
assert np.isclose(cpm_nc["project_duration"], cpm["project_duration"], atol=1e-12)

# 2. Sweep crashing reduction delta_d on critical D_Catalyst from 0 to 14 hours:
crash_hrs = np.linspace(0.0, 14.0, 29)
dur_vs_crash = np.zeros_like(crash_hrs)
for idx, dh in enumerate(crash_hrs):
    t_mod = dict(tasks_turnaround)
    t_mod["D_Catalyst"] = 14.0 - float(dh)
    dur_vs_crash[idx] = reductions_constraints.critical_path_dag(t_mod, deps_turnaround)["project_duration"]

# Slope is -1.0 hour/hour for dh <= 12.0 h, then 0.0 hour/hour for dh > 12.0 h (Critical Path Shift):
assert np.isclose(dur_vs_crash[0], 39.0, atol=1e-12)
assert np.isclose(dur_vs_crash[24], 27.0, atol=1e-12)  # At dh = 12 h: 39 - 12 = 27 h
assert np.isclose(dur_vs_crash[-1], 27.0, atol=1e-12)  # At dh = 14 h: STILL 27 h

print(f"Crashing all 4 non-critical tasks by 50% : {cpm['project_duration']:.1f} h -> {cpm_nc['project_duration']:.1f} h (0.0 h saved: these tasks have slack)")
print(f"Crashing D_Catalyst by 12 h (14 -> 2 h)  : 39.0 h -> {dur_vs_crash[24]:.1f} h (12.0 h saved, 1:1 return)")
print(f"Crashing D_Catalyst by 14 h (14 -> 0 h)  : 39.0 h -> {dur_vs_crash[-1]:.1f} h (parallel paths E & G took over at 27.0 h)")

fig, ax = plt.subplots(figsize=(7.2, 3.9))
ax.plot(crash_hrs, dur_vs_crash, marker="o", ms=4.5, lw=2.3, color="#C0392B", label="Crashing the critical task D_Catalyst")
ax.axhline(39.0, lw=1.9, ls="--", color="#2166AC", label="Crashing non-critical tasks (flat 39.0 h)")
ax.axvline(12.0, lw=1.5, ls=":", color="#2E8B57", label="Bottleneck shift knee ($\\Delta d = 12\\ \\mathrm{h}$)")
ax.set_xlabel("Hours removed from D_Catalyst [h]")
ax.set_ylabel("Total turnaround makespan $T^*$ [h]")
ax.set_title("Project duration against hours removed from D_Catalyst")
ax.legend(fontsize=8.5)
plt.show()''',
        "post2_sec3_md": r'''**What Demonstration 2 shows.** Shortening any task off the critical path does not change the project duration ($\partial T^* / \partial d_u = 0$ whenever $\mathrm{Slack}(u) > 0$), the same lesson as Amdahl's law for parallel programs. Shortening `D_Catalyst` returns one hour per hour up to $12\ \mathrm{h}$ and nothing after that.

---

## 3. Infrastructure Vulnerability: Single-Point-of-Failure Bridges vs. Redundant Meshes

Just as zero-slack tasks govern time schedules, **cut-edges (bridges)** and **minimum-cut bottlenecks** govern spatial infrastructure resilience (power grids, water trunklines, data center interconnects). We audit every link $e$ of an 8-substation regional transmission graph by measuring the disconnected load or capacity drop $\Delta F(e) = F_{\mathrm{nominal}} - F(G \setminus \{e\})$ when link $e$ fails.''',
        "demo3_code": r'''heading("Demonstration 3: Single-point-of-failure bridge and link-outage sensitivity audit")
from collections import deque

# 8-node regional water/power corridor: two redundant rings (0-1-2-3 and 4-5-6-7) joined by a SINGLE bridge (3 -> 4)
edges_infra = [
    (0, 1, 50.0), (0, 2, 50.0), (1, 3, 50.0), (2, 3, 50.0),  # West redundant diamond (cap = 100)
    (3, 4, 85.0),                                            # Central canyon bridge (SINGLE POINT OF FAILURE)
    (4, 5, 50.0), (4, 6, 50.0), (5, 7, 50.0), (6, 7, 50.0),  # East redundant diamond (cap = 100)
]

def edmonds_karp_flow_val(n_v: int, edge_list: list[tuple[int, int, float]], src: int, sink: int) -> float:
    cap = np.zeros((n_v, n_v), dtype=float)
    for u, v, c in edge_list:
        cap[u, v] += c
    flow = 0.0
    while True:
        parent = [-1] * n_v
        parent[src] = src
        q = deque([src])
        while q and parent[sink] == -1:
            u = q.popleft()
            for v in range(n_v):
                if parent[v] == -1 and cap[u, v] > 1e-12:
                    parent[v] = u
                    q.append(v)
        if parent[sink] == -1:
            break
        aug = math.inf
        v = sink
        while v != src:
            aug = min(aug, cap[parent[v], v])
            v = parent[v]
        v = sink
        while v != src:
            u = parent[v]
            cap[u, v] -= aug
            cap[v, u] += aug
            v = u
        flow += aug
    return float(flow)

f_nom = edmonds_karp_flow_val(8, edges_infra, 0, 7)
assert np.isclose(f_nom, 85.0, atol=1e-12)  # Bottlenecked by bridge (3->4) of capacity 85, NOT the 100-MW diamonds

edge_names = []
rem_flows = []
for idx, (u, v, _) in enumerate(edges_infra):
    sub_edges = [e for k, e in enumerate(edges_infra) if k != idx]
    edge_names.append(f"{u}->{v}")
    rem_flows.append(edmonds_karp_flow_val(8, sub_edges, 0, 7))

rem_flows_arr = np.array(rem_flows)
loss_pct = 100.0 * (f_nom - rem_flows_arr) / f_nom
assert np.isclose(rem_flows_arr[4], 0.0, atol=1e-12)       # Bridge 3->4 outage causes 100% blackout
assert np.allclose(rem_flows_arr[:4], 50.0, atol=1e-12)    # Diamond link outage retains 50 MW via parallel leg

for nm, rf, lp in zip(edge_names, rem_flows_arr, loss_pct):
    print(f"Outage on link {nm:5s} : Remaining Flow = {rf:5.1f} MW (Capacity Loss = {lp:5.1f}%)")

fig, ax = plt.subplots(figsize=(7.4, 3.8))
colors_bar = ["#C0392B" if lp > 90.0 else "#2166AC" for lp in loss_pct]
ax.bar(edge_names, loss_pct, color=colors_bar, width=0.58)
ax.set_xlabel("Removed corridor link $(u \\rightarrow v)$")
ax.set_ylabel("System throughput loss [%]")
ax.set_title("Loss of throughput when one link fails")
plt.show()''',
        "post3_sec4_md": r'''**What Demonstration 3 shows.** Upgrading any of the eight diamond links from $50 \to 200\ \mathrm{MW}$ adds $0\ \mathrm{MW}$ of throughput, because the $85\ \mathrm{MW}$ bridge `3->4` limits the flow, and an outage of that one bridge still cuts the flow to zero.

---

## 4. Braess's (1968) Paradox: a Zero-Cost Shortcut That Slows Every Trip

Added capacity can even make a network slower. Consider Dietrich Braess's (1968) 4-node diamond network carrying $F = 4{,}000$ commuters from $S$ to $T$:
- Top route $S \to A \to T$: congestion-sensitive bridge $c_{SA}(f) = f / 100$ [min] followed by wide highway $c_{AT} = 45$ [min].
- Bottom route $S \to B \to T$: wide highway $c_{SB} = 45$ [min] followed by congestion-sensitive bridge $c_{BT}(f) = f / 100$ [min].

1. **Before the Shortcut:** Symmetry splits traffic $2{,}000 / 2{,}000$; every driver takes $20 + 45 = \mathbf{65\ \mathrm{min}}$ (the social optimum of this network without the cross-link).
2. **After Opening an Instantaneous Cross-Link $A \to B$ ($c_{AB} = 0\ \mathrm{min}$):** Because $f / 100 \leq 40 < 45$ for any $f \leq 4{,}000$, every individual driver sees $S \to A$ as strictly faster than $S \to B$ *and* $B \to T$ as strictly faster than $A \to T$. In the Wardrop (Nash) equilibrium all traffic takes the path $S \to A \to B \to T$, which loads both bridges fully: every trip takes $40 + 0 + 40 = \mathbf{80\ \mathrm{min}}$, 23 % longer than before. The social optimum with the cross-link is 64.69 min on average, so the price of anarchy is $80 / 64.69 = 1.237$.''',
        "demo4_code": r'''heading("Demonstration 4: Computational simulation of Braess's (1968) routing paradox")
def solve_braess_diamond(total_flow: float, has_shortcut: bool) -> dict:
    """Compute exact Wardrop User Equilibrium (minimizing Rosenthal potential) & Social Optimum (minimizing total latency)."""
    # Flow vector (f1 = S->A->T, f2 = S->B->T, f3 = S->A->B->T) with f1 + f2 + f3 = F, f_i >= 0:
    # Link flows: f_SA = f1 + f3, f_BT = f2 + f3, f_AT = f1, f_SB = f2
    # By symmetry f1 == f2 = (F - f3)/2 for any f3 in [0, F]
    f3_grid = np.linspace(0.0, total_flow, 2001) if has_shortcut else np.array([0.0])
    f12 = 0.5 * (total_flow - f3_grid)
    f_sa = f12 + f3_grid  # = 0.5*(F + f3)
    # f_BT = f12 + f3 equals f_SA by symmetry

    # Rosenthal (1973) exact potential Phi = int_0^{f_SA} (u/100) du + 45*f_AT + 45*f_SB + int_0^{f_BT} (u/100) du:
    rosenthal_pot = 2.0 * (0.5 * (f_sa ** 2) / 100.0) + 45.0 * (2.0 * f12)
    idx_ue = int(np.argmin(rosenthal_pot))
    f3_ue = float(f3_grid[idx_ue])
    f12_ue = 0.5 * (total_flow - f3_ue)
    # Experienced user latency at equilibrium:
    lat_zig = (f12_ue + f3_ue) / 100.0 + (f12_ue + f3_ue) / 100.0
    lat_outer = (f12_ue + f3_ue) / 100.0 + 45.0
    ue_latency = lat_zig if f3_ue > total_flow - 1e-6 else (lat_outer if f3_ue < 1e-6 else lat_zig)

    # Total system travel time C_tot = f_SA*(f_SA/100) + f_AT*45 + f_SB*45 + f_BT*(f_BT/100):
    tot_cost = 2.0 * ((f_sa ** 2) / 100.0) + 90.0 * f12
    idx_so = int(np.argmin(tot_cost))
    so_avg_latency = float(tot_cost[idx_so] / total_flow)
    return {"ue_latency": float(ue_latency), "so_latency": so_avg_latency, "shortcut_share": f3_ue / total_flow}

b_4000_before = solve_braess_diamond(4000.0, has_shortcut=False)
b_4000_after = solve_braess_diamond(4000.0, has_shortcut=True)

assert np.isclose(b_4000_before["ue_latency"], 65.0, atol=1e-9)
assert np.isclose(b_4000_after["ue_latency"], 80.0, atol=1e-9)    # +15 min slower for EVERY commuter
assert np.isclose(b_4000_after["so_latency"], 64.6875, atol=1e-2) # Social planner barely uses shortcut (f3* = 500 -> 258,750/4,000)
assert np.isclose(b_4000_after["shortcut_share"], 1.0, atol=1e-9)

demands = np.linspace(500.0, 6000.0, 111)
ue_before = np.array([solve_braess_diamond(float(d), False)["ue_latency"] for d in demands])
ue_after = np.array([solve_braess_diamond(float(d), True)["ue_latency"] for d in demands])
so_after = np.array([solve_braess_diamond(float(d), True)["so_latency"] for d in demands])

# Paradox zone: for F in (3000, 6000) roughly (specifically 2*F/100 > F/200 + 45 => F > 3000 up to F < 9000):
assert np.all(ue_after[demands > 3100.0] > ue_before[demands > 3100.0])

print(f"At F = 4,000 commuters without shortcut : Nash Equilibrium = {b_4000_before['ue_latency']:.1f} min")
print(f"At F = 4,000 commuters with 0-min link  : Nash Equilibrium = {b_4000_after['ue_latency']:.1f} min (+15.0 min Braess Paradox)")
print(f"At F = 4,000 Social Optimum with link   : Avg Latency      = {b_4000_after['so_latency']:.2f} min (Price of Anarchy = {b_4000_after['ue_latency']/b_4000_after['so_latency']:.3f})")

fig, ax = plt.subplots(figsize=(7.5, 4.1))
ax.plot(demands, ue_before, lw=2.2, ls="--", color="#2166AC", label="Nash equilibrium before shortcut")
ax.plot(demands, ue_after, lw=2.4, color="#C0392B", label="Nash equilibrium after 0-min shortcut")
ax.plot(demands, so_after, lw=2.0, ls=":", color="#2E8B57", label="Social optimum (coordinated routing)")
ax.fill_between(demands, ue_before, ue_after, where=(ue_after > ue_before), color="#C0392B", alpha=0.15, label="Braess paradox zone (shortcut hurts)")
ax.set_xlabel("Total network demand $F$ [vehicles/h]")
ax.set_ylabel("Equilibrium commute time [min]")
ax.set_title("Braess's paradox: travel time against demand")
ax.legend(fontsize=8.2)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

Critical paths and flow networks share a duality between a bottleneck and a bound:
- **Longest Path (Critical Path) $\Longleftrightarrow$ Minimum Project Makespan** (you cannot finish faster than your longest serial chain, and setting start times $t_u = \mathrm{ES}(u)$ achieves that exact chain length).
- **Maximum $s$-$t$ Flow $\Longleftrightarrow$ Minimum $s$-$t$ Cut Capacity** (Ford & Fulkerson, 1956): when Edmonds–Karp terminates with no augmenting path in the residual network $G_f$, the set $S_{\mathrm{cut}}$ of vertices still reachable from `src` in $G_f$ defines an $s$-$t$ cut $(S_{\mathrm{cut}}, V \setminus S_{\mathrm{cut}})$ whose saturated forward capacity equals `max_flow`. We inspect `critical_path_dag` and check Max-Flow / Min-Cut duality from scratch.''',
        "inside_code": r'''heading("Inside the algorithm: critical_path_dag and Edmonds-Karp max-flow / min-cut duality")
print(show_source(reductions_constraints.critical_path_dag))

from collections import deque

def max_flow_min_cut_edmonds_karp(cap_matrix: np.ndarray, src: int, sink: int) -> dict:
    """Compute exact Max-Flow and constructively extract the Minimum Cut (S_cut, T_cut) via residual reachability."""
    res = np.asarray(cap_matrix, dtype=float).copy()
    orig = res.copy()
    n = res.shape[0]
    max_flow = 0.0

    while True:
        parent = np.full(n, -1, dtype=int)
        parent[src] = src
        q = deque([src])
        while q and parent[sink] == -1:
            u = q.popleft()
            for v in range(n):
                if parent[v] == -1 and res[u, v] > 1e-12:
                    parent[v] = u
                    q.append(v)
        if parent[sink] == -1:
            break
        bottleneck = math.inf
        v = sink
        while v != src:
            bottleneck = min(bottleneck, float(res[parent[v], v]))
            v = int(parent[v])
        v = sink
        while v != src:
            u = int(parent[v])
            res[u, v] -= bottleneck
            res[v, u] += bottleneck
            v = u
        max_flow += bottleneck

    # Residual BFS from src identifies the exact Min-Cut partition S_cut:
    s_reach = np.zeros(n, dtype=bool)
    s_reach[src] = True
    q_cut = deque([src])
    while q_cut:
        u = q_cut.popleft()
        for v in range(n):
            if not s_reach[v] and res[u, v] > 1e-12:
                s_reach[v] = True
                q_cut.append(v)

    s_nodes = [i for i in range(n) if s_reach[i]]
    t_nodes = [i for i in range(n) if not s_reach[i]]
    cut_edges = [(u, v, float(orig[u, v])) for u in s_nodes for v in t_nodes if orig[u, v] > 0.0]
    cut_cap = sum(c for _, _, c in cut_edges)
    return {"max_flow": max_flow, "min_cut_capacity": cut_cap, "S_cut": s_nodes, "T_cut": t_nodes, "cut_edges": cut_edges}

# Test on a 6-node refinery pipeline network and cross-check against all 2^(6-2) = 16 s-t cuts:
cap_pipe = np.array([
    [0, 16, 13,  0,  0,  0],
    [0,  0, 10, 12,  0,  0],
    [0,  4,  0,  0, 14,  0],
    [0,  0,  9,  0,  0, 20],
    [0,  0,  0,  7,  0,  4],
    [0,  0,  0,  0,  0,  0],
], dtype=float)

ek = max_flow_min_cut_edmonds_karp(cap_pipe, src=0, sink=5)
assert np.isclose(ek["max_flow"], 23.0, atol=1e-12)
assert np.isclose(ek["max_flow"], ek["min_cut_capacity"], atol=1e-12)

# Exhaustively evaluate all 2^4 = 16 s-t cuts separating node 0 from node 5:
all_cuts = []
for mask in range(1 << 4):
    s_set = {0} | {k + 1 for k in range(4) if (mask >> k) & 1}
    t_set = set(range(6)) - s_set
    all_cuts.append(sum(float(cap_pipe[u, v]) for u in s_set for v in t_set))
assert np.isclose(min(all_cuts), ek["max_flow"], atol=1e-12)

print(f"Max-Flow = {ek['max_flow']:.1f} == Min-Cut Capacity = {ek['min_cut_capacity']:.1f} (Brute-force min over 16 cuts = {min(all_cuts):.1f})")
print(f"Min-Cut Partition S = {ek['S_cut']}, T = {ek['T_cut']} | Saturated Bottleneck Pipes = {ek['cut_edges']}")''',
        "check_code": r'''heading("Self-check for the exercises")
assert np.isclose(cpm["project_duration"], 39.0, atol=1e-12) and np.isclose(cpm_nc["project_duration"], 39.0, atol=1e-12)
assert np.isclose(rem_flows_arr[4], 0.0, atol=1e-12)
assert np.isclose(b_4000_before["ue_latency"], 65.0) and np.isclose(b_4000_after["ue_latency"], 80.0)
assert np.isclose(ek["max_flow"], ek["min_cut_capacity"], atol=1e-12)
print("All checks passed.")''',
        "ex1_problem": r'''Across 50 random positive task-duration vectors on the 9-task turnaround DAG, verify exact primal–dual LP duality between Minimum-Time Feasible Milestone Scheduling ($T^* = \mathrm{project\_duration}$) and Maximum Source-to-Sink Path Length ($\max_P \sum_{u \in P} d_u$), along with precedent feasibility and complementary slackness.''',
        "ex1_code": r'''heading("Exercise 1: 50-trial primal-dual verification — min makespan == max DAG path length")
deps_9 = [
    ("A_Purge", "C_ReactorOpen"), ("A_Purge", "E_Exchanger"),
    ("B_Scaffold", "C_ReactorOpen"), ("B_Scaffold", "F_PipingWeld"),
    ("C_ReactorOpen", "D_Catalyst"), ("E_Exchanger", "H_HydroTest"),
    ("F_PipingWeld", "G_ValveCalib"), ("D_Catalyst", "H_HydroTest"),
    ("G_ValveCalib", "H_HydroTest"), ("H_HydroTest", "I_Startup"),
]
task_keys = ["A_Purge", "B_Scaffold", "C_ReactorOpen", "D_Catalyst", "E_Exchanger", "F_PipingWeld", "G_ValveCalib", "H_HydroTest", "I_Startup"]

# Enumerate all maximal paths in the DAG once for independent oracle verification:
adj_9 = {u: [] for u in task_keys}
indeg_9 = {u: 0 for u in task_keys}
for u, v in deps_9:
    adj_9[u].append(v)
    indeg_9[v] += 1

all_paths: list[list[str]] = []
def _enum_paths(u: str, cur: list[str]) -> None:
    if not adj_9[u]:
        all_paths.append(list(cur))
        return
    for v in adj_9[u]:
        cur.append(v)
        _enum_paths(v, cur)
        cur.pop()

for s_root in [u for u, d in indeg_9.items() if d == 0]:
    _enum_paths(s_root, [s_root])

rng_lp = np.random.default_rng(1101)
max_duality_gap = 0.0
for _ in range(50):
    d_vals = rng_lp.uniform(1.0, 20.0, size=len(task_keys))
    t_dict = {k: float(v) for k, v in zip(task_keys, d_vals)}
    res = reductions_constraints.critical_path_dag(t_dict, deps_9)

    # 1. Primal LP schedule feasibility: ES(v) - ES(u) >= d_u and LS(v) - LS(u) >= d_u on every edge (u, v):
    for u, v in deps_9:
        assert res["earliest_start"][v] - res["earliest_start"][u] >= t_dict[u] - 1e-12
        assert res["latest_start"][v] - res["latest_start"][u] >= t_dict[u] - 1e-12

    # 2. Dual longest-path optimality: project_duration == max_{path P} sum_{u in P} d_u:
    best_path = max(all_paths, key=lambda p: sum(t_dict[u] for u in p))
    longest_len = sum(t_dict[u] for u in best_path)
    gap = abs(res["project_duration"] - longest_len)
    max_duality_gap = max(max_duality_gap, gap)
    assert gap < 1e-12

    # 3. Complementary slackness: every node on best_path has zero slack
    for u in best_path:
        assert abs(res["slack"][u]) < 1e-11

print(f"Enumerated {len(all_paths)} source-to-sink paths | Verified 50/50 random duration vectors")
print(f"Maximum Primal-Dual gap |T_makespan - L_longest_path| = {max_duality_gap:.3e} hours")''',
        "ex1_explain": r'''**Explanation.** Along *any* path $P = (u_0, u_1, \dots, u_k)$, telescoping the primal precedence inequalities $t_{u_{i+1}} - t_{u_i} \geq d_{u_i}$ plus $T \geq t_{u_k} + d_{u_k}$ and $t_{u_0} \geq 0$ gives **Weak Duality** $T \geq \sum_{u \in P} d_u$. Forward-pass earliest start times $t_u^* = \mathrm{ES}(u)$ construct a feasible schedule whose finish time equals a specific predecessor-tight chain $P^*$, proving **Strong Duality** $T^* = \max_P \sum_{u \in P} d_u$.''',
        "ex2_problem": r'''Verify all `ValueError` guards on `critical_path_dag` (empty tasks, negative duration, unknown dependency task, and a cyclic dependency deadlock vs. naive unguarded DFS), then audit a **Critical Path Shift** scenario where crashing a primary task by $10\ \mathrm{h}$ yields only $4\ \mathrm{h}$ of net schedule reduction.''',
        "ex2_code": r'''heading("Exercise 2: Failure-mode audit — cyclic deadlock detection and critical path shift trap")
# 0. Input & cycle guard checks:
caught = 0
for bad_args in [
    ({}, []),
    ({"A": -2.0}, []),
    ({"A": 3.0}, [("A", "UNKNOWN")]),
    ({"A": 3.0, "B": 4.0, "C": 5.0}, [("A", "B"), ("B", "C"), ("C", "A")]),  # 3-cycle A->B->C->A
]:
    try:
        reductions_constraints.critical_path_dag(*bad_args)
    except ValueError:
        caught += 1
assert caught == 4

# Contrast: naive unguarded recursive longest-path function without cycle detection blows the call stack
cyc_adj = {"A": ["B"], "B": ["C"], "C": ["A"]}
def buggy_recursive_ef(u: str) -> float:
    return 1.0 + max((buggy_recursive_ef(v) for v in cyc_adj[u]), default=0.0)

hit_recursion_err = False
try:
    buggy_recursive_ef("A")
except RecursionError:
    hit_recursion_err = True
assert hit_recursion_err

# (b) Critical Path Shift Trap:
# Start -> Primary (20 h) -> End, in parallel with Start -> Secondary (16 h, slack = 4 h) -> End:
tasks_shift = {"Start": 2.0, "Primary_Fab": 20.0, "Secondary_Pkg": 16.0, "Final_QA": 3.0}
deps_shift = [("Start", "Primary_Fab"), ("Start", "Secondary_Pkg"), ("Primary_Fab", "Final_QA"), ("Secondary_Pkg", "Final_QA")]

base_s = reductions_constraints.critical_path_dag(tasks_shift, deps_shift)
assert np.isclose(base_s["project_duration"], 25.0) and np.isclose(base_s["slack"]["Secondary_Pkg"], 4.0)

# Manager pays $50,000 ($5k/h) to crash Primary_Fab by 10 hours (20 -> 10 h), expecting 25 -> 15 h:
tasks_overcrashed = dict(tasks_shift)
tasks_overcrashed["Primary_Fab"] = 10.0
after_s = reductions_constraints.critical_path_dag(tasks_overcrashed, deps_shift)

actual_saved = base_s["project_duration"] - after_s["project_duration"]
wasted_crash_hrs = 10.0 - actual_saved
assert np.isclose(after_s["project_duration"], 21.0)
assert np.isclose(actual_saved, 4.0) and np.isclose(wasted_crash_hrs, 6.0)
assert "Secondary_Pkg" in after_s["critical_path"] and "Primary_Fab" not in after_s["critical_path"]

print("Cycle detection : Kahn's in-degree check raised clean ValueError; naive DFS crashed with RecursionError")
print(f"Critical Path Shift : Crashed Primary_Fab by 10.0 h, saved only {actual_saved:.1f} h (25 -> 21 h); 6.0 h wasted as Secondary_Pkg became critical")''',
        "ex2_explain": r'''**Explanation.** (a) In any cycle $C$, every node $u \in C$ has at least one predecessor inside $C$, so its in-degree never drops to `0` during Kahn's peel-off (`len(topo) < len(tasks)` detects *every* cycle in $\mathcal{O}(|V|+|E|)$). (b) Maximum single-task effective crash depth is bounded by the **minimum slack of all parallel bypass paths** (`4.0 h`); crashing deeper than `4.0 h` requires **simultaneously crashing both parallel branches**.''',
        "ex3_problem": r'''Implement `pert_monte_carlo_schedule(tasks_abc, dependencies, n_trials=4000, seed=42)` using exact Beta-PERT task-duration sampling (`mean = (a + 4m + b)/6`). Demonstrate **Jensen's Merge-Bias Inequality** ($\mathbb{E}[T_{\mathrm{PERT}}] > T_{\mathrm{CPM}}(\boldsymbol{\mu})$) on a parallel chip-tapeout DAG and compute P50 / P90 completion quantiles plus per-task **Criticality Index** (probability each task lies on the realized critical path).''',
        "ex3_code": r'''heading("Exercise 3: Implement it yourself — beta-PERT stochastic scheduling and Jensen's merge bias")
def pert_monte_carlo_schedule(
    tasks_abc: dict[str, tuple[float, float, float]],
    dependencies: list[tuple[str, str]],
    n_trials: int = 4000,
    seed: int = 42,
) -> dict:
    """Monte Carlo Beta-PERT project scheduler computing expected makespan, risk quantiles, and criticality index."""
    mean_tasks = {u: (a + 4.0 * m + b) / 6.0 for u, (a, m, b) in tasks_abc.items()}
    det_cpm = reductions_constraints.critical_path_dag(mean_tasks, dependencies)
    topo = det_cpm["topological_order"]

    preds: dict[str, list[str]] = {u: [] for u in topo}
    succs: dict[str, list[str]] = {u: [] for u in topo}
    for u, v in dependencies:
        preds[v].append(u)
        succs[u].append(v)

    rng = np.random.default_rng(seed)
    dur_samples: dict[str, np.ndarray] = {}
    for u, (a, m, b) in tasks_abc.items():
        if b <= a + 1e-12:
            dur_samples[u] = np.full(n_trials, float(m))
        else:
            alpha = 1.0 + 4.0 * (m - a) / (b - a)
            beta = 1.0 + 4.0 * (b - m) / (b - a)
            dur_samples[u] = a + (b - a) * rng.beta(alpha, beta, size=n_trials)

    # Vectorized forward & backward passes across all n_trials simultaneously
    es = {u: np.zeros(n_trials) for u in topo}
    ef = {}
    for u in topo:
        if preds[u]:
            es[u] = np.maximum.reduce([ef[p] for p in preds[u]])
        ef[u] = es[u] + dur_samples[u]

    proj_durs = np.maximum.reduce([ef[u] for u in topo])
    ls = {}
    lf = {}
    for u in reversed(topo):
        lf[u] = np.minimum.reduce([ls[v] for v in succs[u]]) if succs[u] else proj_durs.copy()
        ls[u] = lf[u] - dur_samples[u]

    crit_index = {u: float(np.mean(np.abs(ls[u] - es[u]) < 1e-10)) for u in topo}
    p50, p90, p95 = np.percentile(proj_durs, [50, 90, 95])
    return {
        "deterministic_cpm_duration": det_cpm["project_duration"],
        "expected_pert_duration": float(np.mean(proj_durs)),
        "jensen_merge_bias": float(np.mean(proj_durs) - det_cpm["project_duration"]),
        "p50": float(p50),
        "p90": float(p90),
        "p95": float(p95),
        "criticality_index": crit_index,
        "duration_samples": proj_durs,
    }

# Parallel ASIC tapeout project with 3 near-equal parallel subsystems (Core, SerDes, MemCtrl) merging into Integration:
tapeout_abc = {
    "Spec":        (2.0,  3.0,  4.0),   # mean = 3.0 d
    "Core_RTL":    (9.0, 14.0, 25.0),   # mean = (9 + 56 + 25)/6 = 15.0 d (skewed tail)
    "SerDes_PHY":  (10.0, 14.5, 22.0),  # mean = (10 + 58 + 22)/6 = 15.0 d
    "Mem_Ctrl":    (8.0, 14.0, 26.0),   # mean = (8 + 56 + 26)/6 = 15.0 d
    "SoC_Integ":   (4.0,  5.0,  6.0),   # mean = 5.0 d
}
tapeout_deps = [
    ("Spec", "Core_RTL"), ("Spec", "SerDes_PHY"), ("Spec", "Mem_Ctrl"),
    ("Core_RTL", "SoC_Integ"), ("SerDes_PHY", "SoC_Integ"), ("Mem_Ctrl", "SoC_Integ"),
]

pert_res = pert_monte_carlo_schedule(tapeout_abc, tapeout_deps, n_trials=4000, seed=42)

# Deterministic CPM at mean durations sees 3 + max(15, 15, 15) + 5 = 23.0 days,
# whereas E[max(X1, X2, X3)] strictly exceeds max(E[X1], E[X2], E[X3]) = 15.0 by > 2.5 days (Jensen's inequality)
assert np.isclose(pert_res["deterministic_cpm_duration"], 23.0, atol=1e-12)
assert pert_res["jensen_merge_bias"] > 2.2
assert pert_res["p90"] > 28.0
# All 3 parallel branches share non-trivial Criticality Index summing to 1.0:
ci = pert_res["criticality_index"]
assert np.isclose(ci["Core_RTL"] + ci["SerDes_PHY"] + ci["Mem_Ctrl"], 1.0, atol=1e-2)

print(f"Deterministic CPM on Mean Durations : {pert_res['deterministic_cpm_duration']:.2f} days (optimistically biased)")
print(f"Stochastic Beta-PERT Expected Time  : {pert_res['expected_pert_duration']:.2f} days (Jensen merge bias = +{pert_res['jensen_merge_bias']:.2f} days)")
print(f"Schedule Risk Quantiles             : P50 = {pert_res['p50']:.2f} d | P90 = {pert_res['p90']:.2f} d | P95 = {pert_res['p95']:.2f} d")
print(f"Parallel Branch Criticality Indices : Core={ci['Core_RTL']:.2f}, SerDes={ci['SerDes_PHY']:.2f}, MemCtrl={ci['Mem_Ctrl']:.2f}")

fig, ax = plt.subplots(figsize=(7.4, 4.0))
ax.hist(pert_res["duration_samples"], bins=38, density=True, color="#2166AC", alpha=0.65, edgecolor="white", label="4,000 beta-PERT realizations")
ax.axvline(pert_res["deterministic_cpm_duration"], color="#C0392B", lw=2.3, ls="--", label=f"Deterministic mean CPM ({pert_res['deterministic_cpm_duration']:.1f} d)")
ax.axvline(pert_res["expected_pert_duration"], color="#2E8B57", lw=2.3, label=f"PERT expected mean ({pert_res['expected_pert_duration']:.2f} d)")
ax.axvline(pert_res["p90"], color="#E08214", lw=2.1, ls=":", label=f"90th percentile P90 ({pert_res['p90']:.1f} d)")
ax.set_xlabel("Total tapeout completion time [days]")
ax.set_ylabel("Probability density")
ax.set_title("Distribution of the project duration (Beta-PERT)")
ax.legend(fontsize=8.2)
plt.show()''',
        "ex3_takeaway": r'''**Summary.** Because $\max(X_1, X_2, X_3)$ is a **convex** function of parallel branch durations, **Jensen's Inequality** guarantees $\mathbb{E}[\max_k X_k] \geq \max_k \mathbb{E}[X_k]$—with strict inequality whenever parallel branches have overlapping uncertainty. Vectorized Beta-PERT simulation shows both the merge bias, $+2.50$ days, and the tail of the distribution ($P_{90} = 28.58$ days), which a deterministic CPM on mean durations does not show.''',
    },
]
