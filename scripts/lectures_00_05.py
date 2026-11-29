"""Text and code of lectures 00 to 05, as plain data for scripts/build_notebooks.py."""

LECTURES_00_05 = [
    {
        "num": r'''00''',
        "slug": r'''00_ieee754_floating_point_cancellation_compensated_invariants''',
        "title": r'''0. Floating-point numbers, cancellation and compensated summation''',
        "hook": r'''On 25 February 1991 a Patriot air-defence battery at Dhahran failed to track an incoming Scud missile. The battery had been running for more than 100 hours; its clock counted tenths of a second in a 24-bit fixed-point register, and the chopped binary value of $0.1$ had made the clock $0.34\,\mathrm{s}$ late, enough to move the radar's range gate about $687\,\mathrm{m}$ away from the target (US General Accounting Office report IMTEC-92-26, 1992). In 1996 Ariane 5 Flight 501 was lost about $37\,\mathrm{s}$ after lift-off when a 64-bit floating-point value was converted into a 16-bit signed integer that could not hold it. And in everyday laboratory code, the textbook variance formula $\overline{x^2} - \bar{x}^2$ applied to a $1\,\mathrm{GPa}$ pressure signal that fluctuates by a few pascals returns $-128\,\mathrm{Pa^2}$ instead of $+3\,\mathrm{Pa^2}$. This lecture covers **Mental Moves 1–4** of `engthink`: inspecting the bit budget of a floating-point number, compensating the low-order bits lost in a sum (`kahan_babuska_sum`), keeping centred running moments (`welford_streaming_stats`) and shifting before exponentiating (`stable_logsumexp`).''',
        "objectives": [
            r'''Decompose 64-bit IEEE-754 floating-point numbers into sign, biased exponent, 52-bit mantissa, and unit-in-the-last-place spacing $\mathrm{ulp}(x)$ via `representation_scaling.ieee754_float64_inspect`, explaining why floating-point addition violates associativity.''',
            r'''Rescue tiny physical increments from numerical absorption using `representation_scaling.kahan_babuska_sum` and distinguish symmetric Neumaier/Babuška compensation from classical Kahan summation.''',
            r'''Eliminate catastrophic cancellation in streaming mean and variance calculations across high-offset sensor baselines using `representation_scaling.welford_streaming_stats` and Chan's parallel mergeable invariant.''',
            r'''Prevent exponential overflow (`inf`) and underflow (`0.0`) in Boltzmann partition functions and softmax likelihoods via the max-shift invariant in `representation_scaling.stable_logsumexp`.''',
        ],
        "sec1_md": r'''## 1. The IEEE-754 `binary64` Bit Budget & Breakdown of Associativity

### 1.1 Anatomy of a 64-Bit Floating-Point Number
A computer cannot store the real line $\mathbb{R}$ in 64 bits. The **IEEE-754 `binary64` (`float64`)** standard partitions $64$ bits into three fields:
- **1 sign bit** $s \in \{0, 1\}$,
- **11 biased exponent bits** $E \in \{0, 1, \dots, 2047\}$ with bias $1023$ ($e = E - 1023$ for normal numbers $1 \le E \le 2046$),
- **52 explicit fraction/mantissa bits** $M \in \{0, 1, \dots, 2^{52}-1\}$ following an implicit leading `1.`:

$$x = (-1)^s \left(1 + \frac{M}{2^{52}}\right) 2^{E - 1023}, \qquad \mathrm{ulp}(x) = 2^{e - 52} = \varepsilon_{\mathrm{mach}}\,2^{\lfloor \log_2 |x| \rfloor} \tag{1.1}$$

where machine epsilon is $\varepsilon_{\mathrm{mach}} = 2^{-52} \approx 2.2204 \times 10^{-16}$. Notice the fundamental trade-off (**Mental Move #1, Inspect the Bit Budget**): floating-point spacing $\mathrm{ulp}(x)$ is **uniform only within each power-of-two binade $[2^e, 2^{e+1})$** and doubles every time $|x|$ crosses a power of two. Once $|x| = 10^{16} \in [2^{53}, 2^{54})$, $\mathrm{ulp}(10^{16}) = 2^{53 - 52} = 2.0$, so adding $1.0$ falls strictly at or below half an ulp and is **absorbed** (`1e16 + 1.0 == 1e16`); addition is then no longer associative, $(a + b) + c \ne a + (b + c)$.''',
        "demo1_code": r'''heading("Demonstration 1: IEEE-754 bit inspection, ULP stairstep and non-associativity")
probe_vals = [0.1, 1.0, 1.0e16, -0.0, 2.0 ** (-1074), math.inf]
print(f"{'Value':>12s} | {'Kind':>9s} | {'Sign':>4s} | {'Unbiased e':>10s} | {'ULP Spacing':>13s} | {'High Bits (s|exp|mant...)':>28s}")
print("-" * 92)
for val in probe_vals:
    info = representation_scaling.ieee754_float64_inspect(val)
    b64 = info["bitstring_64"]
    pretty_bits = f"{b64[0]}|{b64[1:12]}|{b64[12:24]}..."
    e_str = str(info["unbiased_exponent"])
    print(f"{str(val):>12s} | {info['kind']:>9s} | {info['sign_bit']:4d} | {e_str:>10s} | {info['ulp']:13.4e} | {pretty_bits:>28s}")

# Demonstrate absorption at 1e16 (where ulp = 2.0) and violation of (a + b) + c == a + (b + c):
ulp_1e16 = representation_scaling.ieee754_float64_inspect(1.0e16)["ulp"]
lhs_assoc = (1.0e16 + (-1.0e16)) + 1.0
rhs_assoc = 1.0e16 + (-1.0e16 + 1.0)
print(f"\nAt x = 1e16: ulp(1e16) = {ulp_1e16:.1f} -> (1e16 + 1.0 == 1e16) is {1.0e16 + 1.0 == 1.0e16}")
print(f"Associativity test: ((1e16 + -1e16) + 1.0) = {lhs_assoc:.1f}  !=  (1e16 + (-1e16 + 1.0)) = {rhs_assoc:.1f}")

x_dense = np.linspace(0.5, 8.0, 600)
ulps_dense = np.array([representation_scaling.ieee754_float64_inspect(float(v))["ulp"] for v in x_dense])
x_wide = 10.0 ** np.linspace(-15, 18, 200)
ulps_wide = np.array([representation_scaling.ieee754_float64_inspect(float(v))["ulp"] for v in x_wide])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax1.step(x_dense, ulps_dense / (2.0 ** -52), where="post", color="#2166AC", lw=2.1, label=r"$\mathrm{ulp}(x) / \varepsilon_{\mathrm{mach}}$")
ax1.plot(x_dense, ulps_dense / x_dense / (2.0 ** -52), color="#C0392B", lw=1.6, ls="--", label=r"Relative spacing $(\mathrm{ulp}(x)/x)/\varepsilon_{\mathrm{mach}}$")
ax1.set_xlabel(r"Magnitude $x$")
ax1.set_ylabel(r"Normalized spacing (units of $\varepsilon_{\mathrm{mach}} = 2^{-52}$)")
ax1.set_title("Spacing of float64 numbers near 1")
ax1.legend(fontsize=8.2)

ax2.loglog(x_wide, ulps_wide, color="#2E8B57", lw=2.2, label=r"Exact $\mathrm{ulp}(x)$")
ax2.axhline(1.0, color="gray", ls=":", lw=1.4, label=r"Unit gap $\mathrm{ulp} = 1.0$ ($|x| \approx 4.5 \times 10^{15}$)")
ax2.set_xlabel(r"Magnitude $|x|$")
ax2.set_ylabel(r"Absolute gap $\mathrm{ulp}(x)$")
ax2.set_title("Absolute spacing over 33 decades")
ax2.legend(fontsize=8.2)
label_panels(fig)
plt.show()

assert ulp_1e16 == 2.0
assert lhs_assoc == 1.0 and rhs_assoc == 0.0
assert representation_scaling.ieee754_float64_inspect(2.0 ** -1074)["kind"] == "subnormal"
assert representation_scaling.ieee754_float64_inspect(-0.0)["sign_bit"] == 1''',
        "post1_sec2_md": r'''**What Demonstration 1 shows.**
- **Binade wobbling:** In the left panel, absolute $\mathrm{ulp}(x)$ jumps by $2\times$ at $x = 1, 2, 4, 8$, causing relative spacing $\mathrm{ulp}(x)/x$ to sawtooth between $\frac{1}{2}\varepsilon_{\mathrm{mach}}$ (just below a power of two) and $\varepsilon_{\mathrm{mach}}$ (just above a power of two).
- **Integer absorption ceiling:** Above $2^{53} \approx 9.007 \times 10^{15}$, $\mathrm{ulp}(x) \ge 2.0$ — `float64` cannot even represent odd integers. Accumulating millions of tiny time-step fluxes onto a large total inventory silently drops low-order bits unless we track the rounding error explicitly.

---

## 2. Recovering Lost Increments: Compensated Summation (`kahan_babuska_sum`)

Suppose we integrate $N$ small physical flux increments $v_k$ atop a large background baseline. In naive left-to-right summation $s_k = \mathrm{fl}(s_{k-1} + v_k)$, worst-case error grows as $\mathcal{O}(N \varepsilon_{\mathrm{mach}}) \sum |v_k|$. **Mental Move #2, Compensate Lost Low-Order Bits** (Kahan 1965; Neumaier 1974) recovers the exact rounded-off tail $c_k$ using IEEE-754 arithmetic itself. In **Neumaier's symmetric compensated sum**:

$$t = \mathrm{fl}(s + v_k), \qquad c \leftarrow \begin{cases} c + ((s - t) + v_k) & \text{if } |s| \ge |v_k|, \\ c + ((v_k - t) + s) & \text{if } |s| < |v_k|, \end{cases} \qquad s \leftarrow t \tag{2.1}$$

Why does Neumaier check $|s| \ge |v_k|$? Classical Kahan always assumes the running sum $|s|$ is larger than the incoming term $|v_k|$; if a giant cancelling term arrives *after* small increments (such as `[1e16, pi, -1e16, e]`), classical Kahan loses the low bits of $\pi$, whereas Neumaier's symmetric branch preserves them to machine precision.''',
        "demo2_code": r'''heading("Demonstration 2: Naive against Kahan against Neumaier/Babuška compensated summation")
# Case A: 8,000 tiny 0.125 increments sandwiched between +1e16 and -1e16 (exact sum = 1000.0):
stream_swallowed = np.array([1.0e16] + [0.125] * 8000 + [-1.0e16], dtype=np.float64)
res_swal = representation_scaling.kahan_babuska_sum(stream_swallowed)
print("Case A ([1e16] + 8000*[0.125] + [-1e16], exact = 1000.0):")
print(f"  Naive sum    = {res_swal['naive_sum']:12.6f} (abs error = {res_swal['naive_abs_error']:.2e})")
print(f"  Neumaier sum = {res_swal['neumaier_sum']:12.6f} (abs error = {res_swal['neumaier_abs_error']:.2e})")

# Case B: Sudden large cancellation [1e16, pi, -1e16, e] where |v_k| >> |c| breaks classical Kahan:
stream_sudden = np.array([1.0e16, math.pi, -1.0e16, math.e], dtype=np.float64)
res_sud = representation_scaling.kahan_babuska_sum(stream_sudden)
kahan_err_sud = abs(res_sud["kahan_sum"] - res_sud["exact_fsum"])
print(f"\nCase B ([1e16, pi, -1e16, e], exact pi + e = {res_sud['exact_fsum']:.15f}):")
print(f"  Naive sum    = {res_sud['naive_sum']:.15f} | error = {res_sud['naive_abs_error']:.2e}")
print(f"  Kahan sum    = {res_sud['kahan_sum']:.15f} | error = {kahan_err_sud:.2e} (fails when |-1e16| >> |s_prev - t|)")
print(f"  Neumaier sum = {res_sud['neumaier_sum']:.15f} | error = {res_sud['neumaier_abs_error']:.2e}")

# Case C: Error growth across stream lengths N for an ill-conditioned oscillatory flux integral:
n_sizes = np.array([200, 1000, 5000, 20000, 80000])
err_naive_list, err_neu_list = [], []
rng = np.random.default_rng(42)
for n_len in n_sizes:
    half = n_len // 2
    big_blocks = rng.uniform(1.0e7, 2.0e7, size=half)
    tiny_drift = rng.uniform(1.0e-5, 2.0e-5, size=half)
    interleaved = np.empty(n_len, dtype=np.float64)
    interleaved[0::2] = big_blocks + tiny_drift
    interleaved[1::2] = -big_blocks
    r_n = representation_scaling.kahan_babuska_sum(interleaved)
    err_naive_list.append(max(r_n["naive_abs_error"] / r_n["exact_fsum"], 1.0e-17))
    err_neu_list.append(max(r_n["neumaier_abs_error"] / r_n["exact_fsum"], 1.0e-17))

fig, ax = plt.subplots(figsize=(7.6, 4.1))
ax.loglog(n_sizes, err_naive_list, "o-", color="#C0392B", lw=2.1, label="Naive left-to-right sum")
ax.loglog(n_sizes, err_neu_list, "s--", color="#2E8B57", lw=2.1, label="Neumaier / Babuška compensated sum")
ax.axhline(2.0 ** -52, color="gray", ls=":", label=r"Machine epsilon $\varepsilon_{\mathrm{mach}} = 2^{-52}$")
ax.set_xlabel(r"Stream length $N$ [samples]")
ax.set_ylabel("Relative summation error")
ax.set_title("Summation error against stream length")
ax.legend(fontsize=8.5)
plt.show()

assert res_swal["naive_sum"] == 0.0 and res_swal["neumaier_sum"] == 1000.0
assert kahan_err_sud > 0.5 and res_sud["neumaier_abs_error"] < 1.0e-15
assert err_naive_list[-1] > 1.0e5 * err_neu_list[-1]''',
        "post2_sec3_md": r'''**What Demonstration 2 shows.**
- **Zero extra memory, $\mathcal{O}(1)$ state:** Neumaier summation adds just *one scalar compensation register* `c_neu` and four floating-point operations per sample, yet in Case A it recovers the exact sum $1000$ where the naive sum returns $0$.
- **Why symmetric branching matters:** In Case B, classical Kahan lost $0.8584$ ($4 - \pi$) when `-1e16` arrived, whereas Neumaier's `if abs(neu_s) >= abs(fv)` check captured the exact rounding residual in `c_neu` and recovered $\pi + e$ to all printed digits.

---

## 3. Catastrophic Variance Cancellation vs. Welford's Centered Invariant (`welford_streaming_stats`)

The one-pass identity is often recommended: $\sigma^2 = \overline{x^2} - \bar{x}^2 = \frac{1}{N}\sum x_k^2 - \left(\frac{1}{N}\sum x_k\right)^2$. Suppose an industrial pressure sensor measures small turbulent fluctuations $\delta p_k \sim 1\,\mathrm{Pa}$ atop a static line pressure $P_0 = 10^9\,\mathrm{Pa}$ ($1\,\mathrm{GPa}$). Squaring $x_k = P_0 + \delta p_k$ produces $P_0^2 = 10^{18}\,\mathrm{Pa^2}$, where $\mathrm{ulp}(10^{18}) = 128.0\,\mathrm{Pa^2}$. Every fluctuation $\delta p_k^2 \sim 1\,\mathrm{Pa^2}$ is lost before the subtraction $\overline{x^2} - \bar{x}^2$ even happens, and worse, opposing round-to-even errors can make $\overline{x^2} - \bar{x}^2$ **strictly negative**.

**Mental Move #4, Maintain Centered Running Moments** (Welford 1962) updates the running mean $\mu_k$ and sum of squared deviations $M_{2,k} = \sum_{i=1}^k (x_i - \mu_k)^2$ in a single pass via the exact algebraic recurrence:

$$\delta_k = x_k - \mu_{k-1}, \qquad \mu_k = \mu_{k-1} + \frac{\delta_k}{k}, \qquad M_{2,k} = M_{2,k-1} + \delta_k (x_k - \mu_k) \ge 0 \tag{3.1}$$

Because $(x_k - \mu_{k-1})$ and $(x_k - \mu_k) = \frac{k-1}{k}(x_k - \mu_{k-1})$ always share the same sign, every increment added to $M_{2,k}$ is **guaranteed non-negative** in IEEE-754 arithmetic.''',
        "demo3_code": r'''heading("Demonstration 3: Negative textbook variance (-128 Pa^2) against Welford streaming invariant")
# 4-sample 1 GPa pressure burst with exact population variance = +3.0 Pa^2:
p_burst = np.array([1.0e9 + 8.0, 1.0e9 + 8.0, 1.0e9 + 8.0, 1.0e9 + 12.0], dtype=np.float64)
burst_stats = representation_scaling.welford_streaming_stats(p_burst)
print("4-Sample 1 GPa Sensor Burst [1e9+8, 1e9+8, 1e9+8, 1e9+12] (Exact var_pop = +3.0 Pa^2):")
print(f"  Textbook E[x^2] - E[x]^2 = {burst_stats['naive_formula_variance_pop']:+.6f} Pa^2  <-- negative variance")
print(f"  Welford streaming var_pop = {burst_stats['variance_pop']:+.15f} Pa^2")

# Sweep DC baseline offset C from 10^0 to 10^9 Pa on a deterministic unit-scale turbulent signal:
x0 = np.linspace(-math.sqrt(3.0), math.sqrt(3.0), 1001)
var_ref = representation_scaling.welford_streaming_stats(x0)["variance_pop"]
offsets = 10.0 ** np.arange(0, 10, dtype=float)
rel_err_naive, rel_err_welford = [], []

print(f"\n{'Baseline C [Pa]':>15s} | {'Naive var_pop':>16s} | {'Welford var_pop':>16s} | {'Naive RelErr':>13s} | {'Welford RelErr':>14s}")
print("-" * 86)
for c_off in offsets:
    st = representation_scaling.welford_streaming_stats(c_off + x0)
    en = max(abs(st["naive_formula_variance_pop"] - var_ref) / var_ref, 1.0e-17)
    ew = max(abs(st["variance_pop"] - var_ref) / var_ref, 1.0e-17)
    rel_err_naive.append(en)
    rel_err_welford.append(ew)
    print(f"{c_off:15.1e} | {st['naive_formula_variance_pop']:16.6f} | {st['variance_pop']:16.12f} | {en:13.2e} | {ew:14.2e}")

fig, ax = plt.subplots(figsize=(7.6, 4.1))
ax.loglog(offsets, rel_err_naive, "o-", color="#C0392B", lw=2.2, label=r"Textbook $\overline{x^2} - \bar{x}^2$ (scales as $\kappa^2 \varepsilon_{\mathrm{mach}}$)")
ax.loglog(offsets, rel_err_welford, "s--", color="#2166AC", lw=2.2, label=r"Welford centered recurrence (scales as $\kappa \varepsilon_{\mathrm{mach}}$)")
ax.axhline(1.0, color="k", ls=":", lw=1.3, label="100% error ( zero significant digits left )")
ax.set_xlabel(r"Sensor DC offset baseline $C$ [Pa]")
ax.set_ylabel("Relative error in population variance")
ax.set_title("Variance error against the offset of the data")
ax.legend(fontsize=8.3)
plt.show()

assert burst_stats["naive_formula_variance_pop"] == -128.0
assert np.isclose(burst_stats["variance_pop"], 3.0, rtol=1e-15)
assert rel_err_naive[-1] > 1.0 and rel_err_welford[-1] < 1.0e-6''',
        "post3_sec4_md": r'''**What Demonstration 3 shows.**
- **Squared condition-number blowup:** Adding baseline $C$ gives data condition number $\kappa = C / \sigma$. Squaring the raw samples squares the condition number to $\kappa^2 = (C/\sigma)^2$, losing $2 \log_{10}(C/\sigma)$ digits. At $C = 10^8\,\mathrm{Pa}$, $2 \times 8 = 16$ digits are lost (the naive variance is $-2$, a relative error of 3), whereas Welford subtracts the running mean *before* multiplying, losing at most $\kappa \varepsilon_{\mathrm{mach}} \sim 10^{-7}$ at $C = 10^9\,\mathrm{Pa}$.

---

## 4. Overflow & Underflow Immunity via Max-Shift (`stable_logsumexp`)

In statistical mechanics (canonical partition function $Z = \sum_i e^{-\beta E_i}$), Bayesian log-evidence, and neural-network cross-entropy, `float64` `math.exp(z)` overflows to `+inf` for $z > 709.78$ and underflows to `0.0` for $z < -745.13$. **Mental Move #3, Shift Before You Exponentiate** (`representation_scaling.stable_logsumexp`) factors out $m = \max_i z_i$:

$$\log \sum_{i=1}^n e^{z_i} = m + \log \sum_{i=1}^n e^{z_i - m}, \qquad p_i = \frac{e^{z_i - m}}{\sum_{j=1}^n e^{z_j - m}} \tag{4.1}$$

Because $\max_i (z_i - m) = 0$, the largest exponential term is **identically $e^0 = 1.0$**, guaranteeing $1 \le \sum_i e^{z_i - m} \le n$ — so neither overflow nor total underflow can ever occur.''',
        "demo4_code": r'''heading("Demonstration 4: Boltzmann partition functions and softmax under +/-1000 log-weight extremes")
z_base = np.array([-2.0, -0.5, 0.0, 1.2], dtype=np.float64)
shifts = np.array([-1200.0, -800.0, 0.0, 800.0, 1200.0])

ref_res = representation_scaling.stable_logsumexp(z_base)
print(f"{'Shift c':>10s} | {'Naive log(sum(exp))':>20s} | {'Stable LogSumExp':>20s} | {'LSE(z+c) - c Error':>20s} | {'Max |p - p_ref|':>16s}")
print("-" * 98)
for c_sh in shifts:
    z_shifted = z_base + c_sh
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        naive_exp = np.exp(z_shifted)
        naive_lse = float(np.log(np.sum(naive_exp)))
    st_res = representation_scaling.stable_logsumexp(z_shifted)
    shift_inv_err = abs((st_res["log_sum_exp"] - c_sh) - ref_res["log_sum_exp"])
    prob_err = float(np.max(np.abs(st_res["probabilities"] - ref_res["probabilities"])))
    print(f"{c_sh:10.1f} | {str(naive_lse):>20s} | {st_res['log_sum_exp']:20.12f} | {shift_inv_err:20.2e} | {prob_err:16.2e}")
    assert shift_inv_err < 1.0e-12
    assert prob_err < 1.0e-12
    assert np.isclose(np.sum(st_res["probabilities"]), 1.0, atol=1e-15)

# Verify defensive input guards across representation_scaling functions:
for fn, bad_in in [
    (representation_scaling.welford_streaming_stats, (np.array([]),)),
    (representation_scaling.stable_logsumexp, (np.array([]),)),
    (representation_scaling.stable_logsumexp, (np.array([1.0, np.inf]),)),
]:
    caught = False
    try:
        fn(*bad_in)
    except ValueError:
        caught = True
    assert caught
print("\nExact shift equivariance LSE(z + c) == c + LSE(z) and defensive guards verified")''',
        "post4_inside_md": r'''## Inside the algorithm

We inspect the pure-Python/NumPy implementations of `representation_scaling.kahan_babuska_sum` and `representation_scaling.welford_streaming_stats`, and then build the parallel, mergeable variance update of **Chan, Golub & LeVeque (1983)** (`manual_chan_parallel_welford`). Sequential Welford processes one sample at a time, which looks inherently serial, yet Chan proved that two arbitrary summary tuples $(n_A, \mu_A, M_{2,A})$ and $(n_B, \mu_B, M_{2,B})$ computed independently on separate shards can be merged exactly, apart from rounding, via:

$$\delta = \mu_B - \mu_A, \qquad \mu_{AB} = \mu_A + \delta\,\frac{n_B}{n_A + n_B}, \qquad M_{2,AB} = M_{2,A} + M_{2,B} + \delta^2\,\frac{n_A n_B}{n_A + n_B} \tag{5.1}$$''',
        "inside_code": r'''heading("Inside the algorithm: Kahan/Neumaier, Welford and Chan's parallel mergeable variance")
print(show_source(representation_scaling.kahan_babuska_sum))
print(show_source(representation_scaling.welford_streaming_stats))

def _chan_summary_single(chunk: np.ndarray) -> tuple[int, float, float]:
    """Compute (n, mean, M2) on one shard via Welford's recurrence."""
    st = representation_scaling.welford_streaming_stats(chunk)
    return st["count"], st["mean"], st["variance_pop"] * st["count"]

def manual_chan_parallel_welford(chunk_a: np.ndarray, chunk_b: np.ndarray) -> dict:
    """Merge two high-offset sensor shards via Chan's parallel centered-moment invariant."""
    na, mua, m2a = _chan_summary_single(np.asarray(chunk_a, dtype=np.float64))
    nb, mub, m2b = _chan_summary_single(np.asarray(chunk_b, dtype=np.float64))
    nab = na + nb
    delta = mub - mua
    mu_ab = mua + delta * (nb / nab)
    m2_ab = m2a + m2b + (delta * delta) * (na * nb / nab)
    return {
        "count": nab,
        "mean": mu_ab,
        "variance_pop": m2_ab / nab,
        "variance_sample": m2_ab / (nab - 1),
    }

rng_in = np.random.default_rng(101)
high_offset_signal = 5.0e8 + rng_in.normal(loc=2.5, scale=1.75, size=2400)
shard_left, shard_right = high_offset_signal[:950], high_offset_signal[950:]

chan_res = manual_chan_parallel_welford(shard_left, shard_right)
welf_ref = representation_scaling.welford_streaming_stats(high_offset_signal)

print(f"Full-stream Welford var_pop : {welf_ref['variance_pop']:.15f}")
print(f"2-Shard Chan merged var_pop : {chan_res['variance_pop']:.15f}")
print(f"Textbook naive var_pop      : {welf_ref['naive_formula_variance_pop']:.15f}")
print(f"Abs diff |Chan - Welford|   : {abs(chan_res['variance_pop'] - welf_ref['variance_pop']):.2e}")

assert np.isclose(chan_res["mean"], welf_ref["mean"], rtol=1e-15)
assert np.isclose(chan_res["variance_pop"], welf_ref["variance_pop"], rtol=1e-7)
assert np.isclose(chan_res["variance_sample"], welf_ref["variance_sample"], rtol=1e-7)''',
        "check_code": r'''heading("Self-check for the exercises")
assert representation_scaling.ieee754_float64_inspect(1.0)["ulp"] == 2.0 ** -52
assert res_swal["neumaier_sum"] == 1000.0 and res_swal["naive_sum"] == 0.0
assert burst_stats["naive_formula_variance_pop"] < 0.0 and np.isclose(burst_stats["variance_pop"], 3.0)
assert np.isclose(chan_res["variance_pop"], welf_ref["variance_pop"], rtol=1e-7)
print("All checks passed.")''',
        "ex1_problem": r'''Prove via `fractions.Fraction(0.1)` that IEEE-754 `0.1` exceeds $\frac{1}{10}$ by exactly $+2^{-55}/5$, and compare cumulative clock error over $100$ hours ($3{,}600{,}000$ ticks of $0.1\,\mathrm{s}$) across Patriot's 24-bit signed fixed-point register ($1$ sign bit + $23$ fractional bits), `float64` `t += 0.1` accumulation, and integer tick counting `k * 0.1`.''',
        "ex1_code": r'''heading("Exercise 1: Exact binary excess of 0.1 and Patriot 100-hour range-gate drift")
from fractions import Fraction

f_01 = Fraction(0.1)
exact_tenth = Fraction(1, 10)
excess_01 = f_01 - exact_tenth
expected_excess = Fraction(1, 5 * (2 ** 55))
print(f"Fraction(0.1)          = {f_01.numerator} / 2^55")
print(f"Exact excess over 1/10 = {excess_01} == +1 / (5 * 2^55) ({float(excess_01):+.6e} s)")
assert excess_01 == expected_excess

# Patriot 24-bit signed fixed-point register (1 sign bit + 23 fractional bits) chopped 1/10 to 23 bits:
patriot_step = Fraction(int(Fraction(1, 10) * (2 ** 23)), 2 ** 23)  # 838860 / 8388608
patriot_tick_err = exact_tenth - patriot_step                        # 1 / 10485760 s/tick = 9.53674e-8 s
n_ticks_100h = 100 * 3600 * 10                                       # 3,600,000 tenths of a second
patriot_drift_s = float(n_ticks_100h * patriot_tick_err)
scud_miss_m = patriot_drift_s * 1676.0

# Compare repeated float64 addition vs integer tick multiplication over 3,600,000 steps:
t_accum = 0.0
for _ in range(n_ticks_100h):
    t_accum += 0.1
float64_accum_err_s = abs(t_accum - 360000.0)
integer_tick_err_s = abs((n_ticks_100h * 0.1) - 360000.0)

print(f"\nAfter 100 hours ({n_ticks_100h:,d} ticks of 0.1 s = 360,000.0 s):")
print(f"  (a) Patriot 24-bit chopped drift : {patriot_drift_s:.6f} s -> Scud miss @ 1676 m/s = {scud_miss_m:.1f} m")
print(f"  (b) float64 loop `t += 0.1` err  : {float64_accum_err_s:.6e} s")
print(f"  (c) Integer tick `k * 0.1` err   : {integer_tick_err_s:.6e} s")

assert patriot_tick_err == Fraction(4, 5 * (2 ** 23))
assert 0.343 < patriot_drift_s < 0.344 and scud_miss_m > 570.0
assert float64_accum_err_s > 1.0e-6 and integer_tick_err_s == 0.0''',
        "ex1_explain": r'''**Explanation.** Because $10 = 2 \times 5$ has prime factor $5 \neq 2$, $\frac{1}{10} = 0.0\overline{0011}_2$ is an infinite repeating binary fraction. Chopping $1/10$ after $23$ fractional bits loses $2^{-20}/10 \approx 9.537 \times 10^{-8}\,\mathrm{s}$ every tick, growing linearly over $3.6 \times 10^6$ ticks to $0.3433\,\mathrm{s}$ (a Scud travels $575\,\mathrm{m}$ in that time). Storing time as an **integer tick counter `k`** and converting `k * dt` on demand eliminates cumulative drift completely.''',
        "ex2_problem": r'''Quantify catastrophic digit loss in the textbook quadratic root $(-b - \sqrt{b^2 - 4ac})/(2a)$ for $x^2 + b x + 1 = 0$ across $b \in [-10^4, -10^9]$ relative to Vieta's Citardauq invariant $x_2 = c / (a x_1)$, and audit naive `np.log(np.sum(np.exp(z)))` at $\pm 800$.''',
        "ex2_code": r'''heading("Exercise 2: Catastrophic quadratic root cancellation and naive LogSumExp failure")
from fractions import Fraction

b_vals = -(10.0 ** np.arange(4, 10, dtype=float))
err_textbook, err_vieta = [], []
print(f"{'b':>11s} | {'Textbook x2':>18s} | {'Vieta c/(a*x1)':>18s} | {'Textbook RelErr':>15s} | {'Vieta RelErr':>13s}")
print("-" * 86)
for b in b_vals:
    disc = math.sqrt(b * b - 4.0)
    x1_stable = (-b + disc) / 2.0             # Since -b > 0, both terms are positive (zero cancellation)
    x2_naive = (-b - disc) / 2.0              # Subtracts nearly equal numbers when b^2 >> 4
    x2_vieta = 1.0 / x1_stable                # Vieta's product invariant x1 * x2 = c / a = 1
    # High-precision reference via 2-term Newton polish in exact Fraction arithmetic:
    fb = Fraction(int(b))
    x_q = Fraction(1, -int(b))
    for _ in range(3):
        x_q = x_q - (x_q * x_q + fb * x_q + 1) / (2 * x_q + fb)
    x2_true = float(x_q)
    en = max(abs(x2_naive - x2_true) / x2_true, 1.0e-17)
    ev = max(abs(x2_vieta - x2_true) / x2_true, 1.0e-17)
    err_textbook.append(en)
    err_vieta.append(ev)
    print(f"{b:11.1e} | {x2_naive:18.10e} | {x2_vieta:18.10e} | {en:15.2e} | {ev:13.2e}")

with np.errstate(over="ignore", divide="ignore"):
    lse_hi_bad = float(np.log(np.sum(np.exp(np.array([800.0, 801.0, 802.0])))))
    lse_lo_bad = float(np.log(np.sum(np.exp(np.array([-800.0, -799.0, -798.0])))))
lse_hi_ok = representation_scaling.stable_logsumexp(np.array([800.0, 801.0, 802.0]))["log_sum_exp"]
lse_lo_ok = representation_scaling.stable_logsumexp(np.array([-800.0, -799.0, -798.0]))["log_sum_exp"]
print(f"\nNaive LSE(+800..802) = {lse_hi_bad} vs Stable = {lse_hi_ok:.6f}")
print(f"Naive LSE(-800..-798) = {lse_lo_bad} vs Stable = {lse_lo_ok:.6f}")

assert err_textbook[-1] == 1.0 and err_vieta[-1] < 1.0e-15
assert math.isinf(lse_hi_bad) and lse_hi_bad > 0
assert math.isinf(lse_lo_bad) and lse_lo_bad < 0
assert np.isclose(lse_hi_ok - 800.0, lse_lo_ok + 800.0, atol=1e-12)''',
        "ex2_explain": r'''**Explanation.** At $b = -10^9$, $b^2 = 10^{18}$ has $\mathrm{ulp}(10^{18}) = 128 > 4$, so $\sqrt{b^2 - 4} = 10^9$ identically and the textbook numerator $-b - \sqrt{b^2 - 4}$ collapses to **`0.0`** ($100\%$ relative error). Computing the non-cancelling root $x_1 = (-b + \mathrm{sign}(-b)\sqrt{b^2 - 4ac})/(2a)$ first and recovering $x_2 = c/(a x_1)$ via Vieta's invariant maintains full $16$-digit accuracy across every scale.''',
        "ex3_problem": r'''Implement `compensated_dot_and_pairwise_sum(a, b)` returning `np_dot`, `pairwise_dot`, `dot2_compensated`, and `exact_dot` using recursive pairwise product summation and Ogita–Rump–Oishi's error-free `Dot2` transformation (`two_prod` via Veltkamp $2^{27}+1$ splitting and Knuth `two_sum`). Verify on an ill-conditioned dot product with condition number $\kappa > 10^{13}$.''',
        "ex3_code": r'''heading("Exercise 3: Implement it yourself — Ogita-Rump-Oishi Dot2 and pairwise summation")
from fractions import Fraction

def _two_sum(a: float, b: float) -> tuple[float, float]:
    """Knuth error-free transformation: a + b == x + y exactly in IEEE-754."""
    x = a + b
    z = x - a
    y = (a - (x - z)) + (b - z)
    return x, y

def _split_veltkamp(a: float) -> tuple[float, float]:
    """Split 53-bit float64 significand into 26-bit high and 27-bit low parts (2^27 + 1 = 134217729)."""
    c = 134217729.0 * a
    a_hi = c - (c - a)
    a_lo = a - a_hi
    return a_hi, a_lo

def _two_prod(a: float, b: float) -> tuple[float, float]:
    """Dekker/Veltkamp error-free product: a * b == x + y exactly without hardware FMA."""
    x = a * b
    a_hi, a_lo = _split_veltkamp(a)
    b_hi, b_lo = _split_veltkamp(b)
    y = a_lo * b_lo - (((x - a_hi * b_hi) - a_lo * b_hi) - a_hi * b_lo)
    return x, y

def _pairwise_recursive_sum(arr: np.ndarray) -> float:
    n = arr.size
    if n == 0:
        return 0.0
    if n <= 8:
        s = 0.0
        for v in arr:
            s += float(v)
        return s
    mid = n // 2
    return _pairwise_recursive_sum(arr[:mid]) + _pairwise_recursive_sum(arr[mid:])

def compensated_dot_and_pairwise_sum(a: np.ndarray, b: np.ndarray) -> dict:
    """Compare standard dot, pairwise product sum, and Ogita-Rump-Oishi Dot2 against exact rational dot."""
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    if va.size != vb.size or va.size == 0:
        raise ValueError("Require equal-length non-empty 1-D vectors.")

    prods = va * vb
    pw_dot = _pairwise_recursive_sum(prods)

    p, s = _two_prod(float(va[0]), float(vb[0]))
    for i in range(1, va.size):
        h, r = _two_prod(float(va[i]), float(vb[i]))
        p, q = _two_sum(p, h)
        s += q + r
    dot2 = p + s

    exact_q = sum(Fraction(float(x)) * Fraction(float(y)) for x, y in zip(va, vb))
    exact_val = float(exact_q)
    cond_num = float(np.sum(np.abs(va * vb))) / max(abs(exact_val), 1.0e-300)
    return {
        "np_dot": float(np.dot(va, vb)),
        "pairwise_dot": pw_dot,
        "dot2_compensated": dot2,
        "exact_dot": exact_val,
        "condition_number": cond_num,
    }

# Construct ill-conditioned dot product (large 53-bit cancelling pairs + subtle signal, kappa > 1e14):
rng_d = np.random.default_rng(7)
m_half = 256
u_big = rng_d.normal(0.0, 2.0e6, size=m_half)
v_big = rng_d.normal(0.0, 2.0e6, size=m_half)
u_small = rng_d.uniform(0.5, 1.5, size=32)
v_small = rng_d.uniform(0.02, 0.05, size=32)
vec_a = np.concatenate([u_big, u_big, u_small])
vec_b = np.concatenate([v_big, -v_big, v_small])
perm = rng_d.permutation(vec_a.size)
vec_a, vec_b = vec_a[perm], vec_b[perm]

dot_bench = compensated_dot_and_pairwise_sum(vec_a, vec_b)
err_np = abs(dot_bench["np_dot"] - dot_bench["exact_dot"]) / abs(dot_bench["exact_dot"])
err_pw = abs(dot_bench["pairwise_dot"] - dot_bench["exact_dot"]) / abs(dot_bench["exact_dot"])
err_d2 = abs(dot_bench["dot2_compensated"] - dot_bench["exact_dot"]) / abs(dot_bench["exact_dot"])

print(f"Condition number kappa = {dot_bench['condition_number']:.2e}")
print(f"Exact rational dot     = {dot_bench['exact_dot']:+.15f}")
print(f"np.dot                 = {dot_bench['np_dot']:+.15f} (rel err = {err_np:.2e})")
print(f"Pairwise product sum   = {dot_bench['pairwise_dot']:+.15f} (rel err = {err_pw:.2e})")
print(f"Ogita-Rump-Oishi Dot2  = {dot_bench['dot2_compensated']:+.15f} (rel err = {err_d2:.2e})")

assert dot_bench["condition_number"] > 1.0e13
assert err_np > 1.0e-5 and err_d2 < 1.0e-14''',
        "ex3_takeaway": r'''**Summary.** Pairwise summation improves summation error growth from $\mathcal{O}(N\varepsilon)$ to $\mathcal{O}(\varepsilon \log_2 N)$, yet it *cannot* recover low-order product bits already lost inside each rounded `a[i] * b[i]`. Ogita–Rump–Oishi's `Dot2` captures both product rounding (`_two_prod`) and addition rounding (`_two_sum`) into a single scalar accumulator `s`, achieving simulated quadruple-precision ($\varepsilon^2 \sim 10^{-31}$) accuracy in pure `float64`.''',
    },
    {
        "num": r'''01''',
        "slug": r'''01_buckingham_pi_dimensional_reduction_taylor_trinity''',
        "title": r'''1. Dimensional analysis: the Buckingham Pi theorem and Taylor's estimate of the Trinity yield''',
        "hook": r'''In 1947 the United States released J. E. Mack's high-speed film of the Trinity test of 16 July 1945, with the time of each frame and a length scale, while the energy of the explosion remained secret. G. I. Taylor (1950) had worked out the similarity solution of a strong point explosion: the radius $R$ of the blast wave, the time $t$, the energy $E$ and the density of the air $\rho_0$ form a single dimensionless group, $\Pi_1 = R^5 \rho_0 / (E t^2)$, so that $R \propto t^{2/5}$. From the radius–time data of the film he estimated an energy of about $17\,\mathrm{kt}$ of TNT; the radiochemical value made public later is about $21\,\mathrm{kt}$. This lecture uses the same reasoning, **Mental Move 5, Nondimensionalize Before You Sweep**, with exact rational null spaces (`representation_scaling.buckingham_pi_nullspace`), the dimensional matrices in `CANONICAL_DIM_MATRICES` and the 25 radius–time pairs of Taylor's table in `TAYLOR_TRINITY_1945`.''',
        "objectives": [
            r'''Quantify how Buckingham's $\Pi$-Theorem ($p = n - \operatorname{rank}(\mathbf{D})$) reduces exponential parameter-sweep grids from $G^n$ down to $G^{n-r}$ runs across `constants_benchmarks.CANONICAL_DIM_MATRICES`.''',
            r'''Compute exact primitive-integer dimensional nullspace bases solving $\mathbf{D}\boldsymbol{\pi} = \mathbf{0}$ via `representation_scaling.buckingham_pi_nullspace` without floating-point SVD basis mixing.''',
            r'''Reproduce G. I. Taylor's 1950 Trinity blast-wave analysis on `constants_benchmarks.TAYLOR_TRINITY_1945`, verifying the $t^{2/5}$ scaling law and extracting explosive yield in kilotons of TNT.''',
            r'''Collapse multi-fluid dimensional experimental scatter onto universal master curves ($\mathrm{Eu}$ vs. $\mathrm{Re}$) and design dynamically similar scale-model tests.''',
        ],
        "sec1_md": r'''## 1. Dimensional Homogeneity as Linear Algebra & The Curse of Parameter Sweeps

### 1.1 The Dimensional Matrix $\mathbf{D}$ and Rank–Nullity
Every physical law $f(q_1, q_2, \dots, q_n) = 0$ must hold whether length is measured in metres, centimetres or furlongs (**scale-invariance symmetry**). If $m$ base dimensions (such as $[M, L, T, \Theta]$) describe each variable's dimensions as $[q_j] = \prod_{i=1}^m D_{i}^{\,d_{ij}}$, any dimensionless product $\Pi = \prod_{j=1}^n q_j^{\pi_j}$ satisfies $[\Pi] = 1$ if and only if its exponent vector $\boldsymbol{\pi} \in \mathbb{Q}^n$ lies in the **right nullspace** of the $m \times n$ dimensional matrix $\mathbf{D} = (d_{ij})$:

$$\mathbf{D}\,\boldsymbol{\pi} = \mathbf{0} \implies p = \dim \ker(\mathbf{D}) = n - \operatorname{rank}(\mathbf{D}) \tag{1.1}$$

**Mental Move #5, Nondimensionalize Before You Sweep:** Sweeping $G = 10$ values per input across $n = 7$ convective heat-transfer variables (`h, D, k, rho, U, mu, cp`) executes $10^7 = 10{,}000{,}000$ CFD runs ($10^{n-1} = 10^6$ independent conditions for the output `h`). Nondimensionalizing collapses the problem to $p = 7 - 4 = 3$ dimensionless groups ($\mathrm{Nu} = \phi(\mathrm{Re}, \mathrm{Pr})$), requiring only $10^{p-1} = 10^2 = 100$ runs, a $10{,}000$-fold reduction.''',
        "demo1_code": r'''heading("Demonstration 1: Exact rational nullspaces and grid-sweep compression across CANONICAL_DIM_MATRICES")
g_pts = 10
print(f"{'Physical System':30s} | {'n':>2s} | {'rank':>4s} | {'p=n-r':>5s} | {'Sweep Gain':>11s} | {'Primitive Integer Pi Basis'}")
print("-" * 110)
for key, spec in constants_benchmarks.CANONICAL_DIM_MATRICES.items():
    res = representation_scaling.buckingham_pi_nullspace(spec["matrix"], spec["variables"])
    n_v = len(spec["variables"])
    r_d = res["rank"]
    p_g = res["n_pi_groups"]
    # Independent input sweep compression for predicting 1 target variable: G^(n-1) -> G^(p-1) = G^r:
    sweep_gain = g_pts ** r_d
    groups_str = " ;  ".join(res["formatted_groups"])
    print(f"{key:30s} | {n_v:2d} | {r_d:4d} | {p_g:5d} | {sweep_gain:9,d}x | {groups_str}")
    assert res["nullspace_residual"] == 0.0
    assert p_g == n_v - r_d

blast_res = representation_scaling.buckingham_pi_nullspace(
    constants_benchmarks.CANONICAL_DIM_MATRICES["taylor_blast_wave"]["matrix"],
    constants_benchmarks.CANONICAL_DIM_MATRICES["taylor_blast_wave"]["variables"],
)
assert blast_res["n_pi_groups"] == 1
assert blast_res["pi_exponents"].tolist() == [[5, -2, -1, 1]]''',
        "post1_sec2_md": r'''**What Demonstration 1 shows.**
- **Zero-parameter curves:** For `taylor_blast_wave` (`R, t, E, rho0`), $n = 4$ and $\operatorname{rank}(\mathbf{D}) = 3 \implies p = 1$ group: $\Pi_1 = R^5 \rho_0 / (t^2 E) = \text{const}$. Writing $S(\gamma) \equiv \Pi_1^{1/5}$ immediately dictates the exact power-law exponent $R(t) = S(\gamma)\,(E/\rho_0)^{1/5}\,t^{2/5}$ from linear algebra alone; solving the equations of gas dynamics is needed only for the constant $S(\gamma)$.

---

## 2. Taylor's estimate of the Trinity yield (`TAYLOR_TRINITY_1945`)

Rearranging $\Pi_1^{1/5} = R\,(\rho_0 / E)^{1/5}\,t^{-2/5} = S(\gamma)$ (where Taylor integrated the self-similar Sedov–Taylor ODE for diatomic air $\gamma = 1.4$ to obtain $S_{1.4} = 1.033$) gives two predictions for the 25 radius–time pairs measured from Mack's film (`constants_benchmarks.TAYLOR_TRINITY_1945`):
1. Plotting $\log_{10} R$ against $\log_{10} t$ must form a **straight line of exact slope $2/5 = 0.400$** across nearly three orders of magnitude in time ($0.10\,\mathrm{ms}$ to $62\,\mathrm{ms}$).
2. Rescaling every radius measurement into the invariant $C_i \equiv R_i\,t_i^{-2/5}$ collapses the entire expanding shock trajectory onto a **constant horizontal plateau**, from which the classified yield is:

$$E = \rho_0 \left(\frac{\langle R\,t^{-2/5} \rangle}{S(\gamma)}\right)^5 \quad [\mathrm{J}], \qquad Y_{\mathrm{TNT}} = \frac{E}{4.184 \times 10^{12}\ \mathrm{J/kt}} \tag{2.1}$$''',
        "demo2_code": r'''heading("Demonstration 2: Taylor's (1950) estimate of the Trinity energy from 25 frames")
trin = constants_benchmarks.TAYLOR_TRINITY_1945
t_s = trin["time_s"]
r_m = trin["radius_m"]
rho0 = trin["rho_air_kg_m3"]
s_gam = trin["S_gamma_1p4"]
j_per_kt = trin["joules_per_kiloton_tnt"]

# 1. Unconstrained empirical log-log regression log10(R) = slope * log10(t) + intercept:
emp_slope, emp_intercept = np.polyfit(np.log10(t_s), np.log10(r_m), 1)

# 2. Evaluate Taylor's collapsed invariant C_i = R_i * t_i^(-2/5) [m * s^(-2/5)]:
collapsed_c = r_m * (t_s ** (-0.4))
c_mean = float(np.mean(collapsed_c))
c_rel_std = float(np.std(collapsed_c, ddof=1) / c_mean)

# 3. Deduce the explosive energy E [J] and kilotons of TNT:
e_joules = rho0 * ((c_mean / s_gam) ** 5)
yield_kt_tnt = e_joules / j_per_kt

print(f"Empirical log-log slope d(log R)/d(log t) : {emp_slope:.4f}  (Exact Buckingham Pi exponent = 2/5 = 0.4000)")
print(f"Collapsed invariant <R * t^(-2/5)>        : {c_mean:.2f} m*s^(-2/5) (scatter CV = {100*c_rel_std:.2f}% over 620x time span)")
print(f"Deduced Trinity Energy E                  : {e_joules:.3e} J  ->  Yield = {yield_kt_tnt:.2f} kilotons TNT")

t_smooth = np.logspace(np.log10(t_s[0]) - 0.1, np.log10(t_s[-1]) + 0.1, 200)
r_theory = c_mean * (t_smooth ** 0.4)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax1.loglog(t_s * 1e3, r_m, "o", color="#C0392B", ms=5.5, label="Mack camera data (1945)")
ax1.loglog(t_smooth * 1e3, r_theory, "-", color="#2166AC", lw=2.1, label=r"Taylor law $R \propto t^{2/5}$ (slope $= 0.400$)")
ax1.set_xlabel(r"Time after detonation $t$ [ms]")
ax1.set_ylabel(r"Fireball shock radius $R$ [m]")
ax1.set_title("Blast-wave radius of the Trinity explosion")
ax1.legend(fontsize=8.3)

ax2.semilogx(t_s * 1e3, collapsed_c, "s-", color="#2E8B57", lw=1.6, ms=5.0, label=r"Frame-by-frame $R_i t_i^{-2/5}$")
ax2.axhline(c_mean, color="#2166AC", ls="--", lw=2.0, label=f"Mean plateau = {c_mean:.1f} -> {yield_kt_tnt:.1f} kt TNT")
ax2.set_ylim(0.80 * c_mean, 1.20 * c_mean)
ax2.set_xlabel(r"Time after detonation $t$ [ms]")
ax2.set_ylabel(r"Collapsed invariant $R\,t^{-2/5}$ [$\mathrm{m\,s^{-2/5}}$]")
ax2.set_title("$R\\,t^{-2/5}$ is nearly constant")
ax2.legend(fontsize=8.3)
label_panels(fig)
plt.show()

assert abs(emp_slope - 0.40) < 0.012
assert c_rel_std < 0.06
assert 16.0 < yield_kt_tnt < 19.5''',
        "post2_sec3_md": r'''- **Sensitivity to the constant:** Because $E \propto C^5$, a 1 % error in $C = R\,t^{-2/5}$ is a 5 % error in the energy. Over the 25 frames $C$ has a coefficient of variation of 5.4 %, the fitted log–log slope is 0.406 against 2/5, and the mean of $C$ gives $16.4\,\mathrm{kt}$ of TNT, close to Taylor's own estimate of about $17\,\mathrm{kt}$ and below the radiochemical value of about $21\,\mathrm{kt}$.

---

## 3. Collapsing Multi-Fluid Pipe Pressure-Drop Scatter onto One Master Curve

Consider flow in smooth circular pipes, governed by the $5$ variables `(dP_per_L, rho, U, D, mu)`, for five fluids: air, water, a light crude oil, a glycerol–water mixture and liquid sodium. The data are synthetic: pressure gradients computed from the laminar law $f_D = 64/\mathrm{Re}$ blended into the Blasius law $f_D = 0.3164\,\mathrm{Re}^{-1/4}$, with 1.5 % random noise, for representative densities and viscosities. Plotting raw pressure gradient $\Delta P / L\,[\mathrm{Pa/m}]$ against velocity $U\,[\mathrm{m/s}]$ gives a scattered cloud. Applying `buckingham_pi_nullspace` yields $5 - 3 = 2$ groups:

$$\Pi_1 = \frac{(\Delta P / L)\,D}{\rho U^2} = \frac{f_D}{2}, \qquad \Pi_2 = \frac{\mu}{\rho U D} = \frac{1}{\mathrm{Re}} \tag{3.1}$$

All smooth-pipe data for Newtonian fluids must therefore fall on one curve $\Pi_1 = \phi(\mathrm{Re})$. (The library returns $\Pi_1$ and $\Pi_1\Pi_2$ as its basis; any product of powers of the groups is also a group.)''',
        "demo3_code": r'''heading("Demonstration 3: Collapsing 5-fluid dimensional scatter onto the universal Moody/Blasius curve")
pipe_spec = constants_benchmarks.CANONICAL_DIM_MATRICES["pipe_pressure_drop"]
smooth_mat = pipe_spec["matrix"][:, :5]
smooth_vars = pipe_spec["variables"][:5]
smooth_pi = representation_scaling.buckingham_pi_nullspace(smooth_mat, smooth_vars)
print("Smooth-pipe Pi groups:", smooth_pi["formatted_groups"])

fluids = [
    ("Dry air (1 bar)", 1.20, 1.81e-5, "#2166AC", "o"),
    ("Liquid water (20 °C)", 998.0, 1.00e-3, "#2E8B57", "s"),
    ("Light crude oil", 860.0, 1.40e-2, "#C0392B", "^"),
    ("Glycerol-water 75%", 1195.0, 3.50e-2, "#7B4FA3", "D"),
    ("Liquid sodium (400 °C)", 856.0, 2.80e-4, "#E08214", "v"),
]

rng_p = np.random.default_rng(2026)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
all_re, all_eu, all_theory = [], [], []

for label, rho_f, mu_f, col, mk in fluids:
    d_arr = rng_p.uniform(0.008, 0.25, size=36)
    u_arr = 10.0 ** rng_p.uniform(-1.3, 1.2, size=36)
    re_arr = rho_f * u_arr * d_arr / mu_f
    # Smooth-pipe Darcy friction factor (laminar 64/Re blended smoothly into turbulent Blasius 0.3164*Re^-0.25):
    f_lam = 64.0 / re_arr
    f_turb = 0.3164 * (re_arr ** (-0.25))
    w_turb = 1.0 / (1.0 + np.exp(-(re_arr - 2600.0) / 350.0))
    f_true = (1.0 - w_turb) * f_lam + w_turb * f_turb
    dp_dx = (f_true / d_arr) * 0.5 * rho_f * (u_arr ** 2) * rng_p.normal(1.0, 0.015, size=36)
    eu_pi1 = dp_dx * d_arr / (rho_f * (u_arr ** 2))

    ax1.loglog(u_arr, dp_dx, mk, color=col, ms=4.8, alpha=0.8, label=label)
    ax2.loglog(re_arr, 2.0 * eu_pi1, mk, color=col, ms=4.8, alpha=0.8, label=label)
    all_re.extend(re_arr.tolist())
    all_eu.extend((2.0 * eu_pi1).tolist())
    all_theory.extend(f_true.tolist())

re_grid = np.logspace(1.5, 6.2, 300)
w_g = 1.0 / (1.0 + np.exp(-(re_grid - 2600.0) / 350.0))
ax2.loglog(re_grid, (1.0 - w_g) * (64.0 / re_grid) + w_g * (0.3164 * re_grid ** -0.25), "k-", lw=1.8, label="Master law")

ax1.set_xlabel(r"Mean pipe velocity $U$ [m/s]")
ax1.set_ylabel(r"Pressure gradient $\Delta P / L$ [Pa/m]")
ax1.set_title("Dimensional data for five fluids")
ax1.legend(fontsize=7.3)

ax2.set_xlabel(r"Reynolds number $\mathrm{Re} = \rho U D / \mu$")
ax2.set_ylabel(r"Darcy factor $f_D = 2\,\Pi_1 = 2(\Delta P/L)D/(\rho U^2)$")
ax2.set_title(r"Buckingham-$\Pi$ collapse onto one curve")
ax2.legend(fontsize=7.3)
label_panels(fig)
plt.show()

rel_collapse_rms = float(np.sqrt(np.mean(((np.array(all_eu) - np.array(all_theory)) / np.array(all_theory)) ** 2)))
print(f"Collapsed 180 multi-fluid points onto 1 curve with RMS scatter = {100*rel_collapse_rms:.2f}% (pure measurement noise = 1.50%)")
assert smooth_pi["n_pi_groups"] == 2
assert rel_collapse_rms < 0.025''',
        "post3_sec4_md": r'''- **Transfer between fluids:** The 180 synthetic points of five fluids fall on one curve with an r.m.s. scatter of 1.58 %, essentially the 1.5 % noise put into the data. A curve measured with water in a laboratory tube therefore predicts the pressure drop of liquid sodium at the same Reynolds number.

---

## 4. Dynamic Similitude & Scale-Model Wind-Tunnel Design

Suppose we test a $1:8$ geometric scale model ($L_m / L_p = 1/8$) of an underwater autonomous hull moving at $U_p = 4.0\,\mathrm{m/s}$ in seawater ($\nu_p = 1.05 \times 10^{-6}\,\mathrm{m^2/s}$) inside a pressurized dry-air wind tunnel at $20\,\mathrm{bar}$ ($\rho_m = 23.8\,\mathrm{kg/m^3}, \mu_m = 1.82 \times 10^{-5}\,\mathrm{Pa\cdot s}$). Matching $\mathrm{Re}_m = \mathrm{Re}_p$ and force coefficient $C_D = F / (\frac{1}{2}\rho U^2 L^2)$ determines the exact tunnel speed $U_m$ and full-scale drag $F_p$.''',
        "demo4_code": r'''heading("Demonstration 4: Dynamic similitude scaling (20-bar compressed-air tunnel -> seawater prototype)")
l_proto, u_proto, rho_proto, mu_proto = 3.20, 4.00, 1025.0, 1.076e-3
l_model = l_proto / 8.0
rho_model, mu_model = 23.80, 1.82e-5  # 20-bar compressed air reduces kinematic viscosity 20x

re_proto = rho_proto * u_proto * l_proto / mu_proto
# Match Re_model == Re_proto -> u_model = re_proto * mu_model / (rho_model * l_model):
u_model = re_proto * mu_model / (rho_model * l_model)
mach_model = u_model / 343.0

# Suppose wind-tunnel sting balance measures F_model = 48.5 N on the 1:8 model:
f_model = 48.5
cd_matched = f_model / (0.5 * rho_model * (u_model ** 2) * (l_model ** 2))
f_proto_pred = cd_matched * (0.5 * rho_proto * (u_proto ** 2) * (l_proto ** 2))

print(f"Prototype Re_p = {re_proto:.3e} | Required 20-bar tunnel speed U_m = {u_model:.2f} m/s (Mach = {mach_model:.3f} < 0.3)")
print(f"Matched Drag Coefficient C_D = {cd_matched:.4f} -> Full-scale seawater drag F_p = {f_proto_pred:.1f} N")

re_model_check = rho_model * u_model * l_model / mu_model
assert np.isclose(re_model_check, re_proto, rtol=1e-14)
assert mach_model < 0.30  # Unpressurized 1-bar air would require ~460 m/s (supersonic Mach 1.35 — invalid)

# Verify defensive input validation in buckingham_pi_nullspace:
for bad_args in [(np.array([1, 2, 3]), None), (np.zeros((0, 3)), None), (np.ones((2, 3)), ["a", "b"])]:
    caught = False
    try:
        representation_scaling.buckingham_pi_nullspace(*bad_args)
    except ValueError:
        caught = True
    assert caught
print("Similitude scaling (why NACA built variable-density compressed-air tunnels) and guards verified")''',
        "post4_inside_md": r'''## Inside the algorithm

Why does `representation_scaling.buckingham_pi_nullspace` perform Gaussian elimination over exact `fractions.Fraction` objects instead of calling `np.linalg.svd(D)`? We inspect `buckingham_pi_nullspace` and write `manual_svd_vs_rational_pi(dim_matrix)` to compare the floating-point SVD nullspace basis against exact rational RREF: SVD rotates the nullspace by arbitrary orthogonal matrices, producing non-integer exponents such as `-0.3387, 0.2365` instead of the integers of `Nu`, `Re` and `Pr`, even though **both bases span the exact same linear subspace** (verified via orthogonal projector equality $\mathbf{P}_{\mathrm{SVD}} = \mathbf{P}_{\mathrm{RREF}}$).''',
        "inside_code": r'''heading("Inside the algorithm: Exact rational RREF against floating-point SVD nullspace mixing")
print(show_source(representation_scaling.buckingham_pi_nullspace))

def manual_svd_vs_rational_pi(dim_matrix: np.ndarray, var_names: list[str]) -> dict:
    """Compare floating-point SVD nullspace vectors against exact Fraction RREF integer exponents."""
    d_mat = np.asarray(dim_matrix, dtype=float)
    _, s_vals, vt = np.linalg.svd(d_mat, full_matrices=True)
    tol = max(d_mat.shape) * np.spacing(float(np.max(s_vals)))
    rank_svd = int(np.sum(s_vals > tol))
    v_null_svd = vt[rank_svd:, :]  # Shape (p, n), orthonormal rows

    rat_res = representation_scaling.buckingham_pi_nullspace(dim_matrix, var_names)
    b_rat = rat_res["pi_exponents"].astype(float)  # Shape (p, n), primitive integer rows

    # Orthogonal projection matrices onto ker(D): P = V^T V == B^T (B B^T)^(-1) B
    proj_svd = v_null_svd.T @ v_null_svd
    proj_rat = b_rat.T @ np.linalg.inv(b_rat @ b_rat.T) @ b_rat
    return {
        "svd_basis_rows": v_null_svd,
        "rational_integer_rows": rat_res["pi_exponents"],
        "formatted_groups": rat_res["formatted_groups"],
        "projector_max_diff": float(np.max(np.abs(proj_svd - proj_rat))),
    }

conv_spec = constants_benchmarks.CANONICAL_DIM_MATRICES["convective_heat_transfer"]
cmp_null = manual_svd_vs_rational_pi(conv_spec["matrix"], conv_spec["variables"])
print("Variables:", conv_spec["variables"])
print("SVD Nullspace Row 0 (mixed irrational decimals):", np.round(cmp_null["svd_basis_rows"][0], 4))
print("Rational RREF Integer Rows:\n", cmp_null["rational_integer_rows"])
print("Clean Physical Groups:", cmp_null["formatted_groups"])
print(f"Subspace Projector Max |P_SVD - P_Rational| = {cmp_null['projector_max_diff']:.2e}")

assert cmp_null["projector_max_diff"] < 1.0e-14''',
        "check_code": r'''heading("Self-check for the exercises")
assert abs(emp_slope - 0.40) < 0.012 and 16.0 < yield_kt_tnt < 19.5
assert smooth_pi["n_pi_groups"] == 2 and rel_collapse_rms < 0.025
assert cmp_null["projector_max_diff"] < 1.0e-14
print("All checks passed.")''',
        "ex1_problem": r'''Use `representation_scaling.buckingham_pi_nullspace` on `(T_period, L, m, g)` and `CANONICAL_DIM_MATRICES['capillary_droplet_oscillation']`, and verify numerical invariance of the capillary $\Pi$-groups across SI, CGS, and Imperial (`slug, ft, s`) unit systems.''',
        "ex1_code": r'''heading("Exercise 1: Pendulum mass independence, capillary droplets and multi-unit invariance")
# (a) Simple pendulum variables: [T_period (s), L (m), m (kg), g (m/s^2)] over [M, L, T]:
d_pend = np.array([
    [0, 0, 1, 0],   # M: only m has mass
    [0, 1, 0, 1],   # L
    [1, 0, 0, -2],  # T
], dtype=int)
pend_res = representation_scaling.buckingham_pi_nullspace(d_pend, ["T_period", "L", "m", "g"])
print("Pendulum Pi group:", pend_res["formatted_groups"], "| Exponents:", pend_res["pi_exponents"].tolist())
assert pend_res["n_pi_groups"] == 1
assert pend_res["pi_exponents"][0, 2] == 0  # Mass m strictly has exponent 0

# (b) Capillary droplet oscillation: [omega, R, rho, sigma, mu] over [M, L, T]:
cap_spec = constants_benchmarks.CANONICAL_DIM_MATRICES["capillary_droplet_oscillation"]
cap_res = representation_scaling.buckingham_pi_nullspace(cap_spec["matrix"], cap_spec["variables"])
print("Capillary Droplet Pi groups:", cap_res["formatted_groups"])

# Verify exact numerical invariance of Pi_1 and Pi_2 across SI -> CGS -> Imperial (slug, ft, s):
val_si = np.array([1250.0, 1.2e-3, 998.0, 0.0728, 1.00e-3])  # [rad/s, m, kg/m^3, N/m (kg/s^2), Pa*s (kg/(m*s))]
# Unit conversion multipliers for base dimensions (M_scale, L_scale, T_scale):
unit_systems = {
    "SI (kg, m, s)": (1.0, 1.0, 1.0),
    "CGS (g, cm, s)": (1000.0, 100.0, 1.0),
    "Imperial (slug, ft, s)": (1.0 / 14.5939029, 1.0 / 0.3048, 1.0),
}
pi_evals = {}
for sys_name, (m_sc, l_sc, t_sc) in unit_systems.items():
    base_scales = np.array([m_sc, l_sc, t_sc])
    var_scales = np.prod(base_scales[:, None] ** cap_spec["matrix"], axis=0)
    val_converted = val_si * var_scales
    pis = np.array([np.prod(val_converted ** exp_row) for exp_row in cap_res["pi_exponents"]])
    pi_evals[sys_name] = pis
    print(f"  {sys_name:24s} -> Pi values = {pis}")

assert np.allclose(pi_evals["SI (kg, m, s)"], pi_evals["CGS (g, cm, s)"], rtol=1e-14)
assert np.allclose(pi_evals["SI (kg, m, s)"], pi_evals["Imperial (slug, ft, s)"], rtol=1e-14)''',
        "ex1_explain": r'''**Explanation.** Because mass $M$ appears *only* in column `m` of the pendulum matrix (`[0, 0, 1, 0]`), $\mathbf{D}\boldsymbol{\pi} = \mathbf{0}$ forces $1 \cdot \pi_m = 0$, proving without solving Newton's ODE that $T \sqrt{g/L} = \text{const}$ is independent of mass even at large amplitudes $\theta_0$. For capillary droplets, scaling base units multiplies $\mathbf{q}$ by $s_i^{d_{ij}}$, which cancels identically via $\sum_j d_{ij} \pi_j = 0$.''',
        "ex2_problem": r'''Audit (a) omitting gravity $g$ in free-surface ship hull scaling (`1:25` tow-tank test of a $150\,\mathrm{m}$ ship cruising at $10\,\mathrm{m/s}$), and (b) adding a redundant `Force` row (`Force = M L T^-2`) to a 4-variable Hookean spring-mass matrix where naive $n - m = 0$ fails.''',
        "ex2_code": r'''heading("Exercise 2: Missing Froude number in ship wave drag and redundant base dimensions (rank < m)")
# (a) Ship drag WITHOUT gravity g: [F_drag, rho, U, L, mu] vs WITH gravity g: [F_drag, rho, U, L, mu, g]
d_ship_no_g = np.array([
    [1, 1, 0, 0, 1],    # M
    [1, -3, 1, 1, -1],  # L
    [-2, 0, -1, 0, -1], # T
], dtype=int)
d_ship_with_g = np.column_stack([d_ship_no_g, [0, 1, -2]])
res_no_g = representation_scaling.buckingham_pi_nullspace(d_ship_no_g, ["F", "rho", "U", "L", "mu"])
res_with_g = representation_scaling.buckingham_pi_nullspace(d_ship_with_g, ["F", "rho", "U", "L", "mu", "g"])

l_ship, u_ship, g_acc = 150.0, 10.0, 9.81
l_tow = l_ship / 25.0  # 6.0 m tow-tank model in same water (nu_m == nu_p)
u_tow_re_only = u_ship * (l_ship / l_tow)            # Matching Re alone demands 250 m/s
u_tow_froude = u_ship * math.sqrt(l_tow / l_ship)    # Matching Fr = U/sqrt(g*L) demands 2.0 m/s
fr_ship = u_ship / math.sqrt(g_acc * l_ship)
fr_re_mistake = u_tow_re_only / math.sqrt(g_acc * l_tow)

print("Without g groups :", res_no_g["formatted_groups"])
print("With g groups    :", res_with_g["formatted_groups"])
print(f"1:25 Tow Tank: Re-matching speed = {u_tow_re_only:.1f} m/s (Fr = {fr_re_mistake:.2f} vs ship Fr = {fr_ship:.3f})")
print(f"Froude-matched tow speed         = {u_tow_froude:.2f} m/s (William Froude's residual-wave-drag law)")

# (b) Redundant 4th row [M, L, T, Force] for spring oscillator (omega [T^-1], m [M], k_spring [Force * L^-1], A_amp [L])
# Expressing k_spring as Force^1 * L^-1 while m is M^1 — Wait: if Force is related via Newton F = M L T^-2,
# writing each column in [M, L, T, (M+L-2T linear combo)] creates rank 3 < m = 4
d_3row = np.array([
    [0, 1, 1, 0],    # M: [omega, m, k_spring, x0] -> wait: let's include g or damping c [M T^-1]
    [0, 0, 0, 1],    # L
    [-1, 0, -2, 0],  # T
], dtype=int)
# Row 4 is a redundant linear combination (e.g. Energy-dimension row = 1*M + 2*L - 2*T):
d_redundant_4x4 = np.vstack([d_3row, d_3row[0] + 2 * d_3row[1] - 2 * d_3row[2]])
naive_n_minus_m = d_redundant_4x4.shape[1] - d_redundant_4x4.shape[0]
red_res = representation_scaling.buckingham_pi_nullspace(d_redundant_4x4, ["omega", "m", "k_s", "x0"])
print(f"\nRedundant 4x4 matrix: naive (n - m) = {naive_n_minus_m} groups, TRUE rank = {red_res['rank']} -> {red_res['n_pi_groups']} Pi group: {red_res['formatted_groups']}")

assert res_no_g["n_pi_groups"] == 2 and res_with_g["n_pi_groups"] == 3
assert fr_re_mistake > 100.0 * fr_ship
assert naive_n_minus_m == 0 and red_res["rank"] == 3 and red_res["n_pi_groups"] == 1''',
        "ex2_explain": r'''**Explanation.** Omitting $g$ silently assumes surface gravity waves carry zero energy, and leads to towing a $6\,\mathrm{m}$ model at $250\,\mathrm{m/s}$ ($\mathrm{Fr} = 32.6$ against $0.26$ for the ship); matching $\mathrm{Fr}$ gives $2.00\,\mathrm{m/s}$. In part (b), Buckingham's theorem is $p = n - \operatorname{rank}(\mathbf{D})$, **never** $n - m$; linearly dependent dimensional rows reduce $\operatorname{rank}(\mathbf{D}) < m$, which exact RREF detects automatically.''',
        "ex3_problem": r'''Implement `nondimensional_data_collapse_fitter(dim_matrix, data_columns, target_col=0, var_names=None)` that isolates `target_col` into $\Pi_{\mathrm{out}}$ (exponent $+1$) by placing repeating basis variables before `target_col`, computes all input $\Pi_k$, and fits $\Pi_{\mathrm{out}} = C \prod_k \Pi_k^{\alpha_k}$ in log space. Test on synthetic multi-fluid convective heat-transfer data governed by Dittus–Boelter $\mathrm{Nu} = 0.023\,\mathrm{Re}^{0.80}\,\mathrm{Pr}^{0.40}$.''',
        "ex3_code": r'''heading("Exercise 3: Implement it yourself — automated Buckingham-Pi power-law data fitter")
def nondimensional_data_collapse_fitter(
    dim_matrix: np.ndarray,
    data_columns: np.ndarray,
    target_col: int = 0,
    var_names: list[str] | None = None,
) -> dict:
    """Isolate target_col in a dimensionless output Pi group and fit Pi_out = C * prod(Pi_k^alpha_k)."""
    d_mat = np.asarray(dim_matrix, dtype=int)
    x_data = np.asarray(data_columns, dtype=float)
    m_dims, n_vars = d_mat.shape
    if x_data.ndim != 2 or x_data.shape[1] != n_vars or np.any(x_data <= 0.0):
        raise ValueError("data_columns must be strictly positive of shape (n_samples, n_vars).")
    names = [f"v{j}" for j in range(n_vars)] if var_names is None else list(var_names)

    # Permute target_col to the LAST column so pivot selection picks repeating variables from non-target columns first:
    other_cols = [c for c in range(n_vars) if c != target_col]
    perm = other_cols + [target_col]
    inv_perm = np.argsort(perm)
    res_p = representation_scaling.buckingham_pi_nullspace(d_mat[:, perm], [names[c] for c in perm])
    if (n_vars - 1) not in res_p["free_columns"]:
        raise ValueError("target_col cannot be made dimensionless by the remaining variables")

    pi_exp_perm = res_p["pi_exponents"].astype(float)
    # Last row corresponds to free column (n_vars - 1) == target_col; normalize so target_col has exponent +1.0:
    out_row_p = pi_exp_perm[-1] / pi_exp_perm[-1, -1]
    in_rows_p = pi_exp_perm[:-1]

    out_exp_orig = out_row_p[inv_perm]
    in_exps_orig = in_rows_p[:, inv_perm]

    log_x = np.log(x_data)
    log_pi_out = log_x @ out_exp_orig
    log_pi_in = log_x @ in_exps_orig.T  # Shape (n_samples, p - 1)

    design = np.column_stack([np.ones(x_data.shape[0]), log_pi_in])
    coeffs, _, _, _ = np.linalg.lstsq(design, log_pi_out, rcond=None)
    pred_log_out = design @ coeffs
    ss_res = float(np.sum((log_pi_out - pred_log_out) ** 2))
    ss_tot = float(np.sum((log_pi_out - np.mean(log_pi_out)) ** 2))
    r2_log = 1.0 - ss_res / max(ss_tot, 1.0e-30)

    # Implied dimensional power-law exponents on original variables: h ~ C * prod_{j != target} q_j^beta_j
    implied_var_exponents = -out_exp_orig.copy()
    implied_var_exponents[target_col] = 0.0
    for k_idx, alpha_k in enumerate(coeffs[1:]):
        implied_var_exponents += alpha_k * in_exps_orig[k_idx]

    return {
        "prefactor_C": float(math.exp(coeffs[0])),
        "pi_alphas": coeffs[1:],
        "out_pi_exponents": out_exp_orig,
        "in_pi_exponents": in_exps_orig,
        "implied_variable_exponents": implied_var_exponents,
        "r2_log_space": r2_log,
    }

# Test on 7-variable Convective Heat Transfer: Nu = h*D/k = 0.023 * Re^0.80 * Pr^0.40
# Implies h = 0.023 * D^(-0.20) * k^(0.60) * rho^(0.80) * U^(0.80) * mu^(-0.40) * cp^(0.40)
conv = constants_benchmarks.CANONICAL_DIM_MATRICES["convective_heat_transfer"]
rng_ht = np.random.default_rng(17)
n_samp = 240
D_v = 10.0 ** rng_ht.uniform(-2.0, -0.3, size=n_samp)
k_v = 10.0 ** rng_ht.uniform(-1.6, 1.8, size=n_samp)
rho_v = 10.0 ** rng_ht.uniform(0.0, 3.1, size=n_samp)
U_v = 10.0 ** rng_ht.uniform(-0.3, 1.4, size=n_samp)
mu_v = 10.0 ** rng_ht.uniform(-4.8, -1.5, size=n_samp)
cp_v = 10.0 ** rng_ht.uniform(2.9, 3.7, size=n_samp)

re_v = rho_v * U_v * D_v / mu_v
pr_v = cp_v * mu_v / k_v
h_v = (k_v / D_v) * (0.023 * (re_v ** 0.80) * (pr_v ** 0.40))
data_7d = np.column_stack([h_v, D_v, k_v, rho_v, U_v, mu_v, cp_v])

fit_ht = nondimensional_data_collapse_fitter(conv["matrix"], data_7d, target_col=0, var_names=conv["variables"])
expected_var_exps = np.array([0.0, -0.20, 0.60, 0.80, 0.80, -0.40, 0.40])
print(f"Recovered prefactor C            : {fit_ht['prefactor_C']:.6f}  (Exact Dittus-Boelter = 0.023000)")
print(f"Log-space collapse R^2           : {fit_ht['r2_log_space']:.12f}")
print("Recovered variable exponents     :", np.round(fit_ht["implied_variable_exponents"], 6))
print("Exact Dittus-Boelter exponents   :", expected_var_exps)

assert np.isclose(fit_ht["prefactor_C"], 0.023, rtol=1e-10)
assert np.allclose(fit_ht["implied_variable_exponents"], expected_var_exps, atol=1e-10)
assert fit_ht["r2_log_space"] > 1.0 - 1.0e-12''',
        "ex3_takeaway": r'''**Summary.** By permuting `target_col` to the rightmost column before rational RREF, $\Pi_{\mathrm{out}}$ automatically isolates the target physical quantity (recovering Nusselt number $\mathrm{Nu} = h D / k$) while $\Pi_{1,\dots,p-1}$ span the dimensionless predictors. Regressing in $2$-D $(\ln \Pi_1, \ln \Pi_2)$ space instead of raw $6$-D variable space enforces **exact physical unit consistency** even when experimental data are noisy or scarce.''',
    },
    {
        "num": r'''02''',
        "slug": r'''02_state_machines_loop_invariants_conservation_contracts''',
        "title": r'''2. Loop invariants, state machines and conservation laws as code contracts''',
        "hook": r'''Off-by-one bugs (`<` against `<=`, `hi` against `hi - 1`) are common even in short `while` loops. Edsger W. Dijkstra's remedy was to treat a loop the way a physicist treats a control volume: write the conserved quantity (the loop invariant) and a decreasing quantity (the termination variant) before writing the loop body. This lecture applies **Mental Move #6, Write the Loop Invariant Before the Loop**, to Russian-peasant binary exponentiation, Dijkstra's 3-way Dutch National Flag partition (`representation_scaling.dutch_national_flag_partition`), safety-interlocked Finite-State Machines (FSMs), and mass-conserving flux networks.''',
        "objectives": [
            r'''Prove loop correctness and termination simultaneously using a **Loop Invariant** $I(s)$ (inductive conservation predicate) and an integer **Lyapunov Variant** $V(s) \in \mathbb{N}$ that strictly decreases each iteration.''',
            r'''Partition noisy sensor arrays into 3 ordered quality bands in a single $\mathcal{O}(N)$ pass with $\mathcal{O}(1)$ extra memory via `representation_scaling.dutch_national_flag_partition`.''',
            r'''Design deterministic Finite-State Machine (FSM) valve/protocol controllers and verify unreachable hazard states via exhaustive state-space breadth-first reachability.''',
            r'''Enforce discrete physical conservation laws (mass, charge, probability) as runtime `assert` code contracts using antisymmetric pairwise fluxes $J_{ij} = -J_{ji}$.''',
        ],
        "sec1_md": r'''## 1. The Anatomy of a Loop Contract: Invariant $I(s)$ + Lyapunov Variant $V(s)$

Every deterministic loop updates a state tuple $s_k \to s_{k+1}$ while guard $G(s_k)$ holds. A loop is **provably total-correct** when four obligations hold:
1. **Initialization:** Invariant $I(s_0)$ holds *before* the first iteration.
2. **Maintenance (Conservation):** If $I(s_k) \land G(s_k)$ holds at the top of the body, then $I(s_{k+1})$ holds at the bottom.
3. **Termination (Lyapunov Variant):** An integer function $V(s_k) \ge 0$ satisfies $V(s_{k+1}) < V(s_k)$ every step, forbidding infinite loops.
4. **Postcondition:** When the loop exits ($I(s_f) \land \neg G(s_f)$), the desired mathematical answer follows immediately.

Consider computing $x_0^{y_0} \bmod m$ for $y_0 = 10^{18}$. Multiplying by $x_0$ $10^{18}$ times is out of reach; instead, initialize $(a, b, p) = (x_0 \bmod m,\, y_0,\, 1)$ and maintain the **exact product-power invariant**:

$$I(a, b, p): \quad (p \cdot a^b) \bmod m = x_0^{y_0} \bmod m, \qquad V(b) = b \tag{1.1}$$

Whenever $b$ is odd, peel one factor of $a$ into $p$; then square $a \leftarrow a^2 \bmod m$ and halve $b \leftarrow \lfloor b / 2 \rfloor$. At termination $b = 0$, $a^0 = 1$, so $I(a, 0, p)$ forces $p = x_0^{y_0} \bmod m$ in at most $\lfloor \log_2 y_0 \rfloor + 1 = 60$ steps.''',
        "demo1_code": r'''heading("Demonstration 1: Binary modular exponentiation via invariant (p * a^b) mod m == x0^y0 mod m")
def binary_modexp_with_contract(x0: int, y0: int, mod: int) -> dict:
    """Compute (x0 ** y0) % mod in O(log y0) while asserting the loop invariant every step."""
    if y0 < 0 or mod <= 1:
        raise ValueError("Require y0 >= 0 and mod > 1.")
    target_oracle = pow(x0, y0, mod)
    a, b, p = x0 % mod, y0, 1
    steps = 0
    trace = [(steps, a, b, p)]
    assert (p * pow(a, b, mod)) % mod == target_oracle  # 1. Initialization

    while b > 0:
        b_prev = b
        if b & 1:
            p = (p * a) % mod
        a = (a * a) % mod
        b //= 2
        steps += 1
        trace.append((steps, a, b, p))
        assert b < b_prev                               # 3. Strictly decreasing Lyapunov variant
        assert (p * pow(a, b, mod)) % mod == target_oracle  # 2. Maintenance

    # 4. Postcondition: b == 0 and Invariant => p == x0^y0 mod m
    return {"result": p, "iterations": steps, "trace": trace}

demo_exp = binary_modexp_with_contract(x0=7, y0=13, mod=1000)
print(f"Step-by-step trace for 7^13 mod 1000 (exact = {pow(7, 13, 1000)}):")
print(f"{'Step':>4s} | {'Base a':>8s} | {'Exp b':>8s} | {'Accum p':>8s} | {'Invariant (p * a^b) mod 1000':>30s}")
print("-" * 70)
for st_i, a_i, b_i, p_i in demo_exp["trace"]:
    inv_val = (p_i * pow(a_i, b_i, 1000)) % 1000
    print(f"{st_i:4d} | {a_i:8d} | {b_i:8d} | {p_i:8d} | {inv_val:30d}")

huge_exps = [10**k for k in range(1, 19, 3)]
iters_huge = [binary_modexp_with_contract(314159, y_val, 1_000_000_007)["iterations"] for y_val in huge_exps]
print("\nExponents y0 :", huge_exps)
print("Loop steps   :", iters_huge, f"({iters_huge[-1]} steps for y0 = 10^16, against 10^16 - 1 multiplications by repeated multiplication)")
assert demo_exp["result"] == pow(7, 13, 1000)
assert iters_huge[-1] == (10**16).bit_length()''',
        "post1_sec2_md": r'''- In the table, `(p * a^b) mod 1000` equals `407` on every row, from Step 0 (`1 * 7^13`) to Step 4 (`407 * 601^0`): each step moves value from the unsettled term $a^b$ into the settled accumulator $p$ while $b$ decreases to $0$. For $y_0 = 10^{16}$ the loop takes 54 steps.

---

## 2. Dijkstra's 3-Way Partition Invariant (`dutch_national_flag_partition`)

Suppose an inline optical wafer scanner streams $N$ thickness readings that must be partitioned *in-place* into **Under-Etched (`< lo_p`)**, **In-Spec (`[lo_p, hi_p]`)**, and **Over-Deposited (`> hi_p`)** in one pass. **Mental Move #6, Write the Loop Invariant Before the Loop** divides the array using three pointers `0 <= lo <= mid <= hi + 1 <= N`:

$$\underbrace{A[0 : \mathrm{lo}]}_{< p_{\mathrm{lo}}} \;\Big|\; \underbrace{A[\mathrm{lo} : \mathrm{mid}]}_{[p_{\mathrm{lo}},\, p_{\mathrm{hi}}]} \;\Big|\; \underbrace{A[\mathrm{mid} : \mathrm{hi}+1]}_{\text{Unclassified }(V = \mathrm{hi} - \mathrm{mid} + 1)} \;\Big|\; \underbrace{A[\mathrm{hi}+1 : N]}_{> p_{\mathrm{hi}}} \tag{2.1}$$

Every iteration inspects `A[mid]` and shrinks the unclassified middle gap $V = \mathrm{hi} - \mathrm{mid} + 1$ by **exactly $1$** until $\mathrm{mid} > \mathrm{hi}$ ($V = 0$).''',
        "demo2_code": r'''heading("Demonstration 2: Dutch national flag 3-zone sensor partition and live zone-evolution carpet")
rng_dnf = np.random.default_rng(24)
raw_readings = rng_dnf.uniform(85.0, 115.0, size=36)
lo_spec, hi_spec = 95.0, 105.0

dnf_res = representation_scaling.dutch_national_flag_partition(raw_readings, lo_spec, hi_spec)
lo_b, mid_b = dnf_res["boundaries"]
part_arr = dnf_res["partitioned"]
print(f"Partitioned N = {raw_readings.size} wafer readings around [{lo_spec}, {hi_spec}] nm:")
print(f"  Zone counts -> Under (<95): {lo_b} | In-Spec ([95,105]): {mid_b - lo_b} | Over (>105): {raw_readings.size - mid_b}")
print(f"  Swaps = {dnf_res['swaps']} (<= N) | Comparisons = {dnf_res['comparisons']} (<= 2N)")

# Record step-by-step zone state (-1 = <lo, 0 = [lo,hi], 2 = unclassified, +1 = >hi) for visual trace:
work = raw_readings.copy()
lo_i, mid_i, hi_i = 0, 0, work.size - 1
history_rows = []
while mid_i <= hi_i:
    row = np.zeros(work.size, dtype=float)
    row[:lo_i] = -1.0
    row[lo_i:mid_i] = 0.0
    row[mid_i : hi_i + 1] = 0.5
    row[hi_i + 1 :] = 1.0
    history_rows.append(row)
    if work[mid_i] < lo_spec:
        work[lo_i], work[mid_i] = work[mid_i], work[lo_i]
        lo_i += 1
        mid_i += 1
    elif work[mid_i] > hi_spec:
        work[mid_i], work[hi_i] = work[hi_i], work[mid_i]
        hi_i -= 1
    else:
        mid_i += 1

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
zone_colors = ["#2166AC", "#2E8B57", "#D9DEE4", "#C0392B"]      # below, in spec, unclassified, above
zone_index = np.searchsorted([-1.0, 0.0, 0.5, 1.0], np.array(history_rows))
ax1.imshow(zone_index, aspect="auto", cmap=ListedColormap(zone_colors), vmin=-0.5, vmax=3.5, interpolation="nearest")
ax1.set_xlabel("Array index $j$")
ax1.set_ylabel("Loop iteration $k$")
ax1.set_title("Zones of the array at every iteration")
ax1.legend(handles=[Patch(color=c, label=t) for c, t in zip(zone_colors, ["below 95 nm", "in spec", "unclassified", "above 105 nm"])],
           loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8.0)

idx_x = np.arange(part_arr.size)
ax2.scatter(idx_x[:lo_b], part_arr[:lo_b], color="#2166AC", label="Under-etched (< 95 nm)")
ax2.scatter(idx_x[lo_b:mid_b], part_arr[lo_b:mid_b], color="#2E8B57", label="In-spec ([95, 105] nm)")
ax2.scatter(idx_x[mid_b:], part_arr[mid_b:], color="#C0392B", label="Over-deposited (> 105 nm)")
ax2.axhline(lo_spec, color="gray", ls="--")
ax2.axhline(hi_spec, color="gray", ls="--")
ax2.set_xlabel("Final partitioned index")
ax2.set_ylabel("Film thickness [nm]")
ax2.set_title("Partitioned output")
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8.0)
label_panels(fig)
plt.show()

assert len(history_rows) == raw_readings.size
assert np.all(part_arr[:lo_b] < lo_spec)
assert np.all((part_arr[lo_b:mid_b] >= lo_spec) & (part_arr[lo_b:mid_b] <= hi_spec))
assert np.all(part_arr[mid_b:] > hi_spec)''',
        "post2_sec3_md": r'''**What Demonstration 2 shows.**
- Look at the left heatmap: the pale orange unclassified wedge (`mid .. hi`) narrows by **strictly one column per row**, so the loop ends after exactly $N = 36$ steps, while blue (`< 95`) grows from the left and red (`> 105`) grows from the right.

---

## 3. Finite-State Machines (FSMs) & Safety-Interlock Reachability

Industrial autoclaves, radiation therapy beams, and TCP network sockets are safer when they are not written with scattered boolean flags (`if is_hot and not is_venting and is_purged: ...`), whose $2^k$ combinations are hard to test. Modeling the controller as an explicit **Deterministic Finite-State Machine** $\mathcal{M} = (Q, \Sigma, \delta, q_0)$ restricts execution to well-defined states $q \in Q$ and lets us prove via **exhaustive Breadth-First Search (BFS)** over all transition edges that hazardous combinations (such as opening an atmospheric vent while pressurized with toxic $\mathrm{H_2S}$/syngas) are **unreachable from $q_0$ under every possible input sequence $\Sigma^*$**.''',
        "demo3_code": r'''heading("Demonstration 3: High-pressure autoclave interlock FSM and exhaustive reachability proof")
# State outputs: (n2_purged, pressurized, rxn_heater_on, atm_vent_open)
FSM_OUTPUTS = {
    "IDLE_OPEN":      (False, False, False, True),
    "SEALED_PURGING": (False, False, False, False),
    "PURGED_READY":   (True,  False, False, False),
    "PRESSURIZED":    (True,  True,  False, False),
    "REACTING_HOT":   (True,  True,  True,  False),
    "COOL_DEPRESS":   (True,  False, False, False),
    "ESTOP_LOCK":     (False, False, False, False),
}
FSM_DELTA = {
    ("IDLE_OPEN", "SEAL_PURGE"):       "SEALED_PURGING",
    ("SEALED_PURGING", "N2_OK"):       "PURGED_READY",
    ("PURGED_READY", "FEED_GAS"):      "PRESSURIZED",
    ("PRESSURIZED", "IGNITE_HEATER"):  "REACTING_HOT",
    ("REACTING_HOT", "QUENCH_DEPRESS"):"COOL_DEPRESS",
    ("PRESSURIZED", "QUENCH_DEPRESS"): "COOL_DEPRESS",
    ("COOL_DEPRESS", "OPEN_VENT"):     "IDLE_OPEN",
    ("ESTOP_LOCK", "SUPERVISOR_RESET"):"SEALED_PURGING",
}
ALL_EVENTS = ["SEAL_PURGE", "N2_OK", "FEED_GAS", "IGNITE_HEATER", "QUENCH_DEPRESS", "OPEN_VENT", "ESTOP", "SUPERVISOR_RESET"]

def step_autoclave_fsm(state: str, event: str) -> tuple[str, bool]:
    """Deterministic transition function delta(q, sigma); ESTOP overrides from any active state."""
    if event == "ESTOP":
        return "ESTOP_LOCK", True
    if (state, event) in FSM_DELTA:
        return FSM_DELTA[(state, event)], True
    return state, False  # Illegal out-of-order command deterministically rejected

# Exhaustive BFS reachability audit from q0 = "IDLE_OPEN" across all events:
visited = {"IDLE_OPEN"}
queue = ["IDLE_OPEN"]
while queue:
    curr = queue.pop(0)
    for ev in ALL_EVENTS:
        nxt, _ = step_autoclave_fsm(curr, ev)
        if nxt not in visited:
            visited.add(nxt)
            queue.append(nxt)

print(f"Reachable states from IDLE_OPEN ({len(visited)}/{len(FSM_OUTPUTS)}): {sorted(visited)}")
for st in sorted(visited):
    purged, press, hot, vent = FSM_OUTPUTS[st]
    # Safety Invariant 1: Never pressurized or hot while atmospheric vent is open
    assert not (vent and (press or hot))
    # Safety Invariant 2: Never pressurized with reactant gas without N2 oxygen purge
    assert not (press and not purged)

# Test an adversarial operator command sequence attempting to ignite heater directly from IDLE_OPEN:
adv_seq = ["IGNITE_HEATER", "FEED_GAS", "SEAL_PURGE", "OPEN_VENT", "N2_OK", "FEED_GAS", "IGNITE_HEATER", "OPEN_VENT", "ESTOP"]
cur_q = "IDLE_OPEN"
rejected_cmds = []
for cmd in adv_seq:
    cur_q, accepted = step_autoclave_fsm(cur_q, cmd)
    if not accepted:
        rejected_cmds.append(cmd)
print("Adversarial trace rejected illegal commands:", rejected_cmds, "| Final safe state:", cur_q)
assert len(visited) == 7
assert rejected_cmds == ["IGNITE_HEATER", "FEED_GAS", "OPEN_VENT", "OPEN_VENT"] and cur_q == "ESTOP_LOCK"''',
        "post3_sec4_md": r'''**What Demonstration 3 shows.**
- **Finite verification of infinite traces:** Even though an operator can press buttons infinitely many times ($|\Sigma^*| = \infty$), BFS visits all $|Q| = 7$ states and $7 \times 8 = 56$ transitions and so proves that neither `vent and press` nor unpurged pressurization can ever occur.

---

## 4. Physical Conservation Laws as Runtime Code Contracts

In finite-volume fluid dynamics, chemical kinetics, and Markov chains, **total mass/probability $\sum_{i=1}^N m_i^{(t)} = M_0$ is a loop invariant**. Why do buggy diffusive codes slowly gain or lose mass over thousands of steps? Because computing flux $J_{i \to j}$ and $J_{j \to i}$ separately (or clipping negative concentrations locally after updating) breaks exact antisymmetry $J_{ij} = -J_{ji}$. We contrast an **antisymmetric face-flux update** (with CFL positivity bound $\Delta t \le \frac{1}{2 d_{\max} D}$) against a naive node-clipped update.''',
        "demo4_code": r'''heading("Demonstration 4: Antisymmetric conservative fluxes against mass-leaking clipped updates")
n_cells = 24
m_init = np.zeros(n_cells, dtype=float)
m_init[4:8] = 25.0  # Total initial mass M0 = 100.0 kg in a closed ring of 24 tanks
m0_total = float(np.sum(m_init))

# Conductance matrix on a closed ring + 2 cross-pipes:
edges = [(i, (i + 1) % n_cells, 0.32) for i in range(n_cells)] + [(2, 14, 0.25), (8, 20, 0.25)]
dt_safe = 0.45  # Satisfies positivity invariant 1 - dt * sum_j k_ij > 0

m_cons = m_init.copy()
m_buggy = m_init.copy()
mass_hist_cons, mass_hist_buggy, entropy_hist = [], [], []

for step in range(160):
    # 1. Conservative edge-based loop: compute each edge flux ONCE and apply -J to i, +J to j
    dm = np.zeros_like(m_cons)
    for i, j, k_ij in edges:
        flux_ij = k_ij * (m_cons[i] - m_cons[j]) * dt_safe
        dm[i] -= flux_ij
        dm[j] += flux_ij
    m_cons = m_cons + dm
    assert np.all(m_cons >= -1.0e-15)
    assert np.isclose(np.sum(m_cons), m0_total, rtol=1e-13)  # Runtime conservation contract

    # 2. Buggy over-stepped explicit update with post-hoc floor max(m, 0) ("silent mass creation"):
    dm_b = np.zeros_like(m_buggy)
    for i, j, k_ij in edges:
        flux_b = k_ij * (m_buggy[i] - m_buggy[j]) * 1.45
        dm_b[i] -= flux_b
        dm_b[j] += flux_b
    m_buggy = np.maximum(m_buggy + dm_b, 0.0)

    mass_hist_cons.append(float(np.sum(m_cons)))
    mass_hist_buggy.append(float(np.sum(m_buggy)))
    p_norm = np.clip(m_cons / m0_total, 1.0e-30, 1.0)
    entropy_hist.append(float(-np.sum(p_norm * np.log(p_norm))))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))
ax1.plot(mass_hist_cons, "-", color="#2E8B57", lw=2.2, label="Antisymmetric face flux (conserved)")
ax1.plot(mass_hist_buggy, "--", color="#C0392B", lw=2.1, label="Over-stepped + `np.maximum(m, 0)` bug")
ax1.set_xlabel("Time step $t$")
ax1.set_ylabel(r"Total system mass $\sum_i m_i(t)$ [kg]")
ax1.set_title("Total mass: conservative and clipped updates")
ax1.legend(fontsize=8.2)

ax2.plot(entropy_hist, "-", color="#2166AC", lw=2.2, label=r"Mixing entropy $S(t) = -\sum p_i \ln p_i$")
ax2.axhline(math.log(n_cells), color="gray", ls=":", label=r"Uniform equilibrium $\ln N$")
ax2.set_xlabel("Time step $t$")
ax2.set_ylabel("Shannon mixing entropy $S$ [nats]")
ax2.set_title(r"Mixing entropy rises monotonically")
ax2.legend(fontsize=8.2)
label_panels(fig)
plt.show()

print(f"Final Conservative Mass = {mass_hist_cons[-1]:.12f} kg | Buggy Clipped Mass = {mass_hist_buggy[-1]:.2f} kg (+{mass_hist_buggy[-1]-100:.1f}% fake mass)")
assert abs(mass_hist_cons[-1] - 100.0) < 1.0e-12
assert mass_hist_buggy[-1] > 115.0
assert np.all(np.diff(entropy_hist) >= -1.0e-14)''',
        "post4_inside_md": r'''## Inside the algorithm

We inspect `representation_scaling.dutch_national_flag_partition` and construct `instrumented_dnf_with_invariant_assertions`, which checks the loop contract (the zone bounds, conservation of the multiset of values and the strict decrease of $V = \mathrm{hi} - \mathrm{mid} + 1$) before and after every iteration.''',
        "inside_code": r'''heading("Inside the algorithm: Dutch national flag instrumented with full per-step contract assertions")
print(show_source(representation_scaling.dutch_national_flag_partition))

def instrumented_dnf_with_invariant_assertions(arr: np.ndarray, low_pivot: float, high_pivot: float) -> dict:
    """Execute 3-way partition while asserting all 4 loop-invariant clauses and variant decrease at every step."""
    out = np.asarray(arr, dtype=float).ravel().copy()
    orig_sorted = np.sort(out)
    n = out.size
    lo, mid, hi = 0, 0, n - 1
    checked_iters = 0

    def _assert_contract() -> None:
        assert 0 <= lo <= mid <= hi + 1 <= n
        assert np.all(out[:lo] < low_pivot)
        assert np.all((out[lo:mid] >= low_pivot) & (out[lo:mid] <= high_pivot))
        assert np.all(out[hi + 1 :] > high_pivot)
        assert np.array_equal(np.sort(out), orig_sorted)  # Exact multiset conservation

    _assert_contract()
    while mid <= hi:
        v_before = hi - mid + 1
        if out[mid] < low_pivot:
            out[lo], out[mid] = out[mid], out[lo]
            lo += 1
            mid += 1
        elif out[mid] > high_pivot:
            out[mid], out[hi] = out[hi], out[mid]
            hi -= 1
        else:
            mid += 1
        v_after = hi - mid + 1
        assert v_after == v_before - 1
        _assert_contract()
        checked_iters += 1

    return {"partitioned": out, "boundaries": (lo, mid), "checked_iterations": checked_iters}

rng_inst = np.random.default_rng(99)
test_vec = rng_inst.choice([-5.0, 0.0, 2.5, 5.0, 10.0], size=64)  # Includes exact boundary ties
inst_res = instrumented_dnf_with_invariant_assertions(test_vec, 0.0, 5.0)
lib_res = representation_scaling.dutch_national_flag_partition(test_vec, 0.0, 5.0)

print(f"Verified all 5 contract assertions across {inst_res['checked_iterations']} iterations (including boundary ties)")
assert inst_res["checked_iterations"] == test_vec.size
assert np.array_equal(inst_res["partitioned"], lib_res["partitioned"])
assert inst_res["boundaries"] == lib_res["boundaries"]''',
        "check_code": r'''heading("Self-check for the exercises")
assert demo_exp["result"] == pow(7, 13, 1000)
assert np.array_equal(inst_res["partitioned"], lib_res["partitioned"])
assert abs(mass_hist_cons[-1] - 100.0) < 1.0e-12
print("All checks passed.")''',
        "ex1_problem": r'''Implement Boyer–Moore's $\mathcal{O}(N)$ time, $\mathcal{O}(1)$ space majority-vote algorithm with an explicit constructive pair-cancellation witness verifying at every prefix $i$ that $(i - \mathrm{count})$ elements form disjoint heterogeneous pairs $(u \neq v)$, and test across 40 randomized and adversarial sensor streams.''',
        "ex1_code": r'''heading("Exercise 1: Boyer-Moore O(N), O(1)-space majority vote and pair-cancellation proof")
def boyer_moore_majority_with_proof(stream: list[int] | np.ndarray) -> dict:
    """Find strict majority (> N/2) in O(N) while constructively verifying disjoint heterogeneous pair cancellation."""
    arr = [int(v) for v in stream]
    candidate = None
    count = 0
    # Constructive proof witness (only for mathematical verification): multiset of unpaired copies + cancelled (u!=v) pairs
    cancelled_pairs: list[tuple[int, int]] = []

    for idx, x in enumerate(arr, start=1):
        if count == 0:
            candidate = x
            count = 1
        elif x == candidate:
            count += 1
        else:
            cancelled_pairs.append((int(candidate), x))
            count -= 1
        # Assert Boyer-Moore Cancellation Invariant at EVERY prefix arr[:idx]:
        assert count + 2 * len(cancelled_pairs) == idx
        assert all(u != v for u, v in cancelled_pairs)

    actual_freq = sum(1 for v in arr if v == candidate) if candidate is not None else 0
    has_majority = actual_freq > (len(arr) // 2)
    return {
        "majority": candidate if has_majority else None,
        "has_majority": has_majority,
        "cancelled_pairs_count": len(cancelled_pairs),
    }

# Adversarial stream: majority '7' appears 51 times in N=100, interleaved at the very end after 49 distinct decoys
adv_stream = list(range(100, 149)) + [7] * 51
res_adv = boyer_moore_majority_with_proof(adv_stream)
res_none = boyer_moore_majority_with_proof([1, 2, 1, 2, 3, 3])

rng_bm = np.random.default_rng(12)
for trial in range(40):
    n_len = 75
    if trial % 2 == 0:
        maj_val = int(rng_bm.integers(1, 10))
        s_trial = [maj_val] * 39 + rng_bm.integers(10, 50, size=36).tolist()
        rng_bm.shuffle(s_trial)
        out_t = boyer_moore_majority_with_proof(s_trial)
        assert out_t["has_majority"] and out_t["majority"] == maj_val
    else:
        s_trial = rng_bm.integers(0, 20, size=n_len).tolist()
        out_t = boyer_moore_majority_with_proof(s_trial)
        vals, cnts = np.unique(s_trial, return_counts=True)
        oracle_maj = int(vals[np.argmax(cnts)]) if np.max(cnts) > n_len // 2 else None
        assert out_t["majority"] == oracle_maj

print(f"Adversarial late-majority result: {res_adv} | No-majority tie result: {res_none}")
assert res_adv["majority"] == 7 and not res_none["has_majority"]''',
        "ex1_explain": r'''**Explanation.** Every time `count` decrements, one copy of `candidate` and one distinct element `x != candidate` annihilate each other. Since any strict majority element owns $> N/2$ total votes, heterogeneous pairs can consume at most $N - \text{freq}(m) < \text{freq}(m)$ copies of $m$, **forcing at least one uncancelled copy of $m$ to survive at the end of Pass 1**. Pass 2 confirms `actual_freq > N // 2` when no majority exists.''',
        "ex2_problem": r'''Demonstrate and quantify two classic loop-invariant bugs: (a) advancing `mid += 1` inside the `out[mid] > high_pivot` swap of Dutch National Flag on `[1.0, 9.0, 3.0, 8.0]` (`[lo_p, hi_p] = [2.0, 5.0]`), and (b) pairing `mid = (lo + hi) // 2` with `lo = mid` in binary search on `[10, 20]`.''',
        "ex2_code": r'''heading("Exercise 2: Audit of uninspected-swap DNF corruption and zero-progress binary search infinite loop")
# (a) Buggy DNF that increments `mid += 1` after swapping `out[mid]` with `out[hi]`:
def buggy_dnf_advance_mid_on_high(arr: list[float], lo_p: float, hi_p: float) -> list[float]:
    out = list(arr)
    lo, mid, hi = 0, 0, len(out) - 1
    while mid <= hi:
        if out[mid] < lo_p:
            out[lo], out[mid] = out[mid], out[lo]
            lo += 1
            mid += 1
        elif out[mid] > hi_p:
            out[mid], out[hi] = out[hi], out[mid]
            hi -= 1
            mid += 1  # <-- INVARIANT BUG: out[hi] came from unclassified region and was NEVER inspected
        else:
            mid += 1
    return out

bad_in = [1.0, 9.0, 3.0, 8.0]
buggy_out = buggy_dnf_advance_mid_on_high(bad_in, 2.0, 5.0)
clean_out = representation_scaling.dutch_national_flag_partition(np.array(bad_in), 2.0, 5.0)["partitioned"].tolist()
print(f"(a) Input {bad_in} with pivots [2.0, 5.0]:")
print(f"    Buggy DNF output : {buggy_out}  <-- 8.0 (>5.0) illegally stranded before 3.0")
print(f"    Clean DNF output : {clean_out}")

# (b) Buggy integer binary search with floor division `mid = (lo + hi) // 2` and `lo = mid`:
def detect_binary_search_stall(lo_init: int, hi_init: int, max_steps: int = 25) -> dict:
    lo, hi = lo_init, hi_init
    for step in range(1, max_steps + 1):
        v_prev = hi - lo
        mid = (lo + hi) // 2
        # Suppose predicate(mid) suggests moving lower bound up: `lo = mid` (instead of upper-mid or lo = mid + 1)
        lo = mid
        v_next = hi - lo
        if v_next == v_prev:
            return {"stalled": True, "stall_step": step, "stuck_bounds": (lo, hi)}
    return {"stalled": False, "stall_step": max_steps, "stuck_bounds": (lo, hi)}

stall_report = detect_binary_search_stall(0, 7)
print(f"\n(b) Floor-mid + `lo = mid` binary search: {stall_report} (Variant V = hi - lo stops decreasing at hi - lo == 1)")

assert buggy_out.index(8.0) < buggy_out.index(3.0)  # Violates sorted zone invariant
assert clean_out == [1.0, 3.0, 8.0, 9.0]
assert stall_report["stalled"] and stall_report["stuck_bounds"] == (6, 7)''',
        "ex2_explain": r'''**Explanation.** In Dutch National Flag, `out[lo]` is already proved to lie in `[lo_p, hi_p]` (so swapping `lo` and `mid` lets *both* advance), whereas `out[hi]` comes from the **unclassified zone**, so `mid` must stay put to inspect the newly arrived value. In binary search, `lo + (hi - lo) // 2 == lo` whenever `hi == lo + 1`; setting `lo = mid` gives $\Delta V = 0$, violating Lyapunov's strict decrease rule.''',
        "ex3_problem": r'''Implement `verify_chemical_valve_fsm(events, omit_low_level_trip=False)` controlling batch reactor states `(EMPTY, FILLING, FULL_READY, HEATING, DRAINING, LOCKOUT)` with actuator tuple `(level_low, inlet_open, drain_open, heater_on)`, plus `bfs_find_hazard_trace(omit_low_level_trip)` that proves zero reachable hazards for the safe FSM and finds the shortest dry-boil trace when the low-level trip is omitted.''',
        "ex3_code": r'''heading("Exercise 3: Implement it yourself — chemical batch-reactor FSM and counterexample model checker")
from collections import deque

REACTOR_ACTUATORS = {
    # state: (level_low, inlet_open, drain_open, heater_on)
    "EMPTY":      (True,  False, False, False),
    "FILLING":    (True,  True,  False, False),
    "FULL_READY": (False, False, False, False),
    "HEATING":    (False, False, False, True),
    "DRAINING":   (False, False, True,  False),
    "UNSAFE_BOIL":(True,  False, True,  True),   # Reachable ONLY if drain/leak occurs during HEATING without interlock
    "LOCKOUT":    (True,  False, False, False),
}
REACTOR_EVENTS = ["CMD_FILL", "LVL_HIGH", "CMD_HEAT", "CMD_STOP_HEAT", "CMD_DRAIN", "LVL_LOW", "FAULT_LEAK", "CMD_RESET"]

def _step_reactor(state: str, ev: str, omit_low_level_trip: bool = False) -> str:
    if ev == "FAULT_LEAK":
        if state == "HEATING" and omit_low_level_trip:
            return "UNSAFE_BOIL"
        return "LOCKOUT"
    transitions = {
        ("EMPTY", "CMD_FILL"):          "FILLING",
        ("FILLING", "LVL_HIGH"):        "FULL_READY",
        ("FULL_READY", "CMD_HEAT"):     "HEATING",
        ("HEATING", "CMD_STOP_HEAT"):   "FULL_READY",
        ("FULL_READY", "CMD_DRAIN"):    "DRAINING",
        ("DRAINING", "LVL_LOW"):        "EMPTY",
        ("LOCKOUT", "CMD_RESET"):       "EMPTY",
    }
    return transitions.get((state, ev), state)

def verify_chemical_valve_fsm(events: list[str], omit_low_level_trip: bool = False) -> dict:
    """Simulate deterministic event sequence and audit safety invariants at every step."""
    state = "EMPTY"
    visited_seq = [state]
    violations = 0
    for ev in events:
        state = _step_reactor(state, ev, omit_low_level_trip=omit_low_level_trip)
        visited_seq.append(state)
        lvl_low, in_open, dr_open, htr_on = REACTOR_ACTUATORS[state]
        if (htr_on and lvl_low) or (in_open and dr_open):
            violations += 1
    return {"final_state": state, "state_trace": visited_seq, "safety_violations": violations}

def bfs_find_hazard_trace(omit_low_level_trip: bool = False) -> dict:
    """Exhaustive BFS model checker returning shortest counterexample trace if any hazard state is reachable."""
    q: deque[tuple[str, list[str]]] = deque([("EMPTY", [])])
    seen = {"EMPTY"}
    while q:
        st, path = q.popleft()
        lvl_low, in_open, dr_open, htr_on = REACTOR_ACTUATORS[st]
        if (htr_on and lvl_low) or (in_open and dr_open):
            return {"safe": False, "reachable_count": len(seen), "counterexample": path, "hazard_state": st}
        for ev in REACTOR_EVENTS:
            nxt = _step_reactor(st, ev, omit_low_level_trip=omit_low_level_trip)
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, path + [ev]))
    return {"safe": True, "reachable_count": len(seen), "counterexample": None, "hazard_state": None}

audit_safe = bfs_find_hazard_trace(omit_low_level_trip=False)
audit_buggy = bfs_find_hazard_trace(omit_low_level_trip=True)
sim_safe = verify_chemical_valve_fsm(audit_buggy["counterexample"], omit_low_level_trip=False)
sim_buggy = verify_chemical_valve_fsm(audit_buggy["counterexample"], omit_low_level_trip=True)

print("Safe Interlocked FSM Audit  :", audit_safe)
print("Omitted-Trip Buggy FSM Audit:", audit_buggy)
print("Replaying shortest counterexample on Safe FSM -> final state:", sim_safe["final_state"], "| violations:", sim_safe["safety_violations"])

assert audit_safe["safe"] and audit_safe["reachable_count"] == 6
assert not audit_buggy["safe"] and audit_buggy["counterexample"] == ["CMD_FILL", "LVL_HIGH", "CMD_HEAT", "FAULT_LEAK"]
assert sim_safe["safety_violations"] == 0 and sim_safe["final_state"] == "LOCKOUT"
assert sim_buggy["safety_violations"] == 1''',
        "ex3_takeaway": r'''**Summary.** Breadth-First Search over an explicit FSM is a small example of model checking: it proves that no command sequence reaches dry boiling (`heater_on and level_low`) or pass-through (`inlet_open and drain_open`), and when an interlock is missing it returns the shortest failing trace, here four events.''',
    },
    {
        "num": r'''03''',
        "slug": r'''03_asymptotic_scaling_prefix_integrals_monotonic_deques_cell_lists''',
        "title": r'''3. Measuring cost: doubling ratios, prefix sums, monotonic queues and cell lists''',
        "hook": r'''When a laboratory data pipeline takes 10 minutes to process $N = 100{,}000$ particles or infrared frames, the first idea is often to rewrite the loops in C++ or to rent a GPU. If the algorithm is $\mathcal{O}(N^2)$, however, going to $N = 10^7$ multiplies the run time by $10^4$, turning 10 minutes into about ten weeks on any hardware. Changing what the data structure remembers from one step to the next can instead give speed-ups of a thousand or more in plain Python. This lecture covers **Mental Moves #7–#10** via `invariants_complexity`: doubling-ratio diagnostics (`fit_empirical_complexity`), 2-D summed-area prefix tables (`prefix_sum_2d_integral`), amortized monotonic deques (`sliding_window_max_monotonic_deque`), and spatial cell-list hashing (`spatial_cell_list_neighbors`).''',
        "objectives": [
            r'''Diagnose empirical time/operation complexity $C(N) \sim a N^p$ via log-log slopes and doubling ratios $C(2N)/C(N) \to 2^p$ using `invariants_complexity.fit_empirical_complexity`.''',
            r'''Evaluate arbitrary 2-D rectangular flux integrals in strictly $4$ array lookups ($\mathcal{O}(1)$ per query) via inclusion–exclusion in `invariants_complexity.prefix_sum_2d_integral`.''',
            r'''Compute all sliding-window maxima of width $k$ in strictly $\le 2N$ amortized deque operations (independent of $k$) using `invariants_complexity.sliding_window_max_monotonic_deque`.''',
            r'''Accelerate 2-D short-range particle neighbor discovery from $\mathcal{O}(N^2)$ to $\mathcal{O}(N)$ expected time via `invariants_complexity.spatial_cell_list_neighbors`, verified against `brute_force_neighbors`.''',
        ],
        "sec1_md": r'''## 1. Empirical Doubling Ratios Before Micro-Tuning (`fit_empirical_complexity`)

**Mental Move #7, Measure Doubling Ratios Before Micro-Tuning:** Before touching a profiler or compiler flag, evaluate operation count or wall time $C(N)$ across geometric doublings $N, 2N, 4N, \dots$. If $C(N) \approx a N^p$, doubling $N$ multiplies cost by a constant ratio:

$$\frac{C(2N)}{C(N)} \longrightarrow 2^p \implies p_{\mathrm{local}}(N) = \log_2 \frac{C(2N)}{C(N)} \tag{1.1}$$

A ratio near $1.0$ signals $\mathcal{O}(1)$ or $\mathcal{O}(\log N)$; $2.0$ signals $\mathcal{O}(N)$ (or $2.0 + \epsilon$ for $\mathcal{O}(N \log N)$); $4.0$ signals $\mathcal{O}(N^2)$; and $8.0$ signals $\mathcal{O}(N^3)$.''',
        "demo1_code": r'''heading("Demonstration 1: Doubling-ratio diagnostics across canonical scaling laws")
sizes = np.array([64, 128, 256, 512, 1024, 2048, 4096], dtype=float)
synthetic_work = {
    "Constant lookup":      np.full_like(sizes, 4.0),
    "Binary halving":       np.log2(sizes),
    "Single linear scan":   2.5 * sizes,
    "Divide and conquer":     1.2 * sizes * np.log2(sizes),
    "All-pairs quadratic":  0.5 * sizes * (sizes - 1.0),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
print(f"{'Pattern':22s} | {'Fitted p':>8s} | {'Last C(2N)/C(N)':>15s} | {'Classified Class':>16s}")
print("-" * 70)
for label, work_arr in synthetic_work.items():
    fit = invariants_complexity.fit_empirical_complexity(sizes, work_arr)
    last_ratio = float(fit["step_ratios"][-1])
    print(f"{label:22s} | {fit['exponent_p']:8.3f} | {last_ratio:15.3f} | {fit['complexity_class']:>16s}")
    ax1.loglog(sizes, work_arr, "o-", lw=2.0, label=f"{label} ({fit['complexity_class']})")
    ax2.semilogx(sizes[1:], fit["local_exponents"], "s--", lw=1.8, label=label)

ax1.set_xlabel("Problem size $N$")
ax1.set_ylabel("Elementary operations $C(N)$")
ax1.set_title("Cost against size over six doublings")
ax1.legend(fontsize=7.8)

ax2.set_xlabel("Doubled size $2N$")
ax2.set_ylabel(r"Local doubling exponent $\log_2(C(2N)/C(N))$")
ax2.set_title("Local doubling exponent")
ax2.legend(fontsize=7.8, loc="center right", bbox_to_anchor=(1.0, 0.32))
log_ticks(ax2, "x", [128, 256, 512, 1024, 2048, 4096])
label_panels(fig)
plt.show()

assert invariants_complexity.fit_empirical_complexity(sizes, synthetic_work["Constant lookup"])["complexity_class"] == "O(1)"
assert invariants_complexity.fit_empirical_complexity(sizes, synthetic_work["Binary halving"])["complexity_class"] == "O(log N)"
assert invariants_complexity.fit_empirical_complexity(sizes, synthetic_work["Single linear scan"])["complexity_class"] == "O(N)"
assert invariants_complexity.fit_empirical_complexity(sizes, synthetic_work["Divide and conquer"])["complexity_class"] == "O(N log N)"
assert invariants_complexity.fit_empirical_complexity(sizes, synthetic_work["All-pairs quadratic"])["complexity_class"] == "O(N^2)"''',
        "post1_sec2_md": r'''**What Demonstration 1 shows.**
- At $N = 4{,}096$, `All-pairs quadratic` already executes $8.39 \times 10^6$ operations vs. $10{,}240$ for `Single linear scan` ($819\times$ slower), and every subsequent $10\times$ increase in sensor resolution widens that gap by another factor of $10$.

---

## 2. Summed-Area Prefix Integrals for $\mathcal{O}(1)$ Rectangular Queries (`prefix_sum_2d_integral`)

Suppose an infrared thermography camera captures an $H \times W$ heat-flux map $q_{r,c}\,[\mathrm{W/m^2}]$ across a battery module, and a thermal controller evaluates $Q = 1{,}000$ candidate cooling-zone rectangles $[r_0, r_1] \times [c_0, c_1]$. Summing each subarray naively takes $\mathcal{O}(Q H W)$ additions. **Mental Move #8, Precompute Prefix Integrals for $\mathcal{O}(1)$ Queries** (Crow 1984; Viola–Jones 2001) builds the $(H+1)\times(W+1)$ cumulative table $P_{r,c} = \sum_{i < r}\sum_{j < c} q_{i,j}$ once in $\mathcal{O}(H W)$ and answers **any rectangle of any size in exactly $4$ table lookups** via inclusion–exclusion:

$$\sum_{r=r_0}^{r_1}\sum_{c=c_0}^{c_1} q_{r,c} = P_{r_1+1,\,c_1+1} - P_{r_0,\,c_1+1} - P_{r_1+1,\,c_0} + P_{r_0,\,c_0} \tag{2.1}$$''',
        "demo2_code": r'''heading("Demonstration 2: 1,000 rectangular thermal-flux queries in 4,000 lookups via 2-D prefix integrals")
rng_sat = np.random.default_rng(303)
h_grid, w_grid = 120, 120
yy, xx = np.mgrid[0:h_grid, 0:w_grid]
heat_flux = (
    450.0
    + 1800.0 * np.exp(-((xx - 38.0) ** 2 + (yy - 44.0) ** 2) / 220.0)
    + 1450.0 * np.exp(-((xx - 86.0) ** 2 + (yy - 78.0) ** 2) / 180.0)
    + rng_sat.uniform(0.0, 35.0, size=(h_grid, w_grid))
)

n_queries = 1000
queries = []
naive_cell_adds = 0
oracle_sums = np.empty(n_queries, dtype=float)
for q_i in range(n_queries):
    r0, r1 = sorted(rng_sat.integers(0, h_grid, size=2).tolist())
    c0, c1 = sorted(rng_sat.integers(0, w_grid, size=2).tolist())
    queries.append((r0, c0, r1, c1))
    naive_cell_adds += (r1 - r0 + 1) * (c1 - c0 + 1)
    oracle_sums[q_i] = float(np.sum(heat_flux[r0 : r1 + 1, c0 : c1 + 1]))

sat_res = invariants_complexity.prefix_sum_2d_integral(heat_flux, queries)
max_abs_err = float(np.max(np.abs(sat_res["sums"] - oracle_sums)))
total_sat_ops = h_grid * w_grid + sat_res["table_lookups"]

print(f"Grid = {h_grid}x{w_grid} ({h_grid*w_grid:,d} cells) | Queries = {n_queries:,d}")
print(f"Naive subarray cell additions : {naive_cell_adds:,d} ops")
print(f"2-D Prefix Table build + 4Q   : {h_grid*w_grid:,d} + {sat_res['table_lookups']:,d} = {total_sat_ops:,d} ops ({naive_cell_adds/total_sat_ops:.1f}x reduction)")
print(f"Max |PrefixIntegral - Oracle| : {max_abs_err:.2e} W/m^2")

assert sat_res["table_lookups"] == 4 * n_queries
assert np.allclose(sat_res["sums"], oracle_sums, rtol=1e-12)''',
        "post2_sec3_md": r'''**What Demonstration 2 shows.**
- Even for just $1{,}000$ queries on a $120 \times 120$ sensor array, inclusion–exclusion reduces the arithmetic by a factor of 92 (the queries alone fall from $1.69 \times 10^6$ cell reads to $4{,}000$ lookups, a factor of about 420).

---

## 3. Amortized $\mathcal{O}(N)$ Sliding-Window Maxima via Monotonic Deques (`sliding_window_max_monotonic_deque`)

To detect transient overpressure envelopes over a rolling window of width $k$ across $N$ samples, `np.array([np.max(x[i:i+k]) for i in range(N-k+1)])` performs $(N - k + 1)(k - 1) \sim \mathcal{O}(N k)$ comparisons, taking quadratic $\mathcal{O}(N^2)$ work when $k \propto N$.

**Mental Move #9, Prune Dominated Candidates in a Monotonic Queue:** Suppose index $j < i$ is still inside the current window, and the newly arrived sample satisfies $x_j \le x_i$. Because $x_j$ is **both older (expires sooner) and smaller** than $x_i$, **$x_j$ can never be the maximum of this or any future window.** Popping all such dominated indices from the back of a double-ended queue maintains a **strictly decreasing value invariant** `arr[dq[0]] > arr[dq[1]] > ...`, making the window maximum `arr[dq[0]]` in $\mathcal{O}(1)$. Because each index $i \in \{0, \dots, N-1\}$ enters the deque **once** and leaves **at most once**, total pushes + pops is bounded by **$2N$ for ANY window width $k$**.''',
        "demo3_code": r'''heading("Demonstration 3: Monotonic deque envelope detection — <= 2N ops independent of window width k")
rng_dq = np.random.default_rng(55)
n_sig = 6000
t_grid = np.linspace(0.0, 12.0, n_sig)
turb_sig = np.sin(2.2 * t_grid) + 0.6 * np.cos(9.5 * t_grid) + rng_dq.exponential(0.45, size=n_sig)

k_widths = [10, 50, 250, 1000, 2500]
naive_comps_list, deque_comps_list = [], []
print(f"{'Window k':>8s} | {'Naive Comparisons':>18s} | {'Deque Pushes':>12s} | {'Deque Pops':>10s} | {'Deque Comps (<2N)':>18s} | {'Speedup':>9s}")
print("-" * 90)
for k_w in k_widths:
    dq_res = invariants_complexity.sliding_window_max_monotonic_deque(turb_sig, k_w)
    oracle_max = np.array([np.max(turb_sig[i : i + k_w]) for i in range(n_sig - k_w + 1)])
    assert np.array_equal(dq_res["window_maxima"], oracle_max)

    naive_c = (n_sig - k_w + 1) * (k_w - 1)
    naive_comps_list.append(naive_c)
    deque_comps_list.append(dq_res["element_comparisons"])
    sp_k = naive_c / max(1, dq_res["element_comparisons"])
    print(f"{k_w:8d} | {naive_c:18,d} | {dq_res['total_pushes']:12,d} | {dq_res['total_pops']:10,d} | {dq_res['element_comparisons']:18,d} | {sp_k:8.1f}x")
    assert dq_res["total_pushes"] == n_sig
    assert dq_res["total_pops"] <= n_sig
    assert dq_res["element_comparisons"] < 2 * n_sig

env_400 = invariants_complexity.sliding_window_max_monotonic_deque(turb_sig[:800], 60)["window_maxima"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))
ax1.plot(turb_sig[:800], color="#A9C9E8", lw=1.0, label="Raw turbulent sensor signal")
ax1.plot(np.arange(59, 800), env_400, color="#C0392B", lw=2.0, label="Rolling peak envelope ($k = 60$)")
ax1.set_xlabel("Sample index $i$")
ax1.set_ylabel("Pressure fluctuation [kPa]")
ax1.set_title("Rolling maximum from a monotonic deque")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.2)

ax2.loglog(k_widths, naive_comps_list, "o-", color="#C0392B", lw=2.2, label=r"Naive window scan $\mathcal{O}(N k)$")
ax2.loglog(k_widths, deque_comps_list, "s--", color="#2E8B57", lw=2.2, label=r"Monotonic deque $\leq 2N$ (flat in $k$)")
ax2.set_xlabel("Sliding window width $k$ [samples]")
ax2.set_ylabel("Total element comparisons")
ax2.set_title("Comparisons against window width")
ax2.legend(fontsize=8.2)
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''- At $k = 2{,}500$, naive scanning performs $8.75 \times 10^6$ comparisons while the monotonic deque performs $11{,}989$, a reduction by a factor of 730, with identical output. The deque's count stays below $2N = 12{,}000$ for every window width.

---

## 4. Spatial Cell-List Hashing Reduces All-Pairs $\mathcal{O}(N^2)$ into $\mathcal{O}(N)$ (`spatial_cell_list_neighbors`)

In molecular dynamics (Lennard-Jones cutoff $r_c$), smoothed-particle hydrodynamics (SPH), and granular DEM contact detection, only particle pairs within Euclidean distance $r_{ij} \le r_c$ interact. Testing all $\binom{N}{2} = N(N-1)/2$ pairs spends almost all the work on distant particles: at $N = 1600$ only 0.25 % of the pairs interact.

**Mental Move #10, Bucket Space into Cutoff Cells:** Partition 2-D space into uniform square cells of side length $h = r_c$ via integer floor hashing $(c_x, c_y) = (\lfloor x/r_c \rfloor, \lfloor y/r_c \rfloor)$. Any neighbor within distance $r_c$ of a particle in cell $(c_x, c_y)$ **must reside in $(c_x, c_y)$ or one of its $8$ adjacent Moore neighbors** (and testing just $4$ forward half-stencil offsets `[(0,1), (1,-1), (1,0), (1,1)]` plus intra-cell pairs checks every candidate pair **at most once**). At constant physical particle density $\rho_0 = N / L^2$, each cell holds $\bar{m} = \rho_0 r_c^2 = \mathcal{O}(1)$ particles, reducing total distance checks to strictly $\mathcal{O}(N)$.''',
        "demo4_code": r'''heading("Demonstration 4: Spatial cell-list hashing O(N) against brute-force all-pairs O(N^2)")
rng_cl = np.random.default_rng(77)
cutoff_rc = 1.25
density_rho = 0.80  # Constant physical number density [particles / unit area]
n_particles_list = np.array([100, 200, 400, 800, 1600])

all_pair_checks, cell_cand_checks = [], []
print(f"{'N':>6s} | {'Box L':>7s} | {'True Pairs':>10s} | {'All-Pairs N(N-1)/2':>18s} | {'Cell-List Checks':>16s} | {'Speedup':>9s}")
print("-" * 80)
for n_p in n_particles_list:
    box_l = math.sqrt(n_p / density_rho)
    pts = rng_cl.uniform(0.0, box_l, size=(int(n_p), 2))
    cl_res = invariants_complexity.spatial_cell_list_neighbors(pts, cutoff_rc)
    if n_p <= 400:
        bf_pairs = invariants_complexity.brute_force_neighbors(pts, cutoff_rc)
        assert cl_res["pairs"] == bf_pairs  # Exact bit-for-bit sorted pair list match
    all_pair_checks.append(cl_res["all_pairs_count"])
    cell_cand_checks.append(cl_res["candidate_distance_checks"])
    print(f"{int(n_p):6d} | {box_l:7.2f} | {cl_res['n_pairs']:10,d} | {cl_res['all_pairs_count']:18,d} | "
          f"{cl_res['candidate_distance_checks']:16,d} | {cl_res['speedup_over_all_pairs']:8.1f}x")

fit_bf = invariants_complexity.fit_empirical_complexity(n_particles_list, np.array(all_pair_checks))
fit_cl = invariants_complexity.fit_empirical_complexity(n_particles_list, np.array(cell_cand_checks))
print(f"\nEmpirical scaling: Brute-Force p = {fit_bf['exponent_p']:.3f} ({fit_bf['complexity_class']}) vs Cell-List p = {fit_cl['exponent_p']:.3f} ({fit_cl['complexity_class']})")

fig, ax = plt.subplots(figsize=(7.6, 4.1))
ax.loglog(n_particles_list, all_pair_checks, "o-", color="#C0392B", lw=2.2, label=f"All-pairs brute force (p = {fit_bf['exponent_p']:.2f})")
ax.loglog(n_particles_list, cell_cand_checks, "s--", color="#2166AC", lw=2.2, label=f"Uniform cell-list stencil (p = {fit_cl['exponent_p']:.2f})")
ax.set_xlabel("Number of particles $N$ (at constant density $\\rho_0$)")
ax.set_ylabel("Pairwise distance evaluations")
ax.set_title("Cell lists against all pairs")
ax.legend(fontsize=8.5)
plt.show()

assert fit_bf["complexity_class"] == "O(N^2)" and fit_cl["complexity_class"] == "O(N)"
assert cell_cand_checks[-1] * 50 < all_pair_checks[-1]''',
        "post4_inside_md": r'''## Inside the algorithm

We inspect `invariants_complexity.sliding_window_max_monotonic_deque` and `invariants_complexity.spatial_cell_list_neighbors`, and implement another classic amortized $\mathcal{O}(N)$ workhorse: **Caterpillar / Two-Pointer Sliding Energy Window** (`two_pointer_subarray_energy_bound`), finding the longest contiguous sensor interval whose integrated non-negative power $\sum_{t=l}^r P_t \le E_{\max}$ in $\le 2N$ pointer advances instead of $\mathcal{O}(N^2)$ subarray scans.''',
        "inside_code": r'''heading("Inside the algorithm: Monotonic deque, cell lists and two-pointer energy-bounded subarray")
print(show_source(invariants_complexity.sliding_window_max_monotonic_deque))
print(show_source(invariants_complexity.spatial_cell_list_neighbors))

def two_pointer_subarray_energy_bound(power_arr: np.ndarray, max_energy: float) -> dict:
    """Find max-length contiguous subarray [left, right] with sum <= max_energy on non-negative array in O(N)."""
    p = np.asarray(power_arr, dtype=float).ravel()
    if np.any(p < 0.0) or max_energy < 0.0:
        raise ValueError("Non-negativity of power_arr is the structural invariant enabling monotone two-pointer advance")
    left = 0
    window_sum = 0.0
    best_len = 0
    best_span = (0, -1)
    pointer_moves = 0

    for right in range(p.size):
        window_sum += float(p[right])
        pointer_moves += 1
        while window_sum > max_energy and left <= right:
            window_sum -= float(p[left])
            left += 1
            pointer_moves += 1
        cur_len = right - left + 1
        if cur_len > best_len:
            best_len = cur_len
            best_span = (left, right)
    return {"max_length": best_len, "best_span": best_span, "pointer_moves": pointer_moves}

rng_tp = np.random.default_rng(31)
p_trace = rng_tp.uniform(0.5, 4.5, size=350)
e_cap = 42.0
tp_res = two_pointer_subarray_energy_bound(p_trace, e_cap)

# Verify against exact O(N^2) brute-force oracle:
bf_best = 0
for i in range(p_trace.size):
    s = 0.0
    for j in range(i, p_trace.size):
        s += float(p_trace[j])
        if s <= e_cap:
            bf_best = max(bf_best, j - i + 1)
        else:
            break

print(f"Two-Pointer max burst length = {tp_res['max_length']} (span {tp_res['best_span']}) in {tp_res['pointer_moves']} moves (<= 2N = {2*p_trace.size})")
assert tp_res["max_length"] == bf_best
assert tp_res["pointer_moves"] <= 2 * p_trace.size''',
        "check_code": r'''heading("Self-check for the exercises")
assert np.allclose(sat_res["sums"], oracle_sums, rtol=1e-12)
assert fit_bf["complexity_class"] == "O(N^2)" and fit_cl["complexity_class"] == "O(N)"
assert tp_res["max_length"] == bf_best
print("All checks passed.")''',
        "ex1_problem": r'''Verify Tarjan's exact potential telescoping identity `total_pushes - total_pops == final_deque_len >= 1` and `total_pushes + total_pops <= 2*N - 1` on `invariants_complexity.sliding_window_max_monotonic_deque` across strictly increasing, strictly decreasing, sawtooth, and impulse signals ($N = 3000, k = 200$).''',
        "ex1_code": r'''heading("Exercise 1: Tarjan potential function verification across adversarial signals")
n_adv, k_adv = 3000, 200
idx_arr = np.arange(n_adv, dtype=float)
adversarial_signals = {
    "Strictly increasing ramp": idx_arr,
    "Strictly decreasing ramp": -idx_arr,
    "High-frequency sawtooth":       np.mod(idx_arr, 37.0),
    "Sparse impulses":          ((np.mod(idx_arr, 199.0) == 0).astype(float)) * 100.0,
}

print(f"{'Signal Waveform':26s} | {'Pushes':>7s} | {'Pops':>7s} | {'Final Phi_N':>11s} | {'Pushes+Pops':>12s} | {'Bound 2N-1':>10s}")
print("-" * 86)
for name, sig in adversarial_signals.items():
    res = invariants_complexity.sliding_window_max_monotonic_deque(sig, k_adv)
    phi_final = res["total_pushes"] - res["total_pops"]
    tot_ops = res["total_pushes"] + res["total_pops"]
    print(f"{name:26s} | {res['total_pushes']:7d} | {res['total_pops']:7d} | {phi_final:11d} | {tot_ops:12d} | {2*n_adv - 1:10d}")
    assert res["total_pushes"] == n_adv
    assert 1 <= phi_final <= k_adv
    assert tot_ops == 2 * n_adv - phi_final <= 2 * n_adv - 1
    assert res["element_comparisons"] <= 2 * n_adv - 1

# Notice the two extremes: Increasing ramp pops EVERY prior element immediately (Phi_N = 1, Pops = N-1);
# Decreasing ramp NEVER pops from the back, only expiring from the front once i >= k (Phi_N = k, Pops = N-k)!''',
        "ex1_explain": r'''**Explanation.** Pushing an element stores $+1$ unit of potential $\Phi$ in the deque, and every future pop **pays for itself** by releasing $-1$ unit of stored potential. Because $\Phi_0 = 0$ and $\Phi_N \ge 1$ at loop end, $\sum (\text{pushes} + \text{pops}) = 2N - \Phi_N$ holds as an **exact algebraic identity** regardless of whether pops happen 1-by-1 (increasing ramp, $\Phi_N = 1$) or in sudden bursts of $k$ at once (sawtooth).''',
        "ex2_problem": r'''Quantify (a) exact element-shift operations in `list.pop(0)` vs. `deque.popleft()` across $N \in [500, 1000, 2000, 4000]$, and (b) silent false-negative neighbor misses when a $3 \times 3$ cell-list search uses an undersized cell width $h = 0.5\,r_c$.''',
        "ex2_code": r'''heading("Exercise 2: Audit of hidden O(N^2) list.pop(0) and undersized cell width h < r_c")
# (a) Draining an N-element FIFO queue: list.pop(0) shifts (m - 1) C-pointers on every pop
q_sizes = np.array([500, 1000, 2000, 4000], dtype=float)
list_shift_ops = 0.5 * q_sizes * (q_sizes - 1.0)
deque_ops = q_sizes.copy()
fit_list_pop0 = invariants_complexity.fit_empirical_complexity(q_sizes, list_shift_ops)
fit_deque_pop = invariants_complexity.fit_empirical_complexity(q_sizes, deque_ops)
print(f"(a) FIFO drain scaling: list.pop(0) shifts -> {fit_list_pop0['complexity_class']} (p={fit_list_pop0['exponent_p']:.2f}) vs deque.popleft() -> {fit_deque_pop['complexity_class']}")

# (b) Buggy 3x3 cell-list finder that buckets with cell width h_bad < cutoff_r:
def buggy_subcutoff_cell_list(coords: np.ndarray, cutoff_r: float, h_cell: float) -> list[tuple[int, int]]:
    pts = np.asarray(coords, dtype=float)
    r2 = cutoff_r * cutoff_r
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx in range(pts.shape[0]):
        buckets.setdefault((math.floor(pts[idx, 0] / h_cell), math.floor(pts[idx, 1] / h_cell)), []).append(idx)
    found = []
    for (cx, cy), mem in buckets.items():
        for a in range(len(mem)):
            for b in range(a + 1, len(mem)):
                i, j = mem[a], mem[b]
                if (pts[i, 0] - pts[j, 0]) ** 2 + (pts[i, 1] - pts[j, 1]) ** 2 <= r2:
                    found.append((min(i, j), max(i, j)))
        for dx_c, dy_c in [(0, 1), (1, -1), (1, 0), (1, 1)]:
            for i in mem:
                for j in buckets.get((cx + dx_c, cy + dy_c), []):
                    if (pts[i, 0] - pts[j, 0]) ** 2 + (pts[i, 1] - pts[j, 1]) ** 2 <= r2:
                        found.append((min(i, j), max(i, j)))
    found.sort()
    return found

rng_bug = np.random.default_rng(88)
pts_test = rng_bug.uniform(0.0, 12.0, size=(300, 2))
rc = 1.50
true_pairs = invariants_complexity.brute_force_neighbors(pts_test, rc)
good_h_pairs = buggy_subcutoff_cell_list(pts_test, rc, h_cell=rc)
bad_h_pairs = buggy_subcutoff_cell_list(pts_test, rc, h_cell=0.50 * rc)
missed_pct = 100.0 * (len(true_pairs) - len(bad_h_pairs)) / len(true_pairs)

print(f"(b) True pairs (r_c={rc}): {len(true_pairs)} | h = 1.0*r_c found: {len(good_h_pairs)} | h = 0.5*r_c found: {len(bad_h_pairs)} (missed {missed_pct:.1f}% of true neighbors)")
assert fit_list_pop0["complexity_class"] == "O(N^2)"
assert good_h_pairs == true_pairs
assert missed_pct > 20.0''',
        "ex2_explain": r'''**Explanation.** Python's `list` is a contiguous array of pointers, so `pop(0)` calls `memmove` on all remaining elements ($\sum_{m=1}^N (m-1) = N(N-1)/2$). With cells of width $h = 0.5\,r_c$, two points $0.6\,r_c$ apart can land in cells $(c_x, c_y)$ and $(c_x + 2, c_y)$, outside the $3\times 3$ stencil (`|dc| <= 1`); here 27.3 % of the true pairs are missed, and in a molecular dynamics run the corresponding short-range repulsive forces would be lost without any error message.''',
        "ex3_problem": r'''Implement `largest_zero_defect_rectangle_histogram(heights)` using an increasing monotonic stack in strictly $\mathcal{O}(N)$ time (`pushes == N + 1` including sentinel `0`, `pops <= N`), returning `max_area`, `best_span` `(left_idx, right_idx_exclusive, height)`, `pushes`, and `pops`. Verify exact equality against an $\mathcal{O}(N^2)$ brute-force oracle on 40 random and structured histograms.''',
        "ex3_code": r'''heading("Exercise 3: Implement it yourself — O(N) monotonic stack largest histogram rectangle")
def largest_zero_defect_rectangle_histogram(heights: np.ndarray) -> dict:
    """Find largest axis-aligned rectangle under histogram in O(N) via strictly increasing index stack."""
    h_arr = np.asarray(heights, dtype=float).ravel()
    if h_arr.size == 0 or np.any(h_arr < 0.0):
        raise ValueError("heights must be non-empty and non-negative.")
    n = h_arr.size
    # Append trailing sentinel height -1.0 at index n to flush all remaining open bars cleanly:
    stack: list[int] = []
    max_area = 0.0
    best_rect = (0, 0, 0.0)
    pushes = 0
    pops = 0

    for i in range(n + 1):
        cur_h = float(h_arr[i]) if i < n else -1.0
        while stack and float(h_arr[stack[-1]]) > cur_h:
            top_idx = stack.pop()
            pops += 1
            bar_h = float(h_arr[top_idx])
            left_bound = (stack[-1] + 1) if stack else 0
            width = i - left_bound
            area = bar_h * width
            if area > max_area:
                max_area = area
                best_rect = (left_bound, i, bar_h)
        if i < n:
            stack.append(i)
            pushes += 1

    return {"max_area": max_area, "best_rect": best_rect, "pushes": pushes, "pops": pops}

def _brute_histogram_oracle(heights: np.ndarray) -> float:
    h = np.asarray(heights, dtype=float).ravel()
    best = 0.0
    for i in range(h.size):
        min_h = float(h[i])
        for j in range(i, h.size):
            min_h = min(min_h, float(h[j]))
            best = max(best, min_h * (j - i + 1))
    return best

classic_bars = np.array([2.0, 1.0, 5.0, 6.0, 2.0, 3.0])
classic_res = largest_zero_defect_rectangle_histogram(classic_bars)
print(f"Classic [2, 1, 5, 6, 2, 3] -> max_area = {classic_res['max_area']:.1f}, rect (l, r, h) = {classic_res['best_rect']}")
assert classic_res["max_area"] == 10.0 and classic_res["best_rect"] == (2, 4, 5.0)

rng_hist = np.random.default_rng(404)
for t_idx in range(40):
    n_b = 90
    if t_idx == 0:
        bars = np.arange(1.0, n_b + 1.0)
    elif t_idx == 1:
        bars = np.arange(float(n_b), 0.0, -1.0)
    elif t_idx == 2:
        bars = np.full(n_b, 7.5)
    else:
        bars = rng_hist.integers(0, 50, size=n_b).astype(float)
    st_out = largest_zero_defect_rectangle_histogram(bars)
    bf_area = _brute_histogram_oracle(bars)
    assert np.isclose(st_out["max_area"], bf_area, rtol=1e-14)
    assert st_out["pushes"] == n_b and st_out["pops"] == n_b

print("Verified 100% optimality across 40 structured + random histograms with exact pushes == pops == N")''',
        "ex3_takeaway": r'''**Summary.** Whenever a bar at `top_idx` is popped by a shorter bar at `i`, `i` is its **first shorter bar on the right**, and the new stack top `stack[-1]` (by the increasing-stack invariant) is its **first shorter-or-equal bar on the left**. One $\mathcal{O}(N)$ pass thus discovers the maximal horizontal span of every bar simultaneously.''',
    },
    {
        "num": r'''04''',
        "slug": r'''04_recursive_decomposition_parametric_search_mergesort_inversions''',
        "title": r'''4. Divide and conquer: recursion trees, binary search on the answer and inversion counting''',
        "hook": r'''Suppose a microgrid designer asks: *What is the minimum LiFePO4 battery capacity $E_{\min}$ [MWh] needed to survive a 168-hour winter wind-and-solar drought with round-trip losses and inverter clipping without ever dropping below $10\%$ state of charge?* Because curtailment at full charge and the reserve floor are non-smooth, history-dependent nonlinearities, there is no closed-form algebraic inverse. Yet answering the forward yes/no question, *'Does a battery of fixed size $E$ survive all 168 hours?'*, is a trivial 168-step loop, and survival is **monotone** in $E$ (`False ... False, True ... True`). **Binary-searching the answer** (`divide_spatial.parametric_binary_search_min`) solves the inverse design problem to a tolerance of $10^{-9}\,\mathrm{MWh}$ in 41 forward simulations (Demonstration 2; the load and generation data are synthetic). This lecture covers **Mental Moves #11–#12**: parametric search, Master-Theorem recursion trees, `mergesort_with_inversions`, and unimodal golden-section search.''',
        "objectives": [
            r'''Predict recursive divide-and-conquer scaling via the **Master Theorem** $T(N) = a\,T(N/b) + c\,N^d$ across leaf-dominated ($a > b^d$), balanced ($a = b^d$), and root-dominated ($a < b^d$) regimes.''',
            r'''Invert hard engineering sizing & scheduling problems into monotone yes/no feasibility checks via `divide_spatial.parametric_binary_search_min` and `parametric_binary_search_int`.''',
            r'''Piggyback global disorder statistics (exact pairwise inversions $I$ and Kendall $\tau$) onto $\mathcal{O}(N\log N)$ sorting using `divide_spatial.mergesort_with_inversions`.''',
            r'''Minimize noisy or non-differentiable unimodal engineering cost functions without derivatives via golden-section bracket reduction.''',
        ],
        "sec1_md": r'''## 1. Recursion Trees & The Master Theorem $T(N) = a\,T(N/b) + c\,N^d$

Splitting a problem of size $N$ into $a$ subproblems of size $N/b$ with $c\,N^d$ divide/merge work creates a tree of depth $L = \log_b N$. At depth $\ell \in \{0, \dots, L\}$, there are $a^\ell$ nodes each doing $c\,(N/b^\ell)^d$ work, so level-$\ell$ total work is a **geometric series** with ratio $\rho = a / b^d$:

$$T(N) = c\,N^d \sum_{\ell=0}^{\log_b N} \left(\frac{a}{b^d}\right)^\ell \implies \begin{cases} \Theta(N^d) & \text{if } a < b^d \text{ (Root-dominated: geometric decay, e.g. Quickselect)}, \\ \Theta(N^d \log N) & \text{if } a = b^d \text{ (Balanced levels: MergeSort, Cooley–Tukey FFT)}, \\ \Theta(N^{\log_b a}) & \text{if } a > b^d \text{ (Leaf-dominated: } a^L = N^{\log_b a}\text{ leaves, e.g. Karatsuba/Strassen)}. \end{cases} \tag{1.1}$$''',
        "demo1_code": r'''heading("Demonstration 1: Empirical verification of all three master-theorem regimes")
def eval_recurrence_work(n: int, a: int, b: int, d: int) -> float:
    """Exact work count of T(N) = a * T(N // b) + N^d with base T(1) = 1."""
    if n <= 1:
        return 1.0
    return a * eval_recurrence_work(n // b, a, b, d) + float(n ** d)

n_pows = np.array([2 ** k for k in range(4, 13)], dtype=float)
cases = [
    ("Root-dominated (a=1, b=2, d=1 -> O(N))",         1, 2, 1, "O(N)"),
    ("Balanced tree (a=2, b=2, d=1 -> O(N log N))",    2, 2, 1, "O(N log N)"),
    ("Karatsuba split (a=3, b=2, d=1 -> O(N^1.585))",  3, 2, 1, "O(N^2)"),
    ("Leaf-dominated (a=4, b=2, d=1 -> O(N^2))",       4, 2, 1, "O(N^2)"),
]

fig, ax = plt.subplots(figsize=(7.8, 4.2))
for label, a_c, b_c, d_c, _ in cases:
    w_vals = np.array([eval_recurrence_work(int(n_v), a_c, b_c, d_c) for n_v in n_pows])
    fit_r = invariants_complexity.fit_empirical_complexity(n_pows, w_vals)
    theo_exp = max(float(d_c), math.log(a_c, b_c))
    print(f"{label:46s} | Fitted p = {fit_r['exponent_p']:.3f} | Master max(d, log_b a) = {theo_exp:.3f}")
    ax.loglog(n_pows, w_vals, "o-", lw=2.0, label=f"{label.split('->')[0].strip()} (p={fit_r['exponent_p']:.2f})")
    if a_c != b_c ** d_c:
        assert abs(fit_r["exponent_p"] - theo_exp) < 0.06

ax.set_xlabel("Problem size $N = 2^k$")
ax.set_ylabel("Total recursion-tree work $T(N)$")
ax.set_title("Three regimes of the master theorem")
ax.legend(fontsize=8.0)
plt.show()''',
        "post1_sec2_md": r'''- Karatsuba multiplication uses $a = 3$ products of half-width integers instead of $a = 4$. Removing one recursive call per split lowers the leaf exponent from $\log_2 4 = 2.000$ to $\log_2 3 = 1.585$, and the fitted exponent, 1.607, agrees.

---

## 2. "Binary-Searching the Answer" on Monotone Feasibility (`parametric_binary_search_min`)

**Mental Move #11, Binary-Search the Answer on Monotone Feasibility:** Whenever an optimization problem asks for the **minimum capacity/budget/deadline $x^*$** such that a complex system succeeds, check whether feasibility $P(x) \in \{\mathrm{False}, \mathrm{True}\}$ is **monotone** ($x_1 \le x_2 \land P(x_1) \implies P(x_2)$). If so, maintain the bracket invariant:

$$P(\mathrm{lo}) = \mathrm{False} \quad \land \quad P(\mathrm{hi}) = \mathrm{True}, \qquad \mathrm{hi}_k - \mathrm{lo}_k = \frac{\mathrm{hi}_0 - \mathrm{lo}_0}{2^k} \tag{2.1}$$

We apply `parametric_binary_search_min` to size a **168-hour solar+wind island microgrid battery** (with charging/discharging efficiencies $\eta_c = \eta_d = 0.94$, full-charge curtailment, and a $10\%$ minimum reserve floor), and `parametric_binary_search_int` to size the **minimum fleet of parallel chemical autoclaves** needed to finish $28$ ordered batch jobs within $48$ hours.''',
        "demo2_code": r'''heading("Demonstration 2: Parametric binary search — microgrid battery sizing and autoclave fleet dispatch")
hours = np.arange(168, dtype=float)
# 7-day solar + wind generation with a severe Days 3-5 calm/cloudy "dunkelflaute" dip vs industrial load [MW]:
drought_env = 1.0 - 0.72 * np.exp(-((hours - 90.0) / 28.0) ** 2)
gen_mw = drought_env * (18.0 * np.maximum(0.0, np.sin(math.pi * ((hours % 24.0) - 6.0) / 12.0)) + 7.5 + 2.5 * np.cos(hours / 9.0))
load_mw = 9.2 + 2.1 * np.sin(2.0 * math.pi * (hours - 8.0) / 24.0)
net_surplus_mw = gen_mw - load_mw

def simulate_microgrid_soc(cap_mwh: float) -> tuple[bool, np.ndarray]:
    """Forward 168-h battery simulator (starts 85% charged, curtails above cap_mwh, fails if SoC < 10% cap)."""
    if cap_mwh <= 0.0:
        return False, np.zeros(hours.size + 1)
    soc = np.empty(hours.size + 1, dtype=float)
    soc[0] = 0.85 * cap_mwh
    eta_c, eta_d = 0.94, 0.94
    floor_mwh = 0.10 * cap_mwh
    for t_i, dp in enumerate(net_surplus_mw):
        nxt = soc[t_i] + (eta_c * dp if dp >= 0.0 else dp / eta_d)
        soc[t_i + 1] = min(cap_mwh, nxt)
        if soc[t_i + 1] < floor_mwh:
            soc[t_i + 1 :] = soc[t_i + 1]
            return False, soc
    return True, soc

bat_opt = divide_spatial.parametric_binary_search_min(lambda c: simulate_microgrid_soc(c)[0], lo=0.0, hi=500.0, tol=1.0e-9)
e_min = bat_opt["threshold"]
print(f"Minimum microgrid battery E_min = {e_min:.6f} MWh found in {bat_opt['evaluations']} forward simulations")

# Discrete integer parametric search: minimum number of parallel reactors K to complete sequential jobs <= 48.0 h:
job_hours = np.array([6.5, 4.0, 8.0, 5.5, 7.0, 3.5, 9.0, 6.0, 5.0, 7.5, 8.5, 4.5, 6.0, 7.0,
                      5.0, 8.0, 6.5, 4.0, 7.5, 5.5, 6.0, 8.5, 4.5, 5.0, 7.0, 6.0, 5.5, 6.5])
deadline_h = 48.0

def fleet_finishes_on_time(k_reactors: int) -> bool:
    if k_reactors < 1:
        return False
    # Assign each next job in queue to whichever reactor becomes free earliest:
    loads = [0.0] * k_reactors
    for jh in job_hours:
        idx_min = int(np.argmin(loads))
        loads[idx_min] += float(jh)
        if loads[idx_min] > deadline_h:
            return False
    return True

fleet_opt = divide_spatial.parametric_binary_search_int(fleet_finishes_on_time, lo=1, hi=len(job_hours))
k_min = fleet_opt["threshold"]
print(f"Minimum parallel autoclave fleet K_min = {k_min} units (evals = {fleet_opt['evaluations']} vs {len(job_hours)} linear scan)")

_, soc_under = simulate_microgrid_soc(0.85 * e_min)
_, soc_exact = simulate_microgrid_soc(e_min)
_, soc_over = simulate_microgrid_soc(1.20 * e_min)

fig, ax = plt.subplots(figsize=(8.0, 4.1))
ax.plot(soc_under / (0.85 * e_min) * 100.0, "--", color="#C0392B", lw=1.9, label=f"Undersized 0.85 E_min ({0.85*e_min:.1f} MWh -> blackout)")
ax.plot(soc_exact / e_min * 100.0, "-", color="#2166AC", lw=2.3, label=f"Optimal E_min ({e_min:.1f} MWh -> grazes 10% floor)")
ax.plot(soc_over / (1.20 * e_min) * 100.0, "-.", color="#2E8B57", lw=1.8, label=f"Oversized 1.20 E_min ({1.20*e_min:.1f} MWh)")
ax.axhline(10.0, color="k", ls=":", lw=1.4, label="10% minimum reserve contract")
ax.set_xlabel("Simulation time $t$ [hours]")
ax.set_ylabel("Battery state of charge [%]")
ax.set_title("Battery sized by binary search on the answer")
ax.legend(fontsize=8.2)
plt.show()

assert bat_opt["feasible"] and simulate_microgrid_soc(e_min)[0] and not simulate_microgrid_soc(e_min - 1.0e-6)[0]
assert fleet_opt["feasible"] and fleet_finishes_on_time(k_min) and not fleet_finishes_on_time(k_min - 1)''',
        "post2_sec3_md": r'''- In the solid blue curve the battery sized at $E_{\min} = 228.2\,\mathrm{MWh}$ just touches the $10\,\%$ reserve floor at the bottom of the calm, cloudy spell and then recovers; a battery $10^{-6}\,\mathrm{MWh}$ smaller fails. The bisection needed 41 simulations and no derivatives.

---

## 3. Piggybacking Global Inversions onto MergeSort (`mergesort_with_inversions`)

In stratified ocean/atmospheric columns (buoyancy density inversions where heavier fluid sits above lighter fluid) and sensor rank-correlation tests, an **inversion** is a pair of indices $i < j$ with $A_i > A_j$. Counting all $\binom{N}{2}$ pairs takes $\mathcal{O}(N^2)$.

**Mental Move #12, Piggyback Global Counts onto Divide-and-Conquer:** During the merge step of `divide_spatial.mergesort_with_inversions`, both `left` and `right` halves are already sorted. Whenever `left[i] > right[j]`, **every remaining element in `left[i : nl]` is also strictly greater than `right[j]`**, contributing `nl - i` cross-inversions in a **single $\mathcal{O}(1)$ integer addition**.''',
        "demo3_code": r'''heading("Demonstration 3: O(N log N) stratification disorder and inversion counting via MergeSort")
# Verify boundary cases: sorted (0), reverse-sorted (N*(N-1)//2), and random against O(N^2) oracle:
n_check = 120
sorted_res = divide_spatial.mergesort_with_inversions(np.arange(n_check, dtype=float))
rev_res = divide_spatial.mergesort_with_inversions(np.arange(n_check, 0, -1, dtype=float))

rng_inv = np.random.default_rng(19)
noisy_col = np.linspace(1020.0, 1028.0, n_check) + rng_inv.normal(0.0, 1.2, size=n_check)
ms_res = divide_spatial.mergesort_with_inversions(noisy_col)
oracle_inv = sum(1 for i in range(n_check) for j in range(i + 1, n_check) if noisy_col[i] > noisy_col[j])

print(f"Sorted inversions         : {sorted_res['inversions']} (exact = 0)")
print(f"Reverse-sorted inversions : {rev_res['inversions']} (exact N(N-1)/2 = {n_check*(n_check-1)//2})")
print(f"Turbulent density profile : MergeSort = {ms_res['inversions']} vs Brute-Force = {oracle_inv} (comps = {ms_res['comparisons']} vs {n_check*(n_check-1)//2})")

sizes_ms = np.array([100, 200, 400, 800, 1600, 3200], dtype=float)
comps_ms = [divide_spatial.mergesort_with_inversions(rng_inv.normal(size=int(s)))["comparisons"] for s in sizes_ms]
fit_ms = invariants_complexity.fit_empirical_complexity(sizes_ms, np.array(comps_ms, dtype=float))
print(f"MergeSort empirical complexity class: {fit_ms['complexity_class']} (fitted p = {fit_ms['exponent_p']:.3f})")

assert sorted_res["inversions"] == 0
assert rev_res["inversions"] == n_check * (n_check - 1) // 2
assert ms_res["inversions"] == oracle_inv
assert np.all(np.diff(ms_res["sorted"]) >= 0.0)
assert fit_ms["complexity_class"] == "O(N log N)"''',
        "post3_sec4_md": r'''- At $N = 3{,}200$, `mergesort_with_inversions` counts the inversions in $33{,}265$ comparisons instead of $5.12 \times 10^6$, a factor of 154 fewer. For $N = 10^6$ the ratio estimated from $N \log_2 N$ is about $2.5 \times 10^4$.

---

## 4. Derivative-Free Unimodal Optimization: Golden-Section Search

What if we want to **minimize** a continuous cost $J(D)$ (such as annualized pipe capital $a D^{1.5}$ + turbulent pumping OPEX $b D^{-4.75}$ + non-differentiable V-shaped thermal expansion penalty $|D - D_{\mathrm{nom}}|$) without derivatives? Binary search does *not* apply directly to values $J(x)$ unless we compute derivatives, because $J(x)$ goes **down then up** (unimodal). **Golden-Section Search** places interior probes at golden-ratio fractions $1 - \varphi^{-1} \approx 0.3820$ and $\varphi^{-1} \approx 0.6180$ ($\varphi = \frac{1+\sqrt{5}}{2}$), reusing **one interior evaluation on every step** to shrink the bracket by $0.6180^k$.''',
        "demo4_code": r'''heading("Demonstration 4: Golden-section unimodal optimization on non-smooth pipe total annual cost")
def total_pipe_cost_nonsmooth(diam_m: float) -> float:
    """Annualized pipe CAPEX + pumping power + non-differentiable flange-adapter kinks [kUSD/yr]."""
    capex = 42.0 * (diam_m ** 1.55)
    pumping = 0.048 * (diam_m ** (-4.75))
    kink_penalty = 3.2 * abs(diam_m - 0.25) + 1.8 * max(0.0, 0.18 - diam_m)
    return capex + pumping + kink_penalty

def golden_section_minimize(fn, a: float, b: float, tol: float = 1.0e-10) -> dict:
    """Minimize strictly unimodal function fn on [a, b] reusing one interior evaluation per iteration."""
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0  # 0.6180339887...
    inv_phi2 = (3.0 - math.sqrt(5.0)) / 2.0 # 0.3819660112...
    left, right = float(a), float(b)
    h = right - left
    x1 = left + inv_phi2 * h
    x2 = left + inv_phi * h
    f1, f2 = fn(x1), fn(x2)
    evals = 2
    while h > tol:
        h *= inv_phi
        evals += 1
        if f1 < f2:
            right, x2, f2 = x2, x1, f1
            x1 = left + inv_phi2 * h
            f1 = fn(x1)
        else:
            left, x1, f1 = x1, x2, f2
            x2 = left + inv_phi * h
            f2 = fn(x2)
    x_opt = 0.5 * (left + right)
    return {"x_min": x_opt, "f_min": fn(x_opt), "evaluations": evals + 1}

gs_res = golden_section_minimize(total_pipe_cost_nonsmooth, a=0.08, b=0.60, tol=1.0e-10)
d_grid = np.linspace(0.08, 0.60, 4000)
j_grid = np.array([total_pipe_cost_nonsmooth(float(d)) for d in d_grid])
d_grid_best = float(d_grid[int(np.argmin(j_grid))])

print(f"Golden-section optimal diameter D* = {gs_res['x_min']:.9f} m (min cost = {gs_res['f_min']:.6f} kUSD/yr) in {gs_res['evaluations']} evals")
assert abs(gs_res["x_min"] - d_grid_best) < 2.0e-4
assert gs_res["f_min"] <= float(np.min(j_grid)) + 1.0e-12''',
        "post4_inside_md": r'''## Inside the algorithm

We inspect `divide_spatial.parametric_binary_search_min` and `divide_spatial.mergesort_with_inversions`, and implement **Hoare/Dijkstra Randomized Quickselect** (`quickselect_kth_order_statistic`), which combines Lecture 2's 3-way partition invariant with Lecture 4's root-dominated recursion ($a = 1, b \approx 2, d = 1 \implies \mathcal{O}(N)$ expected comparisons) to find the exact median or $k$-th quantile **without sorting the discarded half**.''',
        "inside_code": r'''heading("Inside the algorithm: Parametric search, MergeSort and O(N) randomized quickselect")
print(show_source(divide_spatial.parametric_binary_search_min))
print(show_source(divide_spatial.mergesort_with_inversions))

def quickselect_kth_order_statistic(values: np.ndarray, k_index: int, seed: int = 0) -> dict:
    """Select exact 0-indexed k-th smallest element in O(N) expected comparisons via 3-way partition pruning."""
    work = np.asarray(values, dtype=float).ravel().copy()
    if not (0 <= k_index < work.size):
        raise ValueError("Require 0 <= k_index < len(values).")
    rng = np.random.default_rng(seed)
    lo_b, hi_b = 0, work.size - 1
    total_comps = 0

    while lo_b < hi_b:
        piv = float(work[int(rng.integers(lo_b, hi_b + 1))])
        # 3-way partition work[lo_b : hi_b + 1] around piv -> handles massive duplicate ties in O(N)
        lt, i, gt = lo_b, lo_b, hi_b
        while i <= gt:
            total_comps += 1
            if work[i] < piv:
                work[lt], work[i] = work[i], work[lt]
                lt += 1
                i += 1
            elif work[i] > piv:
                total_comps += 1
                work[i], work[gt] = work[gt], work[i]
                gt -= 1
            else:
                total_comps += 1
                i += 1
        if k_index < lt:
            hi_b = lt - 1
        elif k_index > gt:
            lo_b = gt + 1
        else:
            return {"kth_value": piv, "comparisons": total_comps}
    return {"kth_value": float(work[lo_b]), "comparisons": total_comps}

rng_qs = np.random.default_rng(123)
big_arr = rng_qs.normal(100.0, 15.0, size=4096)
qs_med = quickselect_kth_order_statistic(big_arr, k_index=2048, seed=7)
ms_full = divide_spatial.mergesort_with_inversions(big_arr)

print(f"N = 4096 median -> Quickselect = {qs_med['kth_value']:.10f} ({qs_med['comparisons']:,d} comps) vs MergeSort = {ms_full['sorted'][2048]:.10f} ({ms_full['comparisons']:,d} comps)")
assert qs_med["kth_value"] == float(ms_full["sorted"][2048])
assert qs_med["comparisons"] < 0.45 * ms_full["comparisons"]''',
        "check_code": r'''heading("Self-check for the exercises")
assert bat_opt["feasible"] and fleet_opt["feasible"]
assert ms_res["inversions"] == oracle_inv
assert qs_med["kth_value"] == float(ms_full["sorted"][2048])
print("All checks passed.")''',
        "ex1_problem": r'''Verify the exact identity $\tau = 1 - \frac{4\,I}{N(N-1)}$ using `divide_spatial.mergesort_with_inversions` against $\mathcal{O}(N^2)$ concordant/discordant pair counting across identity ($\tau = +1$), reverse ($\tau = -1$), and 30 random permutations of $N = 80$ distinct sensors.''',
        "ex1_code": r'''heading("Exercise 1: Exact Kendall-tau rank correlation in O(N log N) via MergeSort inversions")
def kendall_tau_mergesort(rank_x: np.ndarray, rank_y: np.ndarray) -> float:
    """Compute exact Kendall tau for two rankings without ties in O(N log N)."""
    order_x = np.argsort(rank_x)
    y_aligned = np.asarray(rank_y, dtype=float)[order_x]
    n = y_aligned.size
    inv = divide_spatial.mergesort_with_inversions(y_aligned)["inversions"]
    return 1.0 - (4.0 * inv) / (n * (n - 1))

def kendall_tau_brute_oracle(rank_x: np.ndarray, rank_y: np.ndarray) -> float:
    n = rank_x.size
    conc, disc = 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (rank_x[i] - rank_x[j]) * (rank_y[i] - rank_y[j])
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    return (conc - disc) / (0.5 * n * (n - 1))

n_kt = 80
base_r = np.arange(n_kt, dtype=float)
assert kendall_tau_mergesort(base_r, base_r) == 1.0
assert kendall_tau_mergesort(base_r, base_r[::-1]) == -1.0

rng_kt = np.random.default_rng(61)
taus = []
for _ in range(30):
    rx = rng_kt.permutation(n_kt).astype(float)
    ry = rng_kt.permutation(n_kt).astype(float)
    t_fast = kendall_tau_mergesort(rx, ry)
    t_slow = kendall_tau_brute_oracle(rx, ry)
    taus.append(t_fast)
    assert abs(t_fast - t_slow) < 1.0e-15

print(f"Verified 30 random N={n_kt} permutations to < 1e-15 Sample mean E[tau] = {np.mean(taus):+.4f} (theory = 0.0000)")''',
        "ex1_explain": r'''**Explanation.** Permuting both arrays so $X_0 < X_1 < \dots < X_{N-1}$ leaves every pair's concordance unchanged while forcing $X_i - X_j < 0$ for all $i < j$. Consequently, pair $(i, j)$ is discordant ($D$) iff $Y_i > Y_j$ (an inversion) and concordant ($C = \binom{N}{2} - D$) otherwise, giving $(C - D)/\binom{N}{2} = (\binom{N}{2} - 2I)/\binom{N}{2} = 1 - \frac{4I}{N(N-1)}$.''',
        "ex2_problem": r'''Demonstrate (a) how `parametric_binary_search_min` fails silently on a non-monotone rotor resonance predicate $A(\omega) \le 2.0\,\mathrm{mm}$ over $\omega \in [35, 100]\,\mathrm{rad/s}$ with resonance peaks near 35 and 78 rad/s (the search misses the unsafe band around 78 rad/s), and (b) how changing `<=` to `<` in MergeSort fabricates $\binom{N}{2}$ fake inversions on a constant sensor vector.''',
        "ex2_code": r'''heading("Exercise 2: Audit of non-monotone resonance trap and strict `<` MergeSort tie corruption")
# (a) Synthetic rotor vibration amplitude [mm] with two resonance peaks, near 35 and 78 rad/s: the predicate is False, True, False, True along the speed axis.
def bimodal_safe(omega: float) -> bool:
    r1 = 5.0 * math.exp(-((omega - 35.0) / 6.0) ** 2)
    r2 = 3.5 * math.exp(-((omega - 78.0) / 3.5) ** 2)
    return (0.5 + r1 + r2) <= 2.0

# The lowest speed above which the rotor stays safe up to 100 rad/s is about 81.7 rad/s
bs_wrong = divide_spatial.parametric_binary_search_min(bimodal_safe, lo=35.0, hi=100.0, tol=1e-6)
grid_w = np.linspace(35.0, 100.0, 2000)
unsafe_above_reported = [float(w) for w in grid_w if w > bs_wrong["threshold"] and not bimodal_safe(float(w))]
print(f"(a) Parametric binary search reported threshold = {bs_wrong['threshold']:.2f} rad/s,")
print(f"    yet {len(unsafe_above_reported)} supercritical speeds above {bs_wrong['threshold']:.1f} rad/s (around 78 rad/s) are unsafe")

# (b) MergeSort with strict `<` instead of `<=` on identical values [5.0, 5.0, ..., 5.0]:
def buggy_strict_lt_inversions(values: list[float]) -> int:
    inv = [0]
    def _ms(sub: list[float]) -> list[float]:
        if len(sub) <= 1:
            return sub
        mid = len(sub) // 2
        left, right = _ms(sub[:mid]), _ms(sub[mid:])
        out, i, j = [], 0, 0
        while i < len(left) and j < len(right):
            if left[i] < right[j]:  # <-- BUG: ties take the `else` branch and count as inversions
                out.append(left[i]); i += 1
            else:
                out.append(right[j]); inv[0] += len(left) - i; j += 1
        return out + left[i:] + right[j:]
    _ms(values)
    return inv[0]

const_8 = [5.0] * 8
fake_inv = buggy_strict_lt_inversions(const_8)
true_inv = divide_spatial.mergesort_with_inversions(np.array(const_8))["inversions"]
print(f"\n(b) Constant array [5.0]*8: True inversions = {true_inv} vs Buggy `<` MergeSort = {fake_inv} (= 8*7/2 = 28)")

assert len(unsafe_above_reported) > 50
assert true_inv == 0 and fake_inv == 8 * 7 // 2''',
        "ex2_explain": r'''**Explanation.** Binary-searching the answer relies entirely on the monotonicity implication $P(x_1) \implies P(x_2)$ for all $x_2 > x_1$; when multiple resonant modes create `False -> True -> False -> True` islands, `mid = 67.5` evaluates `True` and discards `[67.5, 100]`, hiding the second critical speed at $78\,\mathrm{rad/s}$. In MergeSort, equal elements $A_i = A_j$ ($i < j$) are **not** inversions and must be emitted from `left` first (`<=`) to preserve stability.''',
        "ex3_problem": r'''Implement `min_relay_radius_connected(coords, max_hops)` using BFS from gateway station `0` inside `divide_spatial.parametric_binary_search_min` on `constants_benchmarks.make_sensor_station_coords(n_stations=50, seed=42)`. Verify monotonically decreasing $R_{\min}$ across `max_hops in [1, 2, 3, 4, 6, 49]`, cross-check against exact discrete pairwise distance binary search, and plot the 4-hop radio relay tree.''',
        "ex3_code": r'''heading("Exercise 3: Implement it yourself — minimum multi-hop radio relay radius (BFS + parametric search)")
from collections import deque

def _can_reach_all_within_hops(dist_mat: np.ndarray, radius: float, max_hops: int) -> tuple[bool, list[tuple[int, int]]]:
    n = dist_mat.shape[0]
    visited = [False] * n
    visited[0] = True
    q: deque[tuple[int, int]] = deque([(0, 0)])
    tree_edges: list[tuple[int, int]] = []
    reached = 1
    while q:
        u, d_hop = q.popleft()
        if d_hop >= max_hops:
            continue
        for v in range(n):
            if not visited[v] and dist_mat[u, v] <= radius:
                visited[v] = True
                reached += 1
                tree_edges.append((u, v))
                q.append((v, d_hop + 1))
    return reached == n, tree_edges

def min_relay_radius_connected(coords: np.ndarray, max_hops: int) -> dict:
    """Find minimum radio range [km] connecting all stations to gateway 0 in <= max_hops via parametric search."""
    pts = np.asarray(coords, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or max_hops < 1:
        raise ValueError("Require (N, 2) coords and max_hops >= 1.")
    diff = pts[:, None, :] - pts[None, :, :]
    dist_mat = np.hypot(diff[:, :, 0], diff[:, :, 1])
    hi_bound = float(np.max(dist_mat))

    res = divide_spatial.parametric_binary_search_min(
        lambda r: _can_reach_all_within_hops(dist_mat, r, max_hops)[0],
        lo=0.0,
        hi=hi_bound,
        tol=1.0e-9,
    )
    # Cross-check against exact sorted pairwise distances via integer parametric binary search:
    uniq_dists = np.unique(dist_mat)
    int_res = divide_spatial.parametric_binary_search_int(
        lambda idx: _can_reach_all_within_hops(dist_mat, float(uniq_dists[idx]), max_hops)[0],
        lo=0,
        hi=uniq_dists.size - 1,
    )
    exact_edge_r = float(uniq_dists[int_res["threshold"]])
    _, edges = _can_reach_all_within_hops(dist_mat, exact_edge_r, max_hops)
    return {
        "min_radius_km": res["threshold"],
        "exact_edge_radius_km": exact_edge_r,
        "evaluations": res["evaluations"],
        "bfs_tree_edges": edges,
    }

stations = constants_benchmarks.make_sensor_station_coords(n_stations=50, seed=42)
hop_budgets = [1, 2, 3, 4, 6, 49]
radii_by_hops = []
for h_b in hop_budgets:
    out_h = min_relay_radius_connected(stations, h_b)
    radii_by_hops.append(out_h["min_radius_km"])
    print(f"max_hops = {h_b:2d} -> R_min = {out_h['min_radius_km']:8.4f} km (exact pairwise edge = {out_h['exact_edge_radius_km']:8.4f} km)")
    assert abs(out_h["min_radius_km"] - out_h["exact_edge_radius_km"]) < 1.0e-7

mesh_4 = min_relay_radius_connected(stations, max_hops=4)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
for u_i, v_i in mesh_4["bfs_tree_edges"]:
    ax1.plot([stations[u_i, 0], stations[v_i, 0]], [stations[u_i, 1], stations[v_i, 1]], "-", color="#2166AC", lw=1.2, alpha=0.75)
ax1.scatter(stations[1:, 0], stations[1:, 1], color="#2E8B57", s=35, zorder=4, label="Field sensors (1..49)")
ax1.scatter([stations[0, 0]], [stations[0, 1]], color="#C0392B", marker="*", s=150, zorder=5, label="Gateway hub 0")
ax1.set_xlabel("East coordinate $x$ [km]")
ax1.set_ylabel("North coordinate $y$ [km]")
ax1.set_title(f"Optimal 4-hop relay tree ($R_{{\\min}} = {mesh_4['min_radius_km']:.2f}$ km)")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.0)

ax2.plot(hop_budgets, radii_by_hops, "o-", color="#C0392B", lw=2.1)
ax2.set_xlabel("Maximum allowed radio hops")
ax2.set_ylabel(r"Minimum required radio range $R_{\min}$ [km]")
ax2.set_title("Multi-hop relaying lowers the required range")
label_panels(fig)
plt.show()

assert all(radii_by_hops[i] >= radii_by_hops[i + 1] - 1e-9 for i in range(len(radii_by_hops) - 1))
assert radii_by_hops[-1] < 0.35 * radii_by_hops[0]''',
        "ex3_takeaway": r'''**Summary.** The threshold $R_{\min}$ is always one of the $\binom{N}{2}$ pairwise distances. Continuous bisection with `parametric_binary_search_min` approaches it to within its tolerance, while bisection over the sorted distances with `parametric_binary_search_int` finds the critical link exactly in $\lceil \log_2 \binom{50}{2} \rceil = 11$ BFS runs. Going from one hop to four lowers $R_{\min}$ from 88.3 km to 27.8 km; if the transmitter power scales as $R^2$ (an assumption, as in free space), that is a factor of about 10 in power.''',
    },
    {
        "num": r'''05''',
        "slug": r'''05_spatial_frequency_hierarchies_barnes_hut_quadtrees_fft''',
        "title": r'''5. Spatial and frequency hierarchies: Barnes–Hut quadtrees and the fast Fourier transform''',
        "hook": r'''In Lecture 3, spatial cell lists reduced short-range cutoff interactions ($r \le r_c$) from $\mathcal{O}(N^2)$ to $\mathcal{O}(N)$. But what about **long-range forces that never cut off**, gravitational galaxies, Coulomb plasmas, Biot–Savart vortex sheets ($F \propto 1/r^2$), or **global integral convolutions** across millions of acoustic/radar samples? Two hierarchical divide-and-conquer methods reduce such $\mathcal{O}(N^2)$ sums to $\mathcal{O}(N \log N)$ (the FFT and the fast multipole method, a refinement of the Barnes–Hut idea, are both on the list of ten algorithms of the twentieth century compiled by Dongarra & Sullivan, 2000): **Barnes–Hut Multipole Quadtrees** (`divide_spatial.barnes_hut_quadtree_2d`) lump distant spatial clusters into centers of mass whenever $s / d < \theta$, while **Cooley–Tukey Radix-2 FFT** (`divide_spatial.radix2_fft_convolve`) diagonalizes convolution in frequency space (**Mental Moves #13–#14**).''',
        "objectives": [
            r'''Construct adaptive 2-D spatial trees via `divide_spatial.barnes_hut_quadtree_2d`, verifying exact machine-precision agreement with $\mathcal{O}(N^2)$ $N$-body forces at $\theta = 0$ and $\mathcal{O}(N\log N)$ speedup for $\theta > 0$.''',
            r'''Quantify the **Speedup vs. Force-Accuracy Pareto Frontier** across multipole opening angles $\theta \in [0, 1.1]$.''',
            r'''Execute exact $\mathcal{O}(N\log N)$ linear convolution via `divide_spatial.radix2_fft_convolve`, relating Cooley–Tukey even/odd index parity to roots-of-unity butterfly stages.''',
            r'''Detect deeply buried chirp echoes under negative signal-to-noise ratio ($\mathrm{SNR} < 0\,\mathrm{dB}$) via FFT matched-filter cross-correlation.''',
        ],
        "sec1_md": r'''## 1. Adaptive Spatial Hierarchy: 2-D Barnes–Hut Quadtrees (`barnes_hut_quadtree_2d`)

Unlike short-range Lennard-Jones potentials, gravitational and electrostatic forces $\mathbf{F}_{ij} = m_i m_j (\mathbf{x}_j - \mathbf{x}_i) / (\|\mathbf{x}_j - \mathbf{x}_i\|^2 + \varepsilon^2)^{3/2}$ couple **every body to every other body** ($N(N-1)$ evaluations). Yet if you stand on Earth, you do not sum the gravitational pull of $10^{11}$ individual stars in the Andromeda Galaxy, you treat Andromeda as **one point mass $M = \sum m_j$ at its center of mass $\mathbf{X}_{\mathrm{cm}} = \frac{1}{M}\sum m_j \mathbf{x}_j$**.

**Mental Move #13, Lump Distant Clusters via Multipole Trees** (Barnes & Hut, *Nature* 1986) recursively subdivides occupied 2-D quadrants until every leaf holds $1$ body, precomputing $(M, \mathbf{X}_{\mathrm{cm}})$ at every internal node in $\mathcal{O}(N \log N)$. When evaluating force on body $i$ from a cell of width $s$ at center-of-mass distance $d$:

$$\frac{s}{d} < \theta \implies \text{accept monopole } (M, \mathbf{X}_{\mathrm{cm}}) \text{ in } \mathcal{O}(1); \qquad \text{otherwise recurse into its } 4 \text{ children} \tag{1.1}$$''',
        "demo1_code": r'''heading("Demonstration 1: Adaptive 2-D Barnes-Hut quadtree around clustered vortex and star cores")
rng_bh = np.random.default_rng(1986)
cores = np.array([[20.0, 22.0], [76.0, 28.0], [48.0, 78.0]])
core_ids = rng_bh.choice([0, 1, 2], size=240, p=[0.45, 0.35, 0.20])
pts_bh = cores[core_ids] + rng_bh.normal(0.0, 5.2, size=(240, 2))
masses_bh = rng_bh.uniform(0.5, 2.5, size=240)

exact_bh = divide_spatial.barnes_hut_quadtree_2d(pts_bh, masses_bh, theta=0.0, eps_soft=0.15)
fast_bh = divide_spatial.barnes_hut_quadtree_2d(pts_bh, masses_bh, theta=0.55, eps_soft=0.15)

rel_rms_err = float(np.linalg.norm(fast_bh["forces"] - exact_bh["forces"]) / np.linalg.norm(exact_bh["forces"]))
speedup_bh = exact_bh["exact_pair_evaluations"] / fast_bh["force_evaluations"]

print(f"N = 240 clustered bodies | Quadtree max depth = {fast_bh['max_depth']} | Occupied cells = {len(fast_bh['tree_boxes'])}")
print(f"theta = 0.00 (exact tree walk): {exact_bh['force_evaluations']:,d} kernel evals")
print(f"theta = 0.55 (multipole lump) : {fast_bh['force_evaluations']:,d} kernel evals ({speedup_bh:.2f}x fewer) | Rel RMS Force Err = {100*rel_rms_err:.3f}%")

# Also cross-check theta=0.0 against vectorized NumPy O(N^2) all-pairs matrix:
dx = pts_bh[None, :, 0] - pts_bh[:, None, 0]
dy = pts_bh[None, :, 1] - pts_bh[:, None, 1]
inv_r3 = (dx * dx + dy * dy + 0.15 ** 2) ** (-1.5)
np.fill_diagonal(inv_r3, 0.0)
f_vec_exact = np.column_stack([
    masses_bh * np.sum(inv_r3 * dx * masses_bh[None, :], axis=1),
    masses_bh * np.sum(inv_r3 * dy * masses_bh[None, :], axis=1),
])
assert np.allclose(exact_bh["forces"], f_vec_exact, rtol=1e-12)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
box_xs, box_ys = [], []
for bx, by, bsize in fast_bh["tree_boxes"]:
    box_xs.extend([bx, bx + bsize, bx + bsize, bx, bx, np.nan])
    box_ys.extend([by, by, by + bsize, by + bsize, by, np.nan])
ax1.plot(box_xs, box_ys, "-", color="#2166AC", lw=0.55, alpha=0.55, label="Quadtree cells")
ax1.scatter(pts_bh[:, 0], pts_bh[:, 1], s=14, c="#C0392B", zorder=4, label="Clustered bodies")
ax1.set_aspect("equal", adjustable="box")
ax1.set_xlabel("Position $x$")
ax1.set_ylabel("Position $y$")
ax1.set_title("Adaptive Barnes-Hut quadtree mesh")

f_mag_ex = np.linalg.norm(exact_bh["forces"], axis=1)
f_mag_ap = np.linalg.norm(fast_bh["forces"], axis=1)
ax2.loglog(f_mag_ex, f_mag_ap, "o", color="#2E8B57", ms=4.5, alpha=0.75, label=r"$\theta = 0.55$ vs exact $\theta = 0$")
ax2.loglog([f_mag_ex.min(), f_mag_ex.max()], [f_mag_ex.min(), f_mag_ex.max()], "k--", lw=1.4, label="1:1 exact parity")
ax2.set_xlabel(r"Exact force magnitude $\|\mathbf{F}_i\|$")
ax2.set_ylabel(r"Barnes-Hut force $\|\tilde{\mathbf{F}}_i\|$")
ax2.set_title(f"Force parity ({speedup_bh:.1f}x fewer kernel evals, {100*rel_rms_err:.2f}% err)")
ax2.legend(fontsize=8.2)
label_panels(fig)
plt.show()

assert rel_rms_err < 0.015 and speedup_bh > 4.0''',
        "post1_sec2_md": r'''- The quadtree adapts to the geometry: the empty regions between clusters are covered by a few large cells, each replaced by one monopole, while the dense cores are subdivided deeply. At $\theta = 0.55$ the tree walk needs 4.9 times fewer kernel evaluations than the exact walk, for an RMS force error of 0.41 %.

---

## 2. The Barnes–Hut Pareto Frontier & $\mathcal{O}(N \log N)$ Scaling

The opening angle $\theta \ge 0$ acts as a **continuous dial trading CPU work against approximation error**: $\theta = 0$ opens every internal node down to individual leaves (exact $\mathcal{O}(N^2)$), and larger $\theta$ gives cheaper, coarser estimates. We sweep $\theta$ and verify $\mathcal{O}(N \log N)$ scaling across $N \in [50, 800]$.''',
        "demo2_code": r'''heading("Demonstration 2: Opening-angle Pareto curve and O(N log N) evaluation scaling")
thetas = [0.15, 0.30, 0.45, 0.60, 0.80, 1.05]
speedups_th, rms_errs_th = [], []
for th in thetas:
    r_th = divide_spatial.barnes_hut_quadtree_2d(pts_bh, masses_bh, theta=th, eps_soft=0.15)
    err_t = float(np.linalg.norm(r_th["forces"] - exact_bh["forces"]) / np.linalg.norm(exact_bh["forces"]))
    sp_t = exact_bh["exact_pair_evaluations"] / r_th["force_evaluations"]
    speedups_th.append(sp_t)
    rms_errs_th.append(err_t)
    print(f"theta = {th:4.2f} -> evals = {r_th['force_evaluations']:6,d} ({sp_t:5.2f}x speedup) | Rel RMS Force Error = {100*err_t:6.3f}%")

n_scale_bh = np.array([50, 100, 200, 400, 800], dtype=float)
evals_bh_n, evals_exact_n = [], []
for n_s in n_scale_bh:
    p_s = rng_bh.uniform(0.0, 100.0, size=(int(n_s), 2))
    m_s = np.ones(int(n_s), dtype=float)
    out_s = divide_spatial.barnes_hut_quadtree_2d(p_s, m_s, theta=0.65, eps_soft=0.20)
    evals_bh_n.append(out_s["force_evaluations"])
    evals_exact_n.append(out_s["exact_pair_evaluations"])

fit_bh_n = invariants_complexity.fit_empirical_complexity(n_scale_bh, np.array(evals_bh_n, dtype=float))
print(f"\nBarnes-Hut (theta=0.65) empirical scaling: p = {fit_bh_n['exponent_p']:.3f} ({fit_bh_n['complexity_class']}) vs All-Pairs O(N^2)")
print(f"N = 800: {evals_exact_n[-1]:,} all-pairs vs {evals_bh_n[-1]:,} Barnes-Hut evaluations ({evals_exact_n[-1] / evals_bh_n[-1]:.1f}x fewer)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))
ax1.semilogy(speedups_th, np.array(rms_errs_th) * 100.0, "o-", color="#C0392B", lw=2.1)
for th, sp_v, er_v in zip(thetas, speedups_th, rms_errs_th):
    ax1.annotate(f"$\\theta={th:.2f}$", (sp_v, er_v * 100.0), xytext=(7, -9), textcoords="offset points", fontsize=7.8)
ax1.margins(x=0.12)
ax1.set_xlabel(r"Kernel evaluation speedup $N(N-1) / N_{\mathrm{BH}}$")
ax1.set_ylabel("Relative RMS force error [%]")
ax1.set_title("Force error against speed-up")

ax2.loglog(n_scale_bh, evals_exact_n, "o-", color="#C0392B", lw=2.1, label=r"Exact all-pairs $N(N-1)$")
ax2.loglog(n_scale_bh, evals_bh_n, "s--", color="#2166AC", lw=2.1, label=f"Barnes-Hut $\\theta=0.65$ (p={fit_bh_n['exponent_p']:.2f})")
ax2.set_xlabel("Particle count $N$")
ax2.set_ylabel("Force kernel evaluations")
ax2.set_title("Hierarchical grouping against all pairs")
ax2.legend(fontsize=8.2)
log_ticks(ax2, "x", [50, 100, 200, 400, 800])
label_panels(fig)
plt.show()

assert all(speedups_th[i] < speedups_th[i + 1] for i in range(len(speedups_th) - 1))
assert fit_bh_n["complexity_class"] == "O(N log N)" and fit_bh_n["exponent_p"] < 1.45''',
        "post2_sec3_md": r'''- At $N = 800$ and $\theta = 0.65$, Barnes–Hut needs $47{,}785$ kernel evaluations instead of $639{,}200$, 13.4 times fewer. The exponent fitted over $N = 50$ to $800$ is 1.40, which the doubling test classifies as $\mathcal{O}(N \log N)$; at these small $N$ the local slope is still well above 1, so it should not be extrapolated to very large systems.

---

## 3. Frequency Hierarchy: Cooley–Tukey Radix-2 FFT Convolution (`radix2_fft_convolve`)

Direct 1-D discrete linear convolution $(a * b)_n = \sum_{m} a_m b_{n-m}$ requires $N_a N_b \sim \mathcal{O}(N^2)$ multiply-adds. **Mental Move #14, Diagonalize Convolution in Frequency Space** uses two facts:
1. **Convolution Theorem:** Zero-padding $a$ and $b$ to $N_{\mathrm{fft}} = 2^{\lceil \log_2(N_a + N_b - 1) \rceil}$ turns Toeplitz convolution into **$N_{\mathrm{fft}}$ independent scalar multiplications** $\widehat{(a * b)}_k = \hat{a}_k \cdot \hat{b}_k$.
2. **Cooley–Tukey Even/Odd Butterfly Symmetry (1965):** Splitting $x$ into even indices $x_{2m}$ and odd indices $x_{2m+1}$ reuses the half-length DFTs across upper and lower halves via $\omega_N^{k + N/2} = -\omega_N^k$ ($\omega_N = e^{-2\pi i / N}$):

$$\hat{X}_k = E_k + \omega_N^k O_k, \qquad \hat{X}_{k + N/2} = E_k - \omega_N^k O_k \qquad \implies T(N) = 2\,T(N/2) + \mathcal{O}(N) = \mathcal{O}(N \log N) \tag{3.1}$$''',
        "demo3_code": r'''heading("Demonstration 3: Exact 1-D acoustic impulse-response convolution via Cooley-Tukey radix-2 FFT")
rng_fft = np.random.default_rng(1965)
n_sig_a, n_ir_b = 2048, 512
t_a = np.linspace(0.0, 2.0, n_sig_a)
dry_pulse = np.sin(2.0 * math.pi * 18.0 * t_a) * np.exp(-((t_a - 0.45) / 0.12) ** 2) + 0.65 * np.exp(-((t_a - 1.25) / 0.05) ** 2)

# Reverberant room / seismic waveguide impulse response h[n]:
t_b = np.arange(n_ir_b, dtype=float) / 1024.0
room_ir = np.exp(-6.5 * t_b) * (0.8 * np.cos(2.0 * math.pi * 42.0 * t_b) + 0.3 * rng_fft.normal(size=n_ir_b))

conv_fft = divide_spatial.radix2_fft_convolve(dry_pulse, room_ir)
conv_direct = np.convolve(dry_pulse, room_ir, mode="full")
max_conv_diff = float(np.max(np.abs(conv_fft - conv_direct)))

n_fft_pad = 1 << (n_sig_a + n_ir_b - 2).bit_length()
direct_macs = n_sig_a * n_ir_b
fft_ops_est = int(3 * 5 * n_fft_pad * math.log2(n_fft_pad))
print(f"Signal N_a = {n_sig_a}, Kernel N_b = {n_ir_b} -> Zero-padded radix-2 N_fft = {n_fft_pad}")
print(f"Max |radix2_fft_convolve - np.convolve| = {max_conv_diff:.2e}")
print(f"Direct MACs = {direct_macs:,d} vs ~3 Radix-2 FFTs = {fft_ops_est:,d} (~{direct_macs/fft_ops_est:.1f}x arithmetic gain, >1000x at N=10^6)")

assert conv_fft.size == n_sig_a + n_ir_b - 1
assert max_conv_diff < 1.0e-11''',
        "post3_sec4_md": r'''- `radix2_fft_convolve` agrees with `np.convolve` to $1.3 \times 10^{-15}$ because zero-padding to $N_{\mathrm{fft}} = 4096 \ge 2048 + 512 - 1 = 2559$ leaves a guard band of $1537$ samples, so the circular wrap-around never reaches the linear result. At this size the FFT route saves only a factor of 1.4 in arithmetic; the gain grows as $N / \log_2 N$.

---

## 4. A Weak Echo in Noise: FFT Matched-Filter Radar Echo Detection

In radar, sonar, medical ultrasound, and LIGO gravitational-wave astronomy, a known linear FM chirp $s[n]$ ($M = 512$ samples) is reflected by a target at an unknown delay, here $n_0 = 620$ samples, and returns with amplitude 1.15 under Gaussian noise of standard deviation $\sigma = 2.0$ (synthetic signal; the per-sample signal-to-noise ratio is about $-8\,\mathrm{dB}$, and the echo cannot be seen in the raw trace). Cross-correlating received trace $r[n]$ with time-reversed template $h[n] = s[M - 1 - n]$ via `radix2_fft_convolve` adds the $M$ samples of the echo coherently into one correlation peak.''',
        "demo4_code": r'''heading("Demonstration 4: Radar chirp matched-filter peak extraction at negative SNR (-8 dB)")
rng_mf = np.random.default_rng(2020)
m_chirp = 512
tau_c = np.linspace(0.0, 1.0, m_chirp)
# Unit-amplitude linear FM chirp sweeping from f0=6 cycles to f1=54 cycles:
chirp_template = np.sin(2.0 * math.pi * (6.0 * tau_c + 24.0 * (tau_c ** 2)))

n_rx = 2048
true_lag = 620
clean_echo = np.zeros(n_rx, dtype=float)
clean_echo[true_lag : true_lag + m_chirp] = 1.15 * chirp_template
heavy_noise = rng_mf.normal(0.0, 2.00, size=n_rx)
rx_noisy = clean_echo + heavy_noise

# Matched filter via FFT linear convolution with time-reversed template:
corr_full = divide_spatial.radix2_fft_convolve(rx_noisy, chirp_template[::-1])
# Alignment offset: peak of conv(rx, s[::-1]) occurs at index true_lag + (m_chirp - 1):
valid_lags = np.arange(n_rx - m_chirp + 1)
corr_aligned = corr_full[m_chirp - 1 : m_chirp - 1 + valid_lags.size]
detected_lag = int(np.argmax(corr_aligned))
peak_zscore = float((corr_aligned[detected_lag] - np.mean(corr_aligned)) / np.std(corr_aligned))

print(f"True echo arrival lag = {true_lag} | FFT Matched-Filter detected lag = {detected_lag} | Peak Z-score = {peak_zscore:.2f} sigma")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))
ax1.plot(rx_noisy, color="#6B7280", lw=0.7, alpha=0.8, label=r"Noisy receiver $r[n]$ ($\sigma=2.0$)")
ax1.plot(clean_echo, color="#C0392B", lw=1.3, label="Hidden true echo (amp 1.15)")
ax1.set_xlabel("Sample index $n$")
ax1.set_ylabel("Receiver voltage [V]")
ax1.set_title("Time domain: echo hidden in noise")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.0)

ax2.plot(valid_lags, corr_aligned, color="#2166AC", lw=1.1, label="FFT matched-filter output")
ax2.axvline(detected_lag, color="#C0392B", ls="--", lw=1.6, label=f"Detected lag = {detected_lag} ({peak_zscore:.1f}$\\sigma$)")
ax2.set_xlabel("Candidate delay lag $n_0$ [samples]")
ax2.set_ylabel("Cross-correlation amplitude")
ax2.set_title("Matched-filter output")
ax2.legend(fontsize=8.0)
label_panels(fig)
plt.show()

assert detected_lag == true_lag
assert peak_zscore > 6.0''',
        "post4_inside_md": r'''## Inside the algorithm

We inspect `divide_spatial._fft_radix2` and `divide_spatial.barnes_hut_quadtree_2d`, and implement an **In-Place Iterative Bit-Reversal Cooley–Tukey FFT** (`iterative_bitrev_fft`) that eliminates all recursive array allocations by permuting input indices via bit-reversal first and sweeping $\log_2 N$ contiguous butterfly stages.''',
        "inside_code": r'''heading("Inside the algorithm: Recursive against iterative bit-reversal Cooley-Tukey radix-2 FFT")
print(show_source(divide_spatial._fft_radix2))
print(show_source(divide_spatial.barnes_hut_quadtree_2d))

def iterative_bitrev_fft(x: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Non-recursive in-place radix-2 Cooley-Tukey FFT using bit-reversed permutation + log2(N) butterfly stages."""
    arr = np.asarray(x, dtype=np.complex128).ravel()
    n = arr.size
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("Length N must be a positive power of two.")
    bits = n.bit_length() - 1

    # 1. Bit-reversal index permutation in vectorized NumPy:
    indices = np.arange(n, dtype=np.int64)
    rev_idx = np.zeros(n, dtype=np.int64)
    for b_i in range(bits):
        rev_idx = (rev_idx << 1) | ((indices >> b_i) & 1)
    buf = arr[rev_idx].copy()

    # 2. Bottom-up butterfly stages m = 2, 4, 8, ..., N:
    sign = +2.0j if inverse else -2.0j
    m = 2
    while m <= n:
        half = m // 2
        w_m = np.exp((sign * math.pi / m) * np.arange(half, dtype=float))
        for k0 in range(0, n, m):
            u = buf[k0 : k0 + half].copy()
            t = w_m * buf[k0 + half : k0 + m]
            buf[k0 : k0 + half] = u + t
            buf[k0 + half : k0 + m] = u - t
        m *= 2

    return (buf / float(n)) if inverse else buf

rng_it = np.random.default_rng(512)
sig_c = rng_it.normal(size=512) + 1.0j * rng_it.normal(size=512)
fft_rec = divide_spatial._fft_radix2(sig_c, inverse=False)
fft_itr = iterative_bitrev_fft(sig_c, inverse=False)
fft_np = np.fft.fft(sig_c)
roundtrip_sig = iterative_bitrev_fft(fft_itr, inverse=True)

print(f"Max |iterative_fft - _fft_radix2| : {np.max(np.abs(fft_itr - fft_rec)):.2e}")
print(f"Max |iterative_fft - np.fft.fft|  : {np.max(np.abs(fft_itr - fft_np)):.2e}")
print(f"Max |IFFT(FFT(x)) - x| roundtrip  : {np.max(np.abs(roundtrip_sig - sig_c)):.2e}")

assert np.allclose(fft_itr, fft_rec, atol=1.0e-12)
assert np.allclose(fft_itr, fft_np, atol=1.0e-12)
assert np.allclose(roundtrip_sig, sig_c, atol=1.0e-13)''',
        "check_code": r'''heading("Self-check for the exercises")
assert rel_rms_err < 0.015 and speedup_bh > 4.0
assert max_conv_diff < 1.0e-11 and detected_lag == true_lag
assert np.allclose(fft_itr, fft_rec, atol=1.0e-12)
print("All checks passed.")''',
        "ex1_problem": r'''Verify Discrete Parseval's Energy Theorem $\sum |x_n|^2 = \frac{1}{N}\sum |\hat{X}_k|^2$ using `divide_spatial._fft_radix2` across 20 random complex signals ($N = 512$), and verify the exact modulo-$N$ folding relation between circular FFT product and `divide_spatial.radix2_fft_convolve`.''',
        "ex1_code": r'''heading("Exercise 1: Parseval energy conservation and modulo-N circular convolution folding")
rng_p1 = np.random.default_rng(91)
max_parseval_rel_err = 0.0
for _ in range(20):
    x_sig = rng_p1.normal(size=512) + 1.0j * rng_p1.normal(size=512)
    X_freq = divide_spatial._fft_radix2(x_sig, inverse=False)
    e_time = float(np.sum(np.abs(x_sig) ** 2))
    e_freq = float(np.sum(np.abs(X_freq) ** 2)) / 512.0
    max_parseval_rel_err = max(max_parseval_rel_err, abs(e_time - e_freq) / e_time)

# Verify exact identity: N-point circular convolution == length-(2N-1) linear convolution folded modulo N
n_circ = 256
sig_a = rng_p1.normal(size=n_circ)
sig_b = rng_p1.normal(size=n_circ)
fa = divide_spatial._fft_radix2(sig_a.astype(np.complex128), inverse=False)
fb = divide_spatial._fft_radix2(sig_b.astype(np.complex128), inverse=False)
circ_conv = np.real(divide_spatial._fft_radix2(fa * fb, inverse=True)) / n_circ

lin_conv = divide_spatial.radix2_fft_convolve(sig_a, sig_b)  # Length 2*N - 1 = 511
folded_lin = lin_conv[:n_circ].copy()
folded_lin[: n_circ - 1] += lin_conv[n_circ:]
fold_diff = float(np.max(np.abs(circ_conv - folded_lin)))

print(f"Max Parseval energy relative error across 20 complex signals : {max_parseval_rel_err:.2e}")
print(f"Max |Circular FFT(N) - Modulo-N Folded Linear Convolution|   : {fold_diff:.2e}")

assert max_parseval_rel_err < 1.0e-14
assert fold_diff < 1.0e-12''',
        "ex1_explain": r'''**Explanation.** Up to normalization $1/\sqrt{N}$, the DFT matrix $\mathbf{F}_{k,n} = e^{-2\pi i k n / N}/\sqrt{N}$ is **unitary** ($\mathbf{F}^*\mathbf{F} = \mathbf{I}$), preserving inner products and total physical wave energy. Without zero-padding, sampling frequency domain at $\omega_k = 2\pi k / N$ enforces periodic boundary conditions $x_{n + N} \equiv x_n$, folding index $n \ge N$ of the linear convolution directly onto $n - N$.''',
        "ex2_problem": r'''Quantify (a) non-causal wrap-around pre-echo energy at $n < 90$ when an impulse at $n_0 = 980$ ($N = 1024$) is convolved with a $128$-tap exponential filter *without* zero-padding, and (b) net system force drift $\left\|\sum_i \mathbf{F}_i\right\|$ (Newton's 3rd Law violation) in `barnes_hut_quadtree_2d` at $\theta = 1.2$ vs. $\theta = 0.0$.''',
        "ex2_code": r'''heading("Exercise 2: Audit of unpadded FFT causal wrap-around and Barnes-Hut momentum drift")
# (a) Causal shock at n0 = 980 in N = 1024 convolved with 128-tap filter WITHOUT zero-padding:
n_buf = 1024
x_causal = np.zeros(n_buf, dtype=float)
x_causal[980] = 10.0  # Zero signal everywhere before n = 980
h_filt = np.zeros(n_buf, dtype=float)
h_filt[:128] = np.exp(-np.arange(128) / 28.0)

fx = divide_spatial._fft_radix2(x_causal.astype(np.complex128))
fh = divide_spatial._fft_radix2(h_filt.astype(np.complex128))
y_unpadded = np.real(divide_spatial._fft_radix2(fx * fh, inverse=True)) / n_buf
y_linear = divide_spatial.radix2_fft_convolve(x_causal, h_filt[:128])[:n_buf]

ghost_preecho_energy = float(np.sum(y_unpadded[:90] ** 2))
true_early_energy = float(np.sum(y_linear[:90] ** 2))
print("(a) Causal output energy on n in [0..89] (before shock at n=980):")
print(f"    True zero-padded linear conv = {true_early_energy:.2e} | Unpadded circular FFT = {ghost_preecho_energy:.2f} <-- wrap-around before the impulse")

# (b) Net internal force sum_i F_i (Newton's 3rd law requires sum_i F_i == [0, 0] in isolated N-body system):
rng_m = np.random.default_rng(71)
pts_asym = np.vstack([rng_m.normal([0.0, 0.0], 1.2, size=(90, 2)), rng_m.normal([14.0, 5.0], 4.8, size=(30, 2))])
m_asym = rng_m.uniform(0.5, 3.0, size=120)

bh_th0 = divide_spatial.barnes_hut_quadtree_2d(pts_asym, m_asym, theta=0.0, eps_soft=0.10)
bh_th12 = divide_spatial.barnes_hut_quadtree_2d(pts_asym, m_asym, theta=1.2, eps_soft=0.10)
net_f_exact = float(np.linalg.norm(np.sum(bh_th0["forces"], axis=0)))
net_f_th12 = float(np.linalg.norm(np.sum(bh_th12["forces"], axis=0)))
char_f = float(np.mean(np.linalg.norm(bh_th0["forces"], axis=1)))

print("\n(b) Net system momentum-drift force ||sum F_i||:")
print(f"    Exact theta = 0.0 : {net_f_exact:.2e} | Aggressive theta = 1.2 : {net_f_th12:.4f} ({100*net_f_th12/char_f:.2f}% of mean particle force)")

assert true_early_energy < 1.0e-26 and ghost_preecho_energy > 50.0
assert net_f_exact < 1.0e-12 and net_f_th12 > 1.0e-2''',
        "ex2_explain": r'''**Explanation.** Because $980 + 127 = 1107 > 1024$, output samples $1024 \dots 1107$ wrap modulo $1024$ onto $n = 0 \dots 83$, so the circular result shows signal before the impulse arrives. In Barnes–Hut, particle $i$ in a tight cluster may lump a wide cell $B$ ($s_B / d < \theta$), while particles $j \in B$ open $i$'s parent cell differently, breaking pairwise antisymmetry $\mathbf{F}_{ij} = -\mathbf{F}_{ji}$ so the centre of mass of an isolated system drifts unless symmetric cell–cell interactions (Fast Multipole Method) are used.''',
        "ex3_problem": r'''Implement `quadtree_range_count(coords, rect_queries)` building a 2-D Quadtree with exact subtree counts `node.count` and answering each rectangle `(xmin, ymin, xmax, ymax)` by pruning disjoint quadrants (`0`) and short-circuiting wholly contained quadrants (`+node.count`). Verify $100\%$ exact counts against brute force across 80 random rectangles on $N = 2{,}000$ clustered points while achieving $>10\times$ reduction in point/node inspections.''',
        "ex3_code": r'''heading("Exercise 3: Implement it yourself — sublinear 2-D quadtree orthogonal range counting")
class _CountQuadNode:
    __slots__ = ("xmin", "ymin", "xmax", "ymax", "count", "pt_idx", "children", "depth")

    def __init__(self, xmin: float, ymin: float, xmax: float, ymax: float, depth: int) -> None:
        self.xmin = xmin
        self.ymin = ymin
        self.xmax = xmax
        self.ymax = ymax
        self.count = 0
        self.pt_idx = -1
        self.children: list[_CountQuadNode | None] | None = None
        self.depth = depth

def quadtree_range_count(coords: np.ndarray, rect_queries: list[tuple[float, float, float, float]]) -> dict:
    """Build 2-D count-annotated Quadtree and evaluate exact orthogonal box counts via containment + disjoint pruning."""
    pts = np.asarray(coords, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
        raise ValueError("coords must be non-empty of shape (N, 2).")
    n = pts.shape[0]
    x0, y0 = np.min(pts, axis=0) - 1.0e-6
    x1, y1 = np.max(pts, axis=0) + 1.0e-6
    root = _CountQuadNode(float(x0), float(y0), float(x1), float(y1), depth=0)

    def _spawn(nd: _CountQuadNode, q: int) -> _CountQuadNode:
        mx, my = 0.5 * (nd.xmin + nd.xmax), 0.5 * (nd.ymin + nd.ymax)
        xa, xb = (mx, nd.xmax) if (q & 1) else (nd.xmin, mx)
        ya, yb = (my, nd.ymax) if (q & 2) else (nd.ymin, my)
        return _CountQuadNode(xa, ya, xb, yb, nd.depth + 1)

    def _which_q(nd: _CountQuadNode, px: float, py: float) -> int:
        mx, my = 0.5 * (nd.xmin + nd.xmax), 0.5 * (nd.ymin + nd.ymax)
        return (1 if px >= mx else 0) + (2 if py >= my else 0)

    def _insert(nd: _CountQuadNode, idx: int) -> None:
        if nd.count == 0 and nd.children is None:
            nd.count = 1
            nd.pt_idx = idx
            return
        if nd.children is None and nd.depth < 36:
            old_i = nd.pt_idx
            nd.pt_idx = -1
            nd.children = [None, None, None, None]
            q_old = _which_q(nd, float(pts[old_i, 0]), float(pts[old_i, 1]))
            nd.children[q_old] = _spawn(nd, q_old)
            _insert(nd.children[q_old], old_i)  # type: ignore[arg-type]
        nd.count += 1
        if nd.children is not None:
            q_new = _which_q(nd, float(pts[idx, 0]), float(pts[idx, 1]))
            if nd.children[q_new] is None:
                nd.children[q_new] = _spawn(nd, q_new)
            _insert(nd.children[q_new], idx)  # type: ignore[arg-type]

    for i in range(n):
        _insert(root, i)

    counts = np.zeros(len(rect_queries), dtype=int)
    visited_nodes = 0

    def _query(nd: _CountQuadNode | None, qx0: float, qy0: float, qx1: float, qy1: float) -> int:
        nonlocal visited_nodes
        if nd is None or nd.count == 0:
            return 0
        visited_nodes += 1
        # Invariant 1 (Disjoint Prune): zero overlap -> 0 points
        if nd.xmax < qx0 or nd.xmin > qx1 or nd.ymax < qy0 or nd.ymin > qy1:
            return 0
        # Invariant 2 (Wholly Contained Short-Circuit): return entire subtree count in O(1)
        if qx0 <= nd.xmin and nd.xmax <= qx1 and qy0 <= nd.ymin and nd.ymax <= qy1:
            return nd.count
        # Leaf node partially overlapping query rectangle:
        if nd.children is None:
            px, py = float(pts[nd.pt_idx, 0]), float(pts[nd.pt_idx, 1])
            return 1 if (qx0 <= px <= qx1 and qy0 <= py <= qy1) else 0
        tot = 0
        for ch in nd.children:
            tot += _query(ch, qx0, qy0, qx1, qy1)
        return tot

    for q_idx, (qx0, qy0, qx1, qy1) in enumerate(rect_queries):
        counts[q_idx] = _query(root, qx0, qy0, qx1, qy1)

    brute_checks = n * len(rect_queries)
    return {
        "counts": counts,
        "visited_nodes": visited_nodes,
        "brute_point_checks": brute_checks,
        "pruning_speedup": brute_checks / max(1, visited_nodes),
    }

rng_qt = np.random.default_rng(2025)
centers_qt = np.array([[15.0, 20.0], [80.0, 25.0], [35.0, 80.0], [75.0, 75.0]])
pts_2000 = centers_qt[rng_qt.integers(0, 4, size=2000)] + rng_qt.normal(0.0, 8.5, size=(2000, 2))

rects_80 = []
oracle_counts = np.zeros(80, dtype=int)
for r_i in range(80):
    xs = sorted(rng_qt.uniform(-5.0, 105.0, size=2).tolist())
    ys = sorted(rng_qt.uniform(-5.0, 105.0, size=2).tolist())
    rects_80.append((xs[0], ys[0], xs[1], ys[1]))
    inside_mask = (pts_2000[:, 0] >= xs[0]) & (pts_2000[:, 0] <= xs[1]) & (pts_2000[:, 1] >= ys[0]) & (pts_2000[:, 1] <= ys[1])
    oracle_counts[r_i] = int(np.sum(inside_mask))

qt_out = quadtree_range_count(pts_2000, rects_80)
print(f"80 range queries on N = 2,000 points -> Exact match: {np.array_equal(qt_out['counts'], oracle_counts)}")
print(f"Brute-force point checks = {qt_out['brute_point_checks']:,d} vs Quadtree node visits = {qt_out['visited_nodes']:,d} ({qt_out['pruning_speedup']:.1f}x speedup)")

assert np.array_equal(qt_out["counts"], oracle_counts)
assert qt_out["pruning_speedup"] > 10.0''',
        "ex3_takeaway": r'''**Summary.** Small query boxes are answered by pruning disjoint quadrants near the root, and large boxes by accepting whole interior subtrees in $\mathcal{O}(1)$ through `node.count`. Only cells that straddle the edge of the query rectangle are opened further, so the work scales with the perimeter of the box rather than its area; here 12,508 node visits replace 160,000 point checks.''',
    },
]
