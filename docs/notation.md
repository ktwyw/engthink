# Notation and conventions

## Conventions

- **Lectures** are numbered from 0 to 17. Equations are numbered within a lecture by section,
  (1.1), (1.2), …, figures by lecture, Figure 6.1, Figure 6.2, and figures of the solutions by
  Figure S6.1, S6.2.
- **Indices in code** start at 0, as in Python; in the text, sequences are indexed from 0 or 1 as
  stated in each lecture.
- **Costs** are counted as elementary operations of the implementations (comparisons, additions,
  kernel evaluations, expanded cells), not timed, so that the counts are reproducible.
- **Logarithms.** $\log_2$ is used for information in bits and for doubling ratios; $\ln$ is the
  natural logarithm.
- **Mental Moves** are numbered 1 to 24, as in the [playbook](playbook.md).
- **Synthetic data** are labelled synthetic and generated in the notebooks from stated laws;
  **assumed parameters** are labelled as assumed.

## Symbols

| Symbol | Meaning | Lectures |
|---|---|---|
| $\varepsilon_{\mathrm{mach}}$ | machine epsilon of `float64`, $2^{-52}$ | 0 |
| $\mathrm{ulp}(x)$ | unit in the last place: spacing of `float64` numbers at $x$ | 0 |
| $\kappa$ | condition number of a computation | 0 |
| $\mathbf{D}$, $\boldsymbol{\pi}$ | dimensional matrix and a vector of exponents with $\mathbf{D}\boldsymbol{\pi} = \mathbf{0}$ | 1 |
| $\Pi_k$ | dimensionless groups | 1, 17 |
| $I(s)$, $V(s)$ | loop invariant and variant (a non-negative integer that decreases) | 2 |
| $C(N)$, $p$ | cost of a computation of size $N$ and its fitted exponent | 3–5, 14 |
| $T(N) = a\,T(N/b) + c N^d$ | recurrence of a divide-and-conquer algorithm | 4 |
| $\theta$ | opening angle of the Barnes–Hut tree | 5 |
| $V_t(s)$, $a^*(t, s)$ | value function and optimal action of a dynamic program | 6, 7 |
| $\eta$, $\gamma$ | one-way storage efficiency; discount factor | 7 |
| $g(u)$, $h(u)$, $f(u)$ | cost so far, heuristic and their sum in A* | 9 |
| $w$ | weight of the heuristic in weighted A* | 9 |
| $\mathrm{ES}$, $\mathrm{EF}$, $\mathrm{LS}$, $\mathrm{LF}$ | earliest and latest start and finish times | 11 |
| $H(p)$, $H(X \mid Y)$, $I(X; Y)$ | entropy, conditional entropy and mutual information, in bits | 12 |
| $D_{\mathrm{KL}}(p \,\|\, q)$ | Kullback–Leibler divergence, in bits | 12 |
| $m$, $n$, $k$ | bits, inserted items and hash functions of a Bloom filter | 13 |
| $d$, $w$ | rows and width of a count–min sketch | 13 |
| $p$, $p_c$, $L$ | occupation probability, percolation threshold and lattice size | 14 |
| $P_{\mathrm{span}}$, $P_\infty$ | spanning probability and fraction of sites in the largest cluster | 14 |
| $\rho$, $J$, $v_{\max}$, $p_{\mathrm{slow}}$ | density, flow, maximum speed and dawdling probability of the traffic model | 15 |
| $\eta$, $\Phi$ | angular noise and polarization of the Vicsek model | 15 |
| $T$ | temperature of simulated annealing | 16 |
