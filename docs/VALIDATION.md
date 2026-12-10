# Validation of beam

Each check below can be re-run: `make test` runs the test suites, and `checks/` holds the longer
comparisons.

## 1. Against an independent triangle-by-triangle estimator

`beam.direct` finds every closed triangle $\mathbf k_1+\mathbf k_2+\mathbf k_3=0$ among the ring modes
explicitly and sums $\mathrm{Re}\,\Delta\Delta\Delta$ per (ring, plane) cell, with no FFT. It applies the
representative triangle, $Y_\ell^m$ weights and bins with its own NumPy/SciPy code
(`checks/check_direct_vs_fft.py`, f64):

| grid | representative | triangles | $N_{\rm tri}$ per bin | numerator, denominator | $B_\ell^m$ (well-conditioned) |
|---|---|---|---|---|---|
| 16³ | rms triangle | 0.21 M | identical | ≤ 2e-15 | ≤ 1.5e-12 |
| 24³ | rms triangle | 2.2 M | identical | ≤ 2e-15 | ≤ 2.5e-13 |
| 24³ | ring mid-radius | 1.8 M | identical | ≤ 7e-15 | ≤ 2.2e-13 |
| 24×24×30 (non-cubic) | rms triangle | 3.4 M | identical | ≤ 5e-15 | ≤ 1.8e-13 |
| 32³ | rms triangle | 12.3 M | identical | ≤ 1e-15 | ≤ 7.9e-12 |

Differences are relative to max $|B_0^0|$. The only elements that differ are those with zero true
angular support (relative support ≤ 1e-30), which beam reports as NaN.

## 2. Precision, execution modes and thread count

All five modes, the bounded plane-window and SSD-staging paths (forced with small pool budgets,
4–11 plane blocks per level), cubic and non-cubic boxes:

* f64: identical to round-off between modes and between thread counts (≤ 3e-15).
* f32 against f64: ≈ 3e-7 of max $|B|$.
* bfp16 (opt-in, lossy) against f64: ≈ 1e-5 of max $|B|$.

## 3. Binned theory and binning weights

* The `"exact"` cell average, computed with FFTs, equals an explicit model evaluation on every
  closed triangle of every cell to ≤ 6e-13 (`checks/check_weights.py`, `tests/test_extensions.py`).
* The continuum multipoles $[B]_{\rm c}$ converge to 2e-13. Without RSD they reproduce the analytic
  monopole exactly, and the higher multipoles vanish.
* The weights are independent of $f_{\rm NL}$ and $A$ to 5e-12.

## 4. Reproduction of Gill & Bharadwaj (2025)

Set-up of the paper's Sec. IV: $N_g=384$, $L=215$ Mpc, $P(k)=k^{-2}$, $f_{\rm NG}=0.5$, $\beta_1=1$,
50 realisations, $k_1=2.1\,{\rm Mpc}^{-1}$, ring width 1 doubling every 10 rings, 11×11 / 8×8 / 6×6
$(\mu,t)$ bins for $\ell$ = 0, 2 / 4 / 6. Notebook: `examples/paper_validation.ipynb`. The 50 runs
took 45 min on 4 threads.

![l = 0, 2](figures/paper_fig4_l0_l2.png)

Every multipole follows the binned theory in shape. With 50 realisations the error of the mean of
$B_0^0$ is about 0.5 %, and the measurement lies a uniform **4.5 %** above the leading-order model in
every multipole. That excess is the $O(f_{\rm NG}^3)$ bispectrum of the test field
($f_{\rm NG}\sigma_G=0.29$), which the model leaves out.

Measuring the same Gaussian seeds with $\pm f_{\rm NG}$ and $\pm f_{\rm NG}/2$ separates the orders
(`checks/check_fnl_order.py`, notebook §10):

| | $B_0^0$ | $B_2^0$ | $B_2^2$ | $B_4^0$ |
|---|---|---|---|---|
| measured / $[B]_{\rm exact}$ | 1.045 | 1.038 | 1.058 | 1.028 |
| cubic term | +0.045 | +0.044 | +0.056 | +0.048 |
| tree level / $[B]_{\rm exact}$ | **1.0005** | 0.994 | 1.007 | 0.978 |

The tree-level part agrees with the theory to the noise. The paper's $\Delta$ maps look calmer,
probably because their $\sigma$ is the rms of a single realisation, √50 times larger than the error of
the mean used here (`SIGMA` option in the notebook).

## 5. Binning effects at the paper set-up

Median [5 %, 95 %] over the $(\mu,t)$ bins at $k_1=2.1\,{\rm Mpc}^{-1}$ (1 = no correction):

| weight | $B_0^0$ | $B_2^0$ | $B_2^2$ | $B_4^0$ |
|---|---|---|---|---|
| $W_{\rm cell}$, rms triangle | 0.997 [0.996, 0.998] | 0.999 [0.997, 1.001] | 1.000 [0.990, 1.005] | 0.997 [0.993, 1.004] |
| $W_{\rm cell}$, ring mid-radius | 0.992 [0.984, 0.995] | 0.994 [0.985, 0.996] | 0.998 [0.943, 1.039] | 0.999 [0.949, 1.011] |
| $W_{\rm disc}=[B]_{\rm c}/[B]_{\rm d}$ | 0.983 [0.884, 1.012] | 1.061 [0.819, 1.271] | 0.982 [−0.25, 1.49] | 0.602 [0.173, 0.879] |

Cell by cell (explicit triangle search on a 32³ grid), the representative triangle misses the cell
average by a median 13 % with ring mid-radii, and by 3 % with the rms triangle:

![cell weights](figures/cell_weights_demo.png)

## 6. N-body tools

`tests/test_extensions.py` checks the following:
- mass conservation of all four assignment schemes;
- a uniform lattice painted to exactly zero;
- the redshift-space shift and its periodic wrap;
- a flat $1/\bar n$ spectrum of Poisson randoms after compensation and interlacing (within 2 %);
- an end-to-end catalogue → $B_\ell^m$ run.

![N-body example](figures/nbody_example.png)
