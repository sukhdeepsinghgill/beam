# Using beam

Contents: [what is measured](#1-what-is-measured) · [input fields](#2-input-fields) ·
[Setup: rings and bins](#3-setup-rings-planes-and-bins) · [running](#4-running-the-estimator) ·
[modes and memory](#5-execution-modes-and-memory) · [precision](#6-precision) ·
[results](#7-results) · [theory](#8-binned-theory) · [binning weights](#9-binning-weights) ·
[direct estimator](#10-the-direct-estimator) · [tips](#11-practical-tips) · [troubleshooting](#12-troubleshooting)

## 1. What is measured

For a triangle $\mathbf k_1+\mathbf k_2+\mathbf k_3=0$ with $k_1\ge k_2\ge k_3$, beam uses
size $k_1$, shape $\mu=-\hat k_1\cdot\hat k_2$ and $t=k_2/k_1$ ($0.5\le\mu,t\le1$, $2\mu t\ge1$), and
orientation $\hat p$ relative to the line of sight $\hat z$. The multipoles are

$$\hat B_\ell^m(k_1,\mu,t)=\sqrt{\tfrac{2\ell+1}{4\pi}}\;
\frac{\sum \mathrm{Re}\,Y_\ell^m(\hat p)\,\hat B(\hat p,k_1,\mu,t)\,N_{\rm tri}}{\sum |Y_\ell^m(\hat p)|^2 N_{\rm tri}} ,$$

summed over all (ring, plane) **cells** falling in a $(k_1,\mu,t)$ bin (paper Eq. 15). A cell is three
annular rings $r_1,r_2,r_3$ on three planes $n_1,n_2,n_3$ ($k_{\parallel1}+k_{\parallel2}+k_{\parallel3}=0$).
Every closed triangle of a cell is included through 2-D FFTs on reduced $M\times M$ grids; this is
exact, not an approximation. Each cell is then placed at one **representative triangle**, which
fixes its $k_1,\mu,t,\hat p$. Only even $\ell$ are measured (odd $\ell$ vanish for a plane-parallel
line of sight).

Assumptions: periodic box, fixed plane-parallel line of sight along the third axis. beam does
**not** do survey windows, wide-angle effects or shot-noise subtraction (see [NBODY.md](NBODY.md)).

## 2. Input fields

`bispectrum_multipoles(field, setup, ...)` accepts

* a 3-D NumPy array (pass `Lbox=`), float32 or float64;
* a `.npy` file (memory-mapped; pass `Lbox=`);
* a `.brb` file written by `beam.write_field(path, data, Lbox, **meta)` (box size and metadata in
  the header; read back with `beam.read_field`);
* a `.blmcoef` file of extracted ring coefficients (see §11).

The field should be a **density contrast** $\delta=n/\bar n-1$ in **redshift space**, with the line of
sight along axis 2 (z). Grids may be non-cubic in the line-of-sight direction: $N_1=N_2$ and $L_1=L_2$
are required, while $N_3, L_3$ may differ.

Test fields with an analytic bispectrum:

```python
beam.generate_field("f.brb", N=384, Lbox=215.0, n=-2.0, A=1.0, fnl=0.5, beta=1.0, seed=1)
```

This makes a Gaussian $\delta_G$ with $P(k)=Ak^n$ ($k$ in inverse box units), then
$\delta=\delta_G+f_{\rm NL}(\delta_G^2-\langle\delta_G^2\rangle)$ and linear RSD
$\Delta^s=(1+\beta\mu_k^2)\Delta$ (paper Eqs. 19–21). `beam.power_spectrum(field, Lbox=...)`
measures $P_0,P_2,P_4$.

## 3. Setup: rings, planes and bins

```python
st = beam.Setup(N, Lbox, rings, k_min=0, k_max=None, nk=20, k_spacing="linear", k_edges=None,
                 nmu=10, nt=10, mu_edges=None, t_edges=None, lmax=6, units="grid",
                 representative="triangle_rms", level_ratio=1.10, nthreads=None)
```

* **Units.** With `units="grid"` (default) ring edges and $k$ limits are in units of
  $k_f=2\pi/L_1$. With `units="physical"` they are in inverse box units. Results (`res.k1`,
  `res.k_edges`) are always physical.
* **Rings** `(lo, hi)`: two arrays of perpendicular-$k$ edges. Helpers:
  * `rings_doubling(k_max, per_block=10, first_width=1)`: the paper's scheme (width 1, doubling
    every 10 rings, $N_r\sim\log N_g$).
  * `rings_linear(k_max, n)`.
  * `rings_log(k_max, n, k_start)`.
  * `rings_hybrid(k_max, n, min_width)`: geometric growth from `min_width`; warns when it cannot
    honour `min_width`.

  Rings below 1 grid unit add cost without adding modes.
* **$k_1$ range.** `k_max` defaults to $N/3$; above $N/3$ aliasing enters, and the estimator
  warns at the line-of-sight Nyquist. A narrow `k_edges` window (e.g. one $k_1$ bin, as in the paper)
  makes a run far cheaper: only cells with $k_1$ inside are processed.
* **Shape bins.** `nmu`, `nt` equal bins on [0.5, 1] by default, or explicit `mu_edges` / `t_edges`.
  Bins whose centres are 0.5…1 (so $t=1$ and $\mu=1$ sit at bin centres, as in the paper's figures):
  `e = np.linspace(0.5 - h/2, 1 + h/2, n + 1)` with `h = 0.5/(n - 1)`.
* **lmax** even, ≤ 16; `lmax=6` gives 16 multipoles.
* **representative**: the triangle that stands for a cell.
  * `"triangle_rms"` (default): rms $|k_\perp|$ over the cell's closed in-plane triangles. It is
    closer to the cell average.
  * `"midpoint"`: ring mid-radii, as in the original paper and code. Cells whose mid-radii cannot
    close a triangle are dropped.

  §9 quantifies the difference.
* `level_ratio` only trades the number of FFT grid sizes against padding; results are identical.

`st.summary()` prints rings, cells and memory. `st.save("geom.npz")` / `beam.Setup.load(...)` store
the geometry together with the cached bin denominators. The geometry is computed by the first run
and reused by every later run on the same `Setup`.

## 4. Running the estimator

```python
res = beam.bispectrum_multipoles(field, st, Lbox=None, precision="f32", nthreads=None,
                                  mode="auto", ram_budget_gb=None, pool_budget_gb=None,
                                  compression="auto", cache_dir=None, progress=False,
                                  return_timing=False)
```

`nthreads` defaults to all cores (OpenMP). On a shared machine set it explicitly, and you can also
lower the priority (`nice`). `progress=True` prints a progress bar. With `return_timing=True` the call
returns `(res, timing)`, where `timing` holds the FFT and kernel time, the cell count and a per-level
breakdown. `beam.estimate_work(st)` is a dry run that reports the number of cells and
pixel-triplets and the memory, without data.

Cost: the time is dominated by $\sum_{\rm cells}M^2$ (pixel-triplets). It scales as $N_g^4$ for the
full $k_1$ range and is much less for a narrow $k_1$ window. Indicative timings on 4 threads of a
desktop CPU: $N_g=128$ full range ≈ 3 s; $N_g=256$ full range ≈ 3–4 min; $N_g=384$ with one
$k_1$ bin around $N_g/5$ ≈ 20 s.

## 5. Execution modes and memory

All modes give the same numbers; they differ in how the transformed rings are held.

| `mode` | Behaviour | Use |
|---|---|---|
| `auto` | audits RAM/CPU/disk and picks a RAM mode; never compresses or uses disk by itself | default |
| `ram_fast` | full per-level pools in RAM when they fit, otherwise bounded plane windows with recomputation | workstations |
| `ultra_compact` | same arithmetic with smaller RAM windows (more recomputation) | little RAM |
| `low_ram_disk` | levels that fit stay in RAM; larger ones are transformed once to a scratch file in `cache_dir` and read back in windows | large grids with a fast local SSD |
| `cluster_max` | uses large RAM for full pools | big shared-memory nodes |

`ram_budget_gb` is a total-process ceiling in decimal GB, covering input, coefficients, pools,
buffers and outputs. It is clamped to the RAM actually available. `pool_budget_gb` further caps the
ring pools. `beam.plan_execution(st, field=..., mode=..., ram_budget_gb=...)` shows the plan before
running, and `beam.audit_system(st, verbose=True)` reports what the machine offers. MPI and GPUs are
not supported; parallelism is OpenMP within one node.

## 6. Precision

* `precision="f32"` (default): single-precision FFTs and kernels with double-precision accumulation.
  Relative difference from f64 ≈ 3e-7. Recommended.
* `precision="f64"`: about twice the memory and time; reference accuracy.
* `compression="bfp16"`: lossy block-int16 pools with half the pool memory; error ≈ 1e-5 of max|B|.
  It is never switched on automatically. Check it against f32 for your own use before relying on it.

## 7. Results

`BlmResult` (from a measurement or from theory):

| attribute / method | meaning |
|---|---|
| `blm` | `[nk, nmu, nt, nlm]`, NaN where empty or without angular support |
| `get(l, m)` | one multipole `[nk, nmu, nt]` |
| `ells`, `ms`, `index(l, m)` | ordering: $\ell=0,2,4,\dots$, $m=0..\ell$ |
| `k1`, `mu`, `t`, `ntri` | triangle-weighted bin means and triangle counts |
| `k_edges`, `mu_edges`, `t_edges`, `k_centers`, ... | binning |
| `num`, `den` | raw numerator and denominator of Eq. 15 |
| `relative_support` | den/(N_tri/4π): ≈ 1 when well sampled, ≪ 1 for weakly sampled high-$m$ elements |
| `blm_masked(min_support=1e-6)` | `blm` with weakly sampled elements set to NaN |
| `rebin(fk, fmu, ft)` | merge bins exactly (sums numerators and denominators) |
| `save(path)`, `BlmResult.load(path)`, `to_table(path)` | storage |
| `meta` | header, precision, mode, timing |

Averages over realisations: average `blm` (or average `num` with a common `den`; the two are
identical because `den` does not depend on the data). Use the spread across realisations for errors.

`beam.plotting` has quick plots: `plot_shape_plane`, `plot_shape_comparison`, `plot_vs_k` and
`plot_rings`.

## 8. Binned theory

```python
th = beam.theory_multipoles(st, fnl=0.5, n=-2.0, A=1.0, beta=1.0, cell_average="exact")
# or header="field.brb" to read fnl, n, A, beta from a generated field
```

The model is $B=2f_{\rm NL}[P_1P_2+P_2P_3+P_3P_1]\prod_i(1+\beta\mu_i^2)$ with $P=Ak^n$ (or `pk=`
any callable). It is pushed through the same cells, harmonics and bins as the data.

* `"representative"`: the model at each cell's representative triangle. This is the paper's
  $[\bar B]_{\rm d}$.
* `"exact"`: the model averaged over **every closed triangle** of every cell. This is the exact
  expectation value of the estimator (for this model).
* `"ring"`: ring-averaged model factors (approximate, cheap).

The model is leading order in $f_{\rm NL}$. The test field also carries an $O(f_{\rm NL}^3)$
bispectrum of relative size about $(f_{\rm NL}\sigma_G)^2$. With many realisations it is detected; in the
example notebook it is 4.5 % at $f_{\rm NL}\sigma_G=0.29$. Lower `fnl` for percent-level tests.

## 9. Binning weights

The estimator bins twice: within a cell (ring×plane), and from cells into $(k_1,\mu,t)$ bins.
`beam.weights.binning_weights(st, n, beta, cache_dir=...)` returns, for every bin and multipole:

* `B_exact`: the grid-by-grid average (all triangles of all cells, both binning steps).
* `B_rep`: the model at cell representatives (step 2 only; the paper's $[\bar B]_{\rm d}$).
* `B_c`: the continuum multipoles at the bin's mean $(k_1,\mu,t)$; the paper's $[\bar B]_{\rm c}$.
* `W_cell = B_rep/B_exact`, `W_disc = B_c/B_rep` (the inverse of the paper's discreteness weight
  $w$), `W_tot = B_c/B_exact`, and additive offsets `D_*`. Ratios are NaN where a multipole crosses
  zero.

`beam.weights.apply_weights(blm, w, kind="tot")` multiplies a measurement by a weight. The weights do
not depend on $f_{\rm NL}$ or $A$ (`check_weight_invariance`), so compute them once per geometry and
model shape, cache them, and apply them to every realisation. Multiplying data by a weight also
scales its error bar, so "data×W vs target" is equivalent to "data vs $[B]_{\rm exact}$". The weights
are needed when you compare with a continuum theory.

`beam.weights.cell_weights_direct(...)` does the same per cell by explicit triangle search on small
grids. It agrees with the FFT path to 1e-12.

Typical sizes (paper set-up, $k_1=2.1\,{\rm Mpc}^{-1}$):
* The cell effect on $B_0^0$ is 0.3 % with `triangle_rms` and 0.8 % with `midpoint`. It is much
  larger at small $k$ and in wide rings: on a 32³ grid, single cells reach 40 % with `midpoint`.
* The discreteness effect is up to 12 % for $B_0^0$, and a factor 0.6 for $B_4^0$.

## 10. The direct estimator

`beam.direct.direct_blm(field, L, ring_lo, ring_hi, k_edges_grid, mu_edges, t_edges, ...)` sums
$\mathrm{Re}\,\Delta(\mathbf k_1)\Delta(\mathbf k_2)\Delta(\mathbf k_3)$ over every closed triangle
explicitly (pure NumPy, cost $\propto N_g^6$). Use it for $N_g\le32$ to check results or modifications.
On every test grid it agrees with the FFT estimator to round-off (docs/VALIDATION.md).

## 11. Practical tips

* **Many realisations:** build one `Setup`, loop over fields, and store `res.save(...)` per field.
  Several binnings need several `Setup`s; geometry is cached per `Setup`.
* **Same field, several runs:** extract the ring coefficients once to skip the 3-D FFT next time:
  `coef, hdr = beam.load_coefficients(field, st)` then
  `beam.save_ring_coefficients("f.blmcoef", coef, hdr, setup=st)`.
  The file is bound to the setup's modes and rejected if they differ.
* **Rings and accuracy:** wide rings average dissimilar triangles together. Check convergence with
  narrower rings for squeezed or wide cells, or correct with `W_cell` (§9).
* **High m:** mask with `res.blm_masked()` before fitting or plotting.

## 12. Troubleshooting

| symptom | fix |
|---|---|
| `ImportError: compiled C core not found` | run `make` (or `pip install .`); or set `BEAM_LIB=/path/libbeam.so` |
| `fftw3.h` not found / link errors | install FFTW single and double precision, or set `FFTW_INC` / `FFTW_LIB` |
| `Illegal instruction` on another machine | rebuilt for that CPU (`-march=native`); see README |
| `MemoryError: M=... requires at least ...` | raise `ram_budget_gb` / `pool_budget_gb`, use fewer rings or a smaller `k_max`, or `mode="low_ram_disk"` |
| machine sluggish | set `nthreads` (default: all cores) and run with `nice` |
| huge values in high-m bins | weakly sampled harmonics: `res.blm_masked()` |
| NaN in `blm` | empty bin (below $2\mu t=1$, or no cells) or a multipole with no angular support |
