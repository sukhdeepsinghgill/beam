# beam

**beam** is a fast estimator of the angular multipoles $B_\ell^m(k_1,\mu,t)$ of the redshift-space
bispectrum. It measures them from a periodic density field: a simulation box, a mock, or an N-body
snapshot. It implements the estimator of

> S. S. Gill & S. Bharadwaj, *Brisk estimator for the angular multipoles of the redshift space
> bispectrum*, Phys. Rev. D **111**, 043507 (2025), [arXiv:2405.14513](https://arxiv.org/abs/2405.14513).

The estimator splits Fourier space into planes perpendicular to the line of sight ($z$) and annular
rings within each plane. Closed triangles are summed for every combination of three rings on three
planes with 2-D FFTs, so the cost grows as $N_g^4$ instead of the $N_g^6$ of a triangle-by-triangle sum.
All $\ell\le6$ (configurable up to 16) and $0\le m\le\ell$ multipoles are measured together.

**What is in the package**

| | |
|---|---|
| `beam.bispectrum_multipoles` | the estimator (C + FFTW + OpenMP, AVX2 kernels, f32/f64) |
| `beam.theory_multipoles` | the test model (local quadratic non-Gaussianity + linear Kaiser RSD), binned exactly like the data |
| `beam.weights` | analytic **binning weights**: ring×plane cell binning and the discreteness of the $(k_1,\mu,t)$ bins |
| `beam.direct` | an independent triangle-by-triangle estimator (pure NumPy) for checks on small grids |
| `beam.nbody` | particles → redshift space → density grid (NGP/CIC/TSC/PCS, interlacing, window compensation); readers for **Quijote** and **AbacusSummit** boxes (`read_snapshot(path, sim="quijote" / "abacus")`: positions, velocities, box, redshift and cosmology from the headers) and Gadget/AREPO HDF5 |
| `beam.generate_field`, `beam.power_spectrum` | test fields with a known bispectrum; $P_0,P_2,P_4$ |
| `examples/paper_validation.ipynb` | reproduces the paper's validation figures (50 realisations at $N_g=384$; results included) |
| `examples/nbody_example.py` | the full N-body workflow on a particle mock |

## Install

Requirements: Linux (or macOS with an OpenMP compiler), a C compiler with OpenMP, **FFTW3** in
single *and* double precision with headers, Python ≥ 3.9, NumPy, SciPy ≥ 1.15. Optional:
matplotlib (plots, examples), h5py (snapshots), jupyter.

```bash
# Debian/Ubuntu: sudo apt install build-essential libfftw3-dev
# conda:         conda install -c conda-forge fftw compilers
git clone https://github.com/sukhdeepsinghgill/beam.git
cd beam
pip install .            # or, to work from the source tree:  make && make test
```

The library is compiled with `-march=native` for the CPU it is built on. On a cluster whose nodes
differ, build on the compute node or set e.g. `BEAM_CFLAGS="-O3 -mavx2 -mfma"` (pip) /
`make CFLAGS="-O3 -mavx2 -mfma -fopenmp -fPIC -std=gnu11"`. FFTW in a non-standard place:
`FFTW_INC=-I/path/include FFTW_LIB="-L/path/lib -lfftw3f -lfftw3" pip install .`

## Quick start

```python
import numpy as np, beam

# 1. a field: here a test field with a known bispectrum (or your own 3-D array / .npy / .brb file)
beam.generate_field("field.brb", N=256, Lbox=300.0, n=-2.0, fnl=0.5, beta=1.0, seed=1)

# 2. geometry: rings, k1 range and shape bins (all lengths in grid units of k_f = 2 pi / L)
st = beam.Setup(N=256, Lbox=300.0,
                 rings=beam.rings_doubling(256 / 3),       # ring width 1, doubling every 10 rings
                 k_min=0, k_max=256 / 3, nk=20, nmu=10, nt=10, lmax=6, nthreads=8)

# 3. measure
res = beam.bispectrum_multipoles("field.brb", st, nthreads=8)
B00, B21 = res.get(0, 0), res.get(2, 1)                    # arrays [nk, nmu, nt]
res.save("blm.npz")

# 4. compare with the binned theory (test model only)
th = beam.theory_multipoles(st, header="field.brb", cell_average="exact")
```

Reuse the same `Setup` for many realisations: its geometry is cached after the first run.

## Documentation

* [docs/USAGE.md](docs/USAGE.md): set-up, rings and bins, execution modes and memory, precision,
  outputs, theory, binning weights, the direct estimator, tips and troubleshooting.
* [docs/NBODY.md](docs/NBODY.md): measuring $B_\ell^m$ of N-body / galaxy catalogues (redshift space,
  mass assignment, aliasing, shot noise, what theory to compare with).
* [docs/VALIDATION.md](docs/VALIDATION.md): what was tested and how well beam agrees.
* [examples/](examples/): the paper-reproduction notebook and the N-body script.

## Outputs in one paragraph

`res.blm` has shape `[nk, nmu, nt, nlm]` for every even $\ell\le\ell_{\max}$ and $0\le m\le\ell$
(`res.get(l, m)` picks one). $k_1$ is the largest side, $t=k_2/k_1$ and $\mu=-\hat k_1\cdot\hat k_2$,
with $0.5\le\mu,t\le1$. `res.k1`, `res.mu`, `res.t`, `res.ntri` hold the triangle-weighted bin
statistics. Units are those of the input box: $B$ in $L^6$ when the field is a density contrast.
Elements with no angular support are NaN. `res.relative_support` (≈ 1 for a well-sampled multipole)
flags weakly sampled high-$m$ elements, and `res.blm_masked(1e-6)` drops them.

## Citation and licence

Please cite the paper above when you use beam (see [CITATION.cff](CITATION.cff)).
beam is released under the [MIT licence](LICENSE).
It is a successor of [BARBIE](https://github.com/sukhdeepsinghgill/BARBIE).
