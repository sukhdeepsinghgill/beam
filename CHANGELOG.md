# Changelog

## 1.0.0 (2026-12-11)

First release as **beam** (briefly published as *brisk*). It is the successor of BARBIE / BARBIE2 /
blmpy / blmpy2.

* `beam.nbody.read_snapshot(path, sim=...)` with two simulation modes that follow each suite's file
  structure: `"quijote"` (Gadget HDF5 chunks, Blosc; kpc/h and $\sqrt a$ velocities converted) and
  `"abacus"` (AbacusSummit ASDF: CompaSO halos, cleaned by default, or the A/B particle subsamples).
  Both return a `Snapshot` with positions, velocities, box, redshift, the header cosmology and the
  redshift-space factor; `Snapshot.density(N)` paints the redshift-space field.

* C/FFTW/OpenMP estimator with reduced FFT grids, AVX2 kernels, f32/f64 (+ opt-in bfp16), and five
  execution modes (`auto`, `ram_fast`, `ultra_compact`, `low_ram_disk`, `cluster_max`).
* Kernel: independent real/imaginary FMA accumulators and 4-ring register blocking in the f64 and
  exact-theory paths.
* Exact bin assignment for lattice triangles on bin edges. Previously the bin could depend on the
  compiler, FMA contraction and CPU.
* `BlmResult.relative_support` and `blm_masked()` for weakly sampled high-m multipoles.
* `rings_hybrid` warns when `min_width` cannot be honoured.
* New: `beam.direct` (independent triangle-search estimator), `beam.weights` (analytic binning
  weights: ring×plane cell binning and the paper's discreteness weights), `beam.nbody` (Gadget/AREPO
  reader, redshift space, NGP/CIC/TSC/PCS painting with interlacing and compensation), `beam.paper`
  (reproduction of the paper's validation).
* Examples: `examples/paper_validation.ipynb` (50 realisations at N = 384, results included) and
  `examples/nbody_example.py`.
