# beam with N-body and galaxy catalogues

beam measures a gridded **redshift-space density contrast** in a periodic box with the line of
sight along the third axis. For a simulation that means four steps:

```
snapshot / catalogue ──► redshift space (shift along LOS) ──► density grid δ = n/n̄ − 1 ──► beam
```

`beam.nbody` does the first three. `examples/nbody_example.py` runs the whole chain on a particle
mock in about 30 s.

```python
import beam
from beam import nbody

pos, vel, box, z = nbody.read_gadget_hdf5("snap_010.hdf5")           # 1. read (pos in Mpc/h here)
s = nbody.to_redshift_space(pos, vel, box, z, omega_m=0.31)          # 2. redshift space along z
delta = nbody.paint(s, box, N=512, scheme="tsc", interlace=True)     # 3. grid (window-compensated)
beam.write_field("snap010_rsd_z.brb", delta, box, redshift=z,       #    keep it on disk (optional)
                  nbar=nbody.number_density(len(s), box))

st = beam.Setup(512, box, rings=beam.rings_doubling(512 / 3),      # 4. measure
                 k_min=0, k_max=512 / 3, nk=25, nmu=10, nt=10, lmax=6)    # k in units of 2 pi / box
res = beam.bispectrum_multipoles("snap010_rsd_z.brb", st, nthreads=16)
res.save("snap010_blm.npz")
```

## 1. Reading the data

### Simulation suites: Quijote and AbacusSummit

`nbody.read_snapshot(path, sim=...)` reads a whole box in that suite's own file structure and returns a
`Snapshot`: positions in Mpc/h inside $[0, L)$, peculiar velocities in km/s, the box size, the
redshift, the cosmology from the header, and the exact redshift-space factor. `snap.density(N)` then
gives the redshift-space grid in one call.

```python
import beam
from beam import nbody

snap = nbody.read_snapshot("Quijote/Snapshots/fiducial/0/snapdir_002", sim="quijote")
print(snap)          # 134,217,728 particles, box 1000 Mpc/h, z = 1, Omega_m = 0.3175, h = 0.6711, ...
delta = snap.density(256, rsd=True)                       # TSC, interlaced, compensated; LOS = z
res = beam.bispectrum_multipoles(delta, st, Lbox=snap.box)

snap = nbody.read_snapshot("AbacusSummit_base_c000_ph000/halos/z0.200", sim="abacus",
                           tracer="halos", min_mass=1e12)
print(snap.cosmology)   # Omega_m, Omega_L, h, Omega_b, Omega_cdm, Omega_ncdm, n_s, w0, wa, f_growth, growth_D
```

| | Quijote (`sim="quijote"`) | AbacusSummit (`sim="abacus"`) |
|---|---|---|
| files | `snapdir_XXX/snap_XXX.N.hdf5` (Gadget HDF5 chunks, Blosc-compressed) | `halos/zX.XXX/{halo_info, halo_rv_A/B, field_rv_A/B}/*.asdf` + `header`; cleaned catalogues in `cleaning/` (found automatically) |
| path to give | the `snapdir_XXX` directory (or one chunk file) | the `.../halos/zX.XXX` directory, or the simulation directory with `redshift=` |
| tracers | all particles (`part_type=1`: CDM) | `tracer="halos"`: CompaSO halos (L2-core position and velocity, mass = N × particle mass; `min_mass=` / `min_N=`; `cleaned=True`); `tracer="particles"`: the random particle subsamples (`subsamples=("A",)` = 3 %, `("A", "B")` = 10 %), halo and field files together |
| units in the files | kpc/h; $u = v_{\rm pec}/\sqrt a$ | Mpc/h in $[-L/2, L/2)$; km/s |
| cosmology from the header | Omega_m, Omega_L, h, particle mass (Omega_b, n_s, sigma_8 are not stored) | Omega_m, Omega_L, h, Omega_b, Omega_cdm, Omega_ncdm, n_s, w0, wa, growth factor and rate $f$, particle mass |
| redshift-space shift | $(1+z)/(100E(z))$ from the header cosmology | the simulation's own `BoxSize / VelZSpace_to_kms` |
| needs | `pip install h5py hdf5plugin` | `pip install abacusutils` |

Notes: all Quijote chunks are read and their total is checked against the header. AbacusSummit
particle subsamples are random fractions of all particles, so their density field has shot noise
$1/\bar n$ with $\bar n$ the subsample's own density (`snap.nbar`). For galaxies, populate the halos
with an HOD (for AbacusSummit, `abacusutils`' AbacusHOD) and pass the galaxy positions and
velocities to `to_redshift_space` / `paint`.

### Other formats

* **Gadget-4 / AREPO HDF5:** `nbody.read_gadget_hdf5(path, part_type=1)`. For a multi-file snapshot
  use `files=[...]`. It returns positions, **peculiar** velocities in km/s, box size and redshift.
  Gadget stores $u=v_{\rm pec}/\sqrt a$; the reader converts. For codes that store $v_{\rm pec}$
  directly (e.g. SWIFT), pass `velocities_are_peculiar=True`.
* **Anything else** (halo or galaxy catalogues, Rockstar, FoF, ASCII, other HDF5 layouts): read
  positions `[n, 3]` and peculiar velocities `[n, 3]` yourself with NumPy/h5py/pandas. Galaxies from
  an HOD are just another catalogue; use their own velocities, including satellite velocity dispersion.
* **Units:** beam is unit-agnostic. With positions in Mpc/h, $k$ comes out in $h$/Mpc and $B$ in
  (Mpc/h)$^6$. If positions are in kpc/h, convert (`pos *= 1e-3`, `box *= 1e-3`) or pass
  `length_unit_mpc_h=1e-3` to `to_redshift_space`.
* **Already gridded fields:** if your simulation pipeline gives a redshift-space density grid, skip
  to §4. Write it with `beam.write_field(path, delta, box)` or pass the array with `Lbox=`.

## 2. Redshift space

Under the plane-parallel (distant-observer) approximation each particle moves along the line of
sight by

$$ s_z = z + \frac{v_z\,(1+z_{\rm red})}{H(z_{\rm red})} \quad\Rightarrow\quad
\Delta s_z\,[{\rm Mpc}/h] = \frac{v_z[{\rm km/s}]\,(1+z_{\rm red})}{100\,E(z_{\rm red})} ,$$

with periodic wrapping. Use `nbody.to_redshift_space(pos, vel, box, redshift, omega_m, omega_l=None)`,
or `velocity_factor=` for your own conversion.

**Three lines of sight.** In a simulation every axis can serve as the line of sight, and averaging
the three reduces the variance. beam always uses the **third** grid axis, so rotate the axes so that
the chosen line of sight comes last:

```python
for los, order in ((0, [1, 2, 0]), (1, [2, 0, 1]), (2, [0, 1, 2])):
    s = nbody.to_redshift_space(pos, vel, box, z, omega_m=0.31, los=los)
    delta = nbody.paint(s[:, order], box, N)          # LOS axis is now the 3rd axis
    results.append(beam.bispectrum_multipoles(delta, st, Lbox=box))
```

The three are correlated (same density field), so average them; do not treat them as independent
realisations.

## 3. Mass assignment

`nbody.paint(pos, box, N, scheme="tsc", weights=None, interlace=True, compensate=True)`:

* **scheme:** `ngp`, `cic`, `tsc` (default) or `pcs`. Higher order means less aliasing at more cost.
* **compensate:** divides by the window $W(\mathbf k)=\prod_i \mathrm{sinc}^p(k_iH/2)$. This matters:
  at $k=\frac23k_{\rm Ny}$ a CIC window is 0.68 for a mode along an axis, so the uncorrected
  bispectrum (three such factors) is suppressed by tens of per cent.
* **interlace:** paints a second grid shifted by half a cell and averages the two in Fourier space,
  which cancels the leading aliasing (Sefusatti et al. 2016). It doubles the painting cost.
* **weights:** masses, or FKP/completeness weights.
* **Grid size:** beam uses $k_1\le N/3$ (in units of $k_f$), i.e. $k\le\frac{2}{3}k_{\rm Ny}$. Choose
  $N\ge 3k_{\max}/k_f$ for your largest science $k_{\max}$.
* **Memory:** the painter uses a float64 grid plus its FFT (≈ 16 bytes × $N^3$ × 2 with interlacing:
  17 GB at $N=1024$). For very large grids use a dedicated painter (nbodykit/pmesh, pypower,
  Pylians `MAS_library`), apply the same compensation, and save with `beam.write_field`.
* Check the result: `beam.power_spectrum(delta, Lbox=box)` should match the expected $P_0$, and at
  high $k$ Poisson randoms should give a flat $1/\bar n$ (tested in `tests/test_extensions.py`).

## 4. Running beam

Exactly as for any field (USAGE.md §3–5). Choices that matter for simulations:

* **Rings:** `rings_doubling(N/3)` (paper) keeps the ring count $\sim\log N$. Narrower rings at high $k$
  reduce the cell-binning effect (USAGE.md §9) at extra cost.
* **$k_1$ range:** restricting `k_min`/`k_max` (or `k_edges`) to what you need is the largest speed
  lever.
* **Threads and memory:** set `nthreads` and `ram_budget_gb` explicitly on shared nodes. `N=1024`
  with 80 rings over the full $k_1$ range has run in 1.6 h within 32 GB on 20 threads.
* **Many snapshots or seeds:** reuse one `Setup`. The geometry is cached after the first field.

## 5. Shot noise

beam does **not** subtract shot noise. For a Poisson sample of number density $\bar n$ the measured
bispectrum gains

$$B_{\rm sn}(\mathbf k_1,\mathbf k_2,\mathbf k_3) = \frac{P(\mathbf k_1)+P(\mathbf k_2)+P(\mathbf k_3)}{\bar n} + \frac{1}{\bar n^2},$$

with $P$ the redshift-space power spectrum (anisotropic).

* The constant $1/\bar n^2$ is isotropic. In beam's binned estimator it adds exactly $1/\bar n^2$ to
  $B_0^0$ and nothing to $\ell>0$, so subtract `nbody.shot_noise_monopole_constant(nbar)` from
  `res.get(0, 0)`.
* The $P/\bar n$ term depends on the triangle and its orientation, so it enters every multipole.
  Either add it to your model before binning it like the data, or estimate it from the measured
  $P(k,\mu)$ of the same sample. For dark-matter particles at high density ($\bar nP\gg1$ on the scales
  used) it is usually negligible; check $\bar n P(k_{\max})$.
* Non-Poisson tracers (halo exclusion, satellites) have modified shot noise. Treat the amplitudes
  as free parameters in a fit.

## 6. What to compare with

* `beam.theory_multipoles` and `beam.weights` implement the **test model** (local quadratic
  non-Gaussianity + linear Kaiser). They do not describe gravitational clustering.
* For N-body data use your perturbation-theory or emulator model. It is best evaluated through the
  same binning: evaluate the model per triangle and average as beam does. The cell-binning and
  discreteness effects (USAGE.md §9) are of the same order as for the test model: percent level for
  $B_0^0$ and larger for small, higher multipoles. The weights in `beam.weights` depend on the model
  shape, so using them for another model is only an approximation; recompute them with your model if
  you need sub-percent accuracy.
* Errors: use many simulations (or many sub-boxes / seeds). The scatter of `blm` over realisations
  gives the covariance.

## 7. Checklist

1. Positions in [0, box), peculiar velocities in km/s, consistent length units.
2. Redshift-space shift along the axis that becomes beam's third axis.
3. `paint(..., compensate=True, interlace=True)`; $N\ge3k_{\max}/k_f$.
4. `power_spectrum` sanity check.
5. `Setup` with the $k_1$ range you need; `nthreads` and `ram_budget_gb` set.
6. Subtract $1/\bar n^2$ from $B_0^0$ and handle the $P/\bar n$ term.
7. Average the three lines of sight and many realisations; mask weakly sampled high-$m$ elements.
