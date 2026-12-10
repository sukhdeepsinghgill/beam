"""beam on a particle catalogue: the complete N-body workflow, run on a mock.

The mock stands in for an N-body snapshot: particles are Poisson-sampled from a
non-Gaussian density field and given linear-theory peculiar velocities. With a real
snapshot, replace `make_mock_catalogue` by

    pos, vel, box, z = beam.nbody.read_gadget_hdf5("snapshot_010.hdf5")

(see docs/NBODY.md). Steps:
  1. particles -> redshift space along z      (beam.nbody.to_redshift_space)
  2. paint the density contrast on a grid     (beam.nbody.paint: TSC, interlaced, compensated)
  3. measure B_lm in real and redshift space  (beam.bispectrum_multipoles)
  4. subtract the constant shot-noise term 1/nbar^2 from B_0^0
The figure shows that redshift-space distortions switch on B_2^0, which vanishes in real space.

    python3 nbody_example.py            # ~1-2 min with 4 threads, writes nbody_example.png
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # not needed after pip install
import beam                                   # noqa: E402
from beam import nbody                        # noqa: E402

N, BOX, Z, OMEGA_M = 128, 500.0, 0.0, 0.31     # grid, box [Mpc/h], redshift, Omega_m
NBAR_PER_CELL = 4.0                            # mean particles per cell of the mock
NTHREADS = int(os.environ.get("OMP_NUM_THREADS", 4))


def make_mock_catalogue(seed=1):
    """Particles sampled from a non-Gaussian field, with linear peculiar velocities."""
    d, _ = beam.generate_field(None, N=N, Lbox=BOX, n=-2.5, A=400.0, fnl=0.5, beta=0.0, seed=seed,
                                nthreads=NTHREADS, return_field=True, dtype="f8")
    d *= 0.35 / d.std()                                  # keep 1 + delta mostly positive
    rng = np.random.default_rng(seed)
    counts = rng.poisson(NBAR_PER_CELL * np.clip(1.0 + d, 0.0, None))
    cell = BOX / N
    idx = np.repeat(np.arange(N ** 3), counts.ravel())
    ijk = np.stack(np.unravel_index(idx, (N, N, N)), axis=1)
    pos = (ijk + rng.random(ijk.shape)) * cell
    # linear velocities: v(k) = i f a H k delta(k) / k^2, in km/s (a H = 100 E(z) / (1+z) h km/s/Mpc)
    f = OMEGA_M ** 0.55
    aH = 100.0 * nbody.hubble_E(Z, OMEGA_M) / (1.0 + Z)
    F = np.fft.rfftn(d)
    kx = 2 * np.pi * np.fft.fftfreq(N, cell)[:, None, None]
    ky = 2 * np.pi * np.fft.fftfreq(N, cell)[None, :, None]
    kz = 2 * np.pi * np.fft.rfftfreq(N, cell)[None, None, :]
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2[0, 0, 0] = 1.0
    vel = np.empty_like(pos)
    for a, ka in enumerate((kx, ky, kz)):
        v = np.fft.irfftn(1j * f * aH * ka * F / k2, s=(N, N, N), axes=(0, 1, 2))
        vel[:, a] = v.ravel()[idx]                       # velocity of the particle's cell
    return pos, vel


def main():
    t0 = time.time()
    pos, vel = make_mock_catalogue()
    nbar = nbody.number_density(len(pos), BOX)
    print(f"mock catalogue: {len(pos):,} particles, nbar = {nbar:.3e} (h/Mpc)^3, "
          f"rms v_z = {vel[:, 2].std():.0f} km/s  ({time.time() - t0:.0f} s)")

    s = nbody.to_redshift_space(pos, vel, BOX, Z, omega_m=OMEGA_M)          # step 1
    fields = {"real space": nbody.paint(pos, BOX, N, scheme="tsc"),         # step 2
              "redshift space": nbody.paint(s, BOX, N, scheme="tsc")}
    print(f"painted ({time.time() - t0:.0f} s)")

    st = beam.Setup(N, BOX, rings=beam.rings_doubling(N / 3, per_block=10),     # step 3
                     k_min=0.15 * N / 3, k_max=N / 3, nk=6, nmu=5, nt=5, lmax=6, nthreads=NTHREADS)
    res = {}
    for name, d in fields.items():
        res[name] = beam.bispectrum_multipoles(d, st, Lbox=BOX, nthreads=NTHREADS)
        print(f"B_lm in {name} ({time.time() - t0:.0f} s)")

    shot = nbody.shot_noise_monopole_constant(nbar)                         # step 4
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = res["real space"].k_centers
    im, it = -1, -1                     # mu ~ 1, t ~ 1 (squeezed-to-folded corner); change freely
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for name, col, mk in (("real space", "#257de0", "o"), ("redshift space", "#f47230", "s")):
        r = res[name]
        ax[0].plot(k, r.get(0, 0)[:, im, it] - shot, mk + "-", color=col, label=name)
        ax[1].plot(k, r.get(2, 0)[:, im, it], mk + "-", color=col, label=name)
    ax[0].set(xlabel=r"$k_1$ [$h$/Mpc]", ylabel=r"$B_0^0 - 1/\bar n^2$", yscale="log",
              title=r"monopole ($\mu, t$ top bins)")
    ax[1].axhline(0, color="#d9d9d9", lw=1)
    ax[1].set(xlabel=r"$k_1$ [$h$/Mpc]", ylabel=r"$B_2^0$", title="quadrupole: zero without RSD")
    for a in ax:
        a.legend(frameon=False)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nbody_example.png")
    fig.savefig(out, dpi=130)
    print(f"figure -> {out}  (total {time.time() - t0:.0f} s)")
    print("Note: the Poisson term [P(k1)+P(k2)+P(k3)]/nbar is NOT subtracted here (docs/NBODY.md).")


if __name__ == "__main__":
    main()
