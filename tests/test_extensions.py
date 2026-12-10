"""Tests of beam.direct, beam.weights and beam.nbody."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import beam                                   # noqa: E402
from beam import direct, nbody, weights      # noqa: E402


def _setup(shape=(16, 16, 16), L=100.0, rep="triangle_rms"):
    N = shape[0]
    return beam.Setup(shape, L, rings=beam.rings_linear(N / 3, 5), k_max=N / 3, nk=4, nmu=5, nt=5,
                       lmax=6, representative=rep, nthreads=2)


def test_direct_estimator_matches_fft_estimator():
    for shape, L, rep in (((16, 16, 16), 100.0, "triangle_rms"), ((16, 16, 20), (100., 100., 125.), "midpoint")):
        st = _setup(shape, L, rep)
        g = np.random.default_rng(1).standard_normal(shape)
        f = g + 0.3 * (g * g - 1)
        r = beam.bispectrum_multipoles(f, st, Lbox=L, precision="f64", nthreads=2)
        d = direct.direct_blm(f, L, st.ring_lo, st.ring_hi, st.k_edges_grid, st.mu_edges, st.t_edges,
                              representative=rep, pmax=st.pmax)
        assert np.array_equal(np.rint(r.ntri), np.rint(d["ntri"]))
        assert np.allclose(r.num, d["num"], rtol=1e-10, atol=1e-12 * np.abs(d["num"]).max())
        assert np.allclose(r.den, d["den"], rtol=1e-10, atol=1e-12 * np.abs(d["den"]).max())
        ok = r.relative_support > 1e-6
        a, b = r.blm[ok], d["blm"][ok]
        assert np.nanmax(np.abs(a - b)) < 1e-9 * np.nanmax(np.abs(d["blm"][..., 0]))


def test_grid_by_grid_weights_match_fft_exact_theory():
    st = _setup()
    ex = beam.theory_multipoles(st, fnl=1.0, n=-2.0, beta=1.0, cell_average="exact", precision="f64", nthreads=2)
    rp = beam.theory_multipoles(st, fnl=1.0, n=-2.0, beta=1.0, cell_average="representative", nthreads=2)
    c = weights.cell_weights_direct(st.N, st.L, st.ring_lo, st.ring_hi, st.k_edges_grid, st.mu_edges,
                                    st.t_edges, 6, "triangle_rms", -2.0, 1.0, pmax=st.pmax)
    ok = np.isfinite(ex.blm) & (ex.relative_support > 1e-6)
    s = np.nanmax(np.abs(ex.blm[..., 0]))
    assert np.max(np.abs(c["B_exact"][ok] - ex.blm[ok])) < 1e-10 * s
    assert np.max(np.abs(c["B_rep"][ok] - rp.blm[ok])) < 1e-10 * s
    w = weights.binning_weights(st, -2.0, 1.0, nthreads=2, verbose=False)
    fin = ok & np.isfinite(w["W_cell"])                # NaN where the multipole crosses zero
    assert fin.sum() > 0.5 * ok.sum()
    assert np.allclose(w["W_cell"][fin], (rp.blm / ex.blm)[fin])
    assert weights.check_weight_invariance(st, nthreads=2) < 1e-9


def test_continuum_multipoles():
    k1, mu, t = 1.3, 0.8, 0.7
    a = weights.continuum_blm(k1, mu, t, 6, -2.0, 1.0)
    b = weights.continuum_blm(k1, mu, t, 6, -2.0, 1.0, nx=120, nphi=240)
    assert np.max(np.abs(a - b)) < 1e-12 * np.abs(b).max()
    c = weights.continuum_blm(k1, mu, t, 6, -2.0, 0.0)            # no RSD: monopole only
    k3 = k1 * np.sqrt(1 - 2 * t * mu + t * t)
    P = lambda k: k ** -2.0
    assert np.isclose(c[0], 2 * (P(k1) * P(t * k1) + P(t * k1) * P(k3) + P(k3) * P(k1)), rtol=1e-12)
    assert np.max(np.abs(c[1:])) < 1e-12 * c[0]


def test_paint_conserves_mass_and_uniform_lattice_is_zero():
    N, L = 16, 50.0
    rng = np.random.default_rng(2)
    pos = rng.uniform(0, L, (5000, 3))
    for scheme in ("ngp", "cic", "tsc", "pcs"):
        d = nbody.paint(pos, L, N, scheme=scheme, interlace=False, compensate=False, dtype=np.float64)
        assert abs(d.mean()) < 1e-12
    x = (np.arange(N) + 0.5) * L / N                               # one particle per cell
    lat = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
    for scheme in ("cic", "tsc"):
        d = nbody.paint(lat, L, N, scheme=scheme, dtype=np.float64)
        assert np.max(np.abs(d)) < 1e-10


def test_redshift_space_shift():
    pos = np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 99.5]])
    vel = np.array([[0.0, 0.0, 100.0], [10.0, 10.0, 100.0]])
    s = nbody.to_redshift_space(pos, vel, 100.0, 0.0, omega_m=0.3)    # z = 0: shift = v/100 Mpc/h
    assert np.allclose(s[:, :2], pos[:, :2])
    assert np.allclose(s[:, 2], [4.0, 0.5])                          # periodic wrap
    s2 = nbody.to_redshift_space(pos, vel, 100.0, 1.0, omega_m=0.3)
    assert np.isclose(s2[0, 2] - 3.0, 100.0 * 2.0 / (100.0 * nbody.hubble_E(1.0, 0.3)))


def test_poisson_randoms_have_flat_power_after_compensation():
    N, L, n = 64, 200.0, 400_000
    pos = np.random.default_rng(3).uniform(0, L, (n, 3))
    d = nbody.paint(pos, L, N, scheme="tsc", interlace=True)
    pk = beam.power_spectrum(d, nbins=10, k_max=np.pi * N / L * 2 / 3, spacing="linear", Lbox=L, nthreads=2)
    r = pk.P0 / (L ** 3 / n)                                   # should be 1 (white noise)
    many = pk.nmodes >= 500                                     # sample variance ~ sqrt(2 / nmodes)
    assert np.all(np.abs(r[many] - 1) < 0.10), r
    assert abs(np.average(r, weights=pk.nmodes) - 1) < 0.02, r


def test_catalogue_to_bispectrum_end_to_end():
    N, L = 32, 100.0
    rng = np.random.default_rng(4)
    pos = rng.uniform(0, L, (60_000, 3))
    vel = rng.normal(0, 300.0, (60_000, 3))
    d = nbody.paint(nbody.to_redshift_space(pos, vel, L, 0.5), L, N, scheme="cic")
    st = beam.Setup(N, L, rings=beam.rings_doubling(N / 3, per_block=4), k_max=N / 3, nk=3, nmu=4, nt=4,
                     nthreads=2)
    r = beam.bispectrum_multipoles(d, st, Lbox=L, nthreads=2)
    nbar = nbody.number_density(len(pos), L)
    b00 = r.get(0, 0)
    ok = np.isfinite(b00)
    assert ok.sum() > 0 and np.all(np.isfinite(b00[ok]))
    assert nbody.shot_noise_monopole_constant(nbar) > 0


def test_quijote_reader_on_synthetic_chunks():
    try:
        import h5py
    except ImportError:
        print("SKIP test_quijote_reader_on_synthetic_chunks (no h5py)")
        return
    import tempfile
    rng = np.random.default_rng(5)
    z, om, ol, h = 1.0, 0.3175, 0.6825, 0.6711
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.join(tmp, "snapdir_002")
        os.makedirs(d)
        pos_all, u_all = [], []
        for i, n in enumerate((700, 500)):
            p = rng.uniform(0, 1e6, (n, 3)).astype(np.float32)          # kpc/h
            u = rng.normal(0, 300, (n, 3)).astype(np.float32)           # Gadget u = v / sqrt(a)
            pos_all.append(p)
            u_all.append(u)
            with h5py.File(os.path.join(d, f"snap_002.{i}.hdf5"), "w") as f:
                hd = f.create_group("Header").attrs
                hd["BoxSize"] = 1e6
                hd["Redshift"] = z
                hd["Omega0"] = om
                hd["OmegaLambda"] = ol
                hd["HubbleParam"] = h
                hd["MassTable"] = np.array([0, 65.656, 0, 0, 0, 0])
                hd["NumPart_Total"] = np.array([0, 1200, 0, 0, 0, 0], dtype=np.uint32)
                hd["NumPart_ThisFile"] = np.array([0, n, 0, 0, 0, 0], dtype=np.int32)
                g = f.create_group("PartType1")
                g["Coordinates"] = p
                g["Velocities"] = u
        s = nbody.read_snapshot(d, sim="quijote")
        p = np.concatenate(pos_all).astype(np.float64) * 1e-3
        v = np.concatenate(u_all).astype(np.float64) * np.sqrt(1 / (1 + z))
        assert len(s) == 1200 and s.box == 1000.0 and abs(s.redshift - z) < 1e-12
        assert np.allclose(s.pos, np.mod(p, 1000.0), atol=1e-3) and np.allclose(s.vel, v, rtol=1e-6)
        assert s.cosmology == dict(Omega_m=om, Omega_L=ol, h=h)
        assert abs(s.particle_mass - 65.656e10) < 1e3
        fac = (1 + z) / (100 * np.sqrt(om * (1 + z) ** 3 + ol))
        assert abs(s.velocity_factor - fac) < 1e-12
        sz = s.redshift_space()[:, 2]
        ref = np.mod(p[:, 2] + v[:, 2] * fac, 1000.0)
        dz = np.abs(sz - ref)
        assert np.all(np.minimum(dz, 1000.0 - dz) < 2e-3)
        assert s.density(16).shape == (16, 16, 16)
        # one chunk file name reads the whole snapshot; a missing chunk is reported
        assert len(nbody.read_quijote(os.path.join(d, "snap_002.1.hdf5"))) == 1200
        os.remove(os.path.join(d, "snap_002.1.hdf5"))
        try:
            nbody.read_quijote(d)
            raise AssertionError("missing chunk not detected")
        except IOError:
            pass


def test_abacus_header_and_paths():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.join(tmp, "AbacusSummit_base_c000_ph000", "halos", "z0.200")
        os.makedirs(os.path.join(d, "halo_info"))
        with open(os.path.join(d, "header"), "w") as f:
            f.write('SimName = "AbacusSummit_base_c000_ph000"\nH0 = 67.36\nOmega_M = 0.315192\n'
                    'Omega_DE = 0.684808\nomega_b = 0.02237\nn_s = 0.9649\nw0 = -1.0\nwa = 0.0\n'
                    'L1OutputRedshifts = 0.3 0.2 0.1\n'
                    '        BoxSizeHMpc =  2000.0\n   ParticleMassHMsun = 2.109081520453063e+09\n'
                    '   VelZSpace_to_kms = 1.848016786840543e+05\n   Redshift = 0.2\n   f_growth = 0.6364\n')
        h = nbody.read_abacus_header(d)
        assert h["SimName"] == "AbacusSummit_base_c000_ph000" and h["L1OutputRedshifts"] == [0.3, 0.2, 0.1]
        assert nbody.read_abacus_header(os.path.join(tmp, "AbacusSummit_base_c000_ph000"), redshift=0.2) == h
        assert nbody._abacus_dir(os.path.join(d, "halo_info", "halo_info_000.asdf")) == d
        c = nbody._abacus_cosmology(h)
        assert abs(c["h"] - 0.6736) < 1e-12 and abs(c["Omega_b"] - 0.02237 / 0.6736 ** 2) < 1e-12
        assert c["n_s"] == 0.9649 and c["f_growth"] == 0.6364
        # the simulation's own RSD conversion equals (1+z)/(100 E(z)) for this flat LCDM box
        E = nbody.hubble_E(0.2, h["Omega_M"], h["Omega_DE"])
        assert abs(2000.0 / h["VelZSpace_to_kms"] - 1.2 / (100 * E)) < 1e-8
        try:
            nbody.read_snapshot(d, sim="nonsense")
            raise AssertionError("unknown sim accepted")
        except ValueError:
            pass


if __name__ == "__main__":
    t0 = time.perf_counter()
    tests = sorted((k, v) for k, v in globals().copy().items() if k.startswith("test_"))
    for name, fn in tests:
        fn()
        print("PASS", name, flush=True)
    print(f"All {len(tests)} extension tests passed in {time.perf_counter() - t0:.2f}s")
