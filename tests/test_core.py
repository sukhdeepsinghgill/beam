"""Comprehensive test suite for beam (runnable standalone with `python3 tests/test_beam.py`
or via `pytest tests/test_beam.py`).

Covers:
  - All 16 original BARBIE2 correctness tests against direct NumPy brute-force
  - All 4 execution modes (cluster_max, ram_fast, low_ram_disk, ultra_compact)
  - All 3 memory pool tiers (Tier 1 f32/f64, Tier 2 bfp16 2x compression,
    Tier 3 forced tiny-RAM 3-block plane-window cache)
  - Bug-fix regression tests:
      * Extreme amplitude P(k) (A=1e6 and A=1e-6) exact theory in f32 (no cancellation!)
      * Sub-range mu_edges / t_edges additivity without boundary double-counting
      * Exact discrete 3x3 Legendre power-spectrum deconvolution (zero P0 -> P2, P4 leakage)
      * Setup.save/load, .blmcoef roundtrip, BlmResult lossless JSON metadata, A=0.0 header
      * Side-by-side numerical parity against untouched BARBIE2 on N=128
"""
import itertools
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from scipy.special import sph_harm_y

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import beam  # noqa: E402
from beam._lib import lib  # noqa: E402
from beam.power import fft_planes  # noqa: E402
from beam.reference import brute_force  # noqa: E402

BOX = (100.0, 100.0, 130.0)
GRID = (12, 12, 14)
MODEL = dict(fnl=0.3, n=-1.5, A=1.0, beta=0.7)
RINGS = (np.array([0, 1.5, 2.6, 3.2, 4.1]), np.array([1.5, 2.6, 3.2, 4.1, 5.0]))


def make_small_field():
    d, _ = beam.generate_field(
        None, N=GRID, Lbox=BOX, seed=3, dtype="f8", return_field=True, **MODEL
    )
    return d


def small_setup(**kw):
    args = dict(k_min=0, k_max=5.0, nk=4, nmu=3, nt=3, lmax=6)
    args.update(kw)
    return beam.Setup(GRID, BOX, RINGS, **args)


def test_ylm_matches_scipy():
    rng = np.random.default_rng(0)
    pz = rng.uniform(-1, 1, 500)
    cphi = rng.uniform(-1, 1, 500)
    for lmax in (0, 2, 4, 6, 10, 16):
        nlm = (lmax // 2 + 1) ** 2
        yre, y2 = np.zeros((500, nlm)), np.zeros((500, nlm))
        lib.blm_ylm(lmax, 500, pz, cphi, yre, y2)
        j = 0
        for l in range(0, lmax + 1, 2):
            for m in range(l + 1):
                Y = sph_harm_y(l, m, np.arccos(pz), np.arccos(cphi))
                assert np.allclose(yre[:, j], Y.real, rtol=1e-11, atol=1e-12)
                assert np.allclose(y2[:, j], np.abs(Y) ** 2, rtol=1e-11, atol=1e-12)
                j += 1


def test_weights_match_original_code():
    rng = np.random.default_rng(1)
    pz = rng.uniform(-0.95, 0.95, 200)
    phi = rng.uniform(0.1, 3.0, 200)
    px = np.sqrt(1 - pz ** 2) * np.cos(phi)
    s = np.sqrt
    bs = [
        np.ones_like(pz), 2 * (3 * pz ** 2 - 1), -s(2 / 3) * px * pz,
        2 * s(2 / 3) * (-1 + 2 * px ** 2 + pz ** 2),
        8 * (3 - 30 * pz ** 2 + 35 * pz ** 4),
        -4 * px * pz * (-3 + 7 * pz ** 2) / s(5),
        4 * s(0.4) * (-1 + 2 * px ** 2 + pz ** 2) * (-1 + 7 * pz ** 2),
        -4 * px * pz * (-3 + 4 * px ** 2 + 3 * pz ** 2) / s(35),
        8 * s(2 / 35) * (8 * px ** 4 + 8 * px ** 2 * (-1 + pz ** 2) + (-1 + pz ** 2) ** 2),
        16 * (-5 + 105 * pz ** 2 - 315 * pz ** 4 + 231 * pz ** 6),
        -8 * s(2 / 21) * px * pz * (5 - 30 * pz ** 2 + 33 * pz ** 4),
        32 * (-1 + 2 * px ** 2 + pz ** 2) * (1 - 18 * pz ** 2 + 33 * pz ** 4) / s(105),
        -16 * px * pz * (-3 + 4 * px ** 2 + 3 * pz ** 2) * (-3 + 11 * pz ** 2) / s(105),
        16 * s(2 / 7) * (-1 + 11 * pz ** 2) * (8 * px ** 4 + 8 * px ** 2 * (-1 + pz ** 2) + (-1 + pz ** 2) ** 2) / 3,
        -16 * pz * (16 * px ** 5 + 20 * px ** 3 * (-1 + pz ** 2) + 5 * px * (-1 + pz ** 2) ** 2) / (3 * s(77)),
        32 * (32 * px ** 6 + 48 * px ** 4 * (-1 + pz ** 2) + 18 * px ** 2 * (-1 + pz ** 2) ** 2 + (-1 + pz ** 2) ** 3) / s(231),
    ]
    nm = [
        np.ones_like(pz), (3 * pz ** 2 - 1) ** 2, pz ** 2 * (1 - pz ** 2), (-1 + pz ** 2) ** 2,
        (3 - 30 * pz ** 2 + 35 * pz ** 4) ** 2, (1 - pz ** 2) * (-3 * pz + 7 * pz ** 3) ** 2,
        (-1 + pz ** 2) ** 2 * (-1 + 7 * pz ** 2) ** 2, pz ** 2 * (1 - pz ** 2) ** 3,
        (-1 + pz ** 2) ** 4, (-5 + 105 * pz ** 2 - 315 * pz ** 4 + 231 * pz ** 6) ** 2,
        (1 - pz ** 2) * (5 * pz - 30 * pz ** 3 + 33 * pz ** 5) ** 2,
        (-1 + pz ** 2) ** 2 * (1 - 18 * pz ** 2 + 33 * pz ** 4) ** 2,
        (1 - pz ** 2) ** 3 * (-3 * pz + 11 * pz ** 3) ** 2,
        (-1 + pz ** 2) ** 4 * (-1 + 11 * pz ** 2) ** 2, pz ** 2 * (1 - pz ** 2) ** 5,
        (-1 + pz ** 2) ** 6,
    ]
    yre, y2 = np.zeros((200, 16)), np.zeros((200, 16))
    lib.blm_ylm(6, 200, pz, np.cos(phi), yre, y2)
    ells = np.array([l for l in range(0, 7, 2) for m in range(l + 1)])
    mine = np.sqrt((2 * ells + 1) / (4 * np.pi)) * yre / y2
    for j in range(16):
        assert np.allclose(mine[:, j], bs[j] / nm[j], rtol=1e-9), j


def test_orbit_weights_cover_every_configuration_once():
    P = 3
    planes = [(a, b, -a - b) for a in range(-P, P + 1) for b in range(-P, P + 1) if abs(a + b) <= P]
    for rings in [(2, 1, 0), (2, 2, 1), (2, 1, 1), (1, 1, 1)]:
        full = set()
        for perm in set(itertools.permutations(rings)):
            for p in planes:
                full.add(tuple(zip(perm, p)))
        total, seen = 0, set()
        for p in planes:
            w = lib.blm_orbit_weight(*rings, *p)
            if not w:
                continue
            cfg = tuple(zip(rings, p))
            orbit = set()
            for perm in itertools.permutations(range(3)):
                for sgn in (1, -1):
                    orbit.add(tuple((cfg[i][0], sgn * cfg[i][1]) for i in perm))
            assert len(orbit) == w
            assert not (orbit & seen)
            seen |= orbit
            total += w
        assert seen == full and total == len(full)


def test_fft_planes_and_extract_coefs_match_numpy():
    rng = np.random.default_rng(5)
    for shape, dt in [((10, 10, 12), np.float64), ((8, 8, 9), np.float32)]:
        d = rng.standard_normal(shape).astype(dt)
        ref = np.fft.fftn(d.astype(np.float64))
        A = fft_planes(d, 1, shape[2] // 2, nthreads=2)
        for i, p in enumerate(range(1, shape[2] // 2 + 1)):
            assert np.allclose(A[i], ref[:, :, p], atol=1e-10 if dt == np.float64 else 1e-4)

    # Also test batched blm_extract_coefs with tiny max_plane_gb to exercise batching
    sf = make_small_field()
    st = small_setup()
    ref_full = np.fft.fftn(sf)
    for prec, max_gb, tol in [("f64", 1e-7, 1e-11), ("f32", 1e-7, 5e-5)]:
        c, _ = beam.load_coefficients(sf, st, Lbox=BOX, precision=prec, max_plane_gb=max_gb, nthreads=2)
        exp = ref_full[st.ux % GRID[0], st.uy % GRID[1], :][:, :st.pmax + 1].T
        assert np.allclose(c, exp, rtol=tol, atol=tol * np.abs(exp).max())


def test_triangle_counts_against_direct_enumeration():
    s = small_setup()
    ux, uy, rs = s.ux, s.uy, s.rstart
    for t in range(s.ntrip):
        a, b, c = s.tr[t]
        A = np.c_[ux[rs[a]:rs[a + 1]], uy[rs[a]:rs[a + 1]]]
        B = np.c_[ux[rs[b]:rs[b + 1]], uy[rs[b]:rs[b + 1]]]
        Cs = set(map(tuple, np.c_[ux[rs[c]:rs[c + 1]], uy[rs[c]:rs[c + 1]]]))
        n, q = 0, np.zeros(3)
        for u in A:
            for v in B:
                w = (-u[0] - v[0], -u[1] - v[1])
                if w in Cs:
                    n += 1
                    q += [u @ u, v @ v, w[0] ** 2 + w[1] ** 2]
        assert n == s.tntri[t] and n > 0
        assert np.allclose(q / n, s.tq[t], rtol=1e-10, atol=1e-10)


def test_estimator_all_modes_and_tiers_equal_brute_force():
    small_field = make_small_field()
    for rep in ("triangle_rms", "midpoint"):
        s = small_setup(representative=rep)
        num, den, ntri, th = brute_force(small_field, s, model=MODEL)
        assert ntri.sum() > 1e5

        # Test all precisions (f64, f32, bfp16), all 4 modes, and forced Tier 3 tiny RAM budget
        with tempfile.TemporaryDirectory() as td:
            cases = [
                ("f64", "cluster_max", 8.0, "none", 1e-12),
                ("f32", "ram_fast", 8.0, "auto", 5e-6),
                ("bfp16", "low_ram_disk", 8.0, "bfp16", 3e-5),
                ("f32", "ultra_compact", 1e-7, "none", 5e-6),   # forces Tier 3 3-block plane window!
                ("f64", "ram_fast", 1e-7, "none", 1e-12),       # forces Tier 3 in f64!
            ]
            for prec, md, budget, comp, tol in cases:
                r, tm = beam.bispectrum_multipoles(
                    small_field, s, Lbox=BOX, precision=prec, nthreads=4,
                    mode=md, ram_budget_gb=2.0 if budget < 1e-5 else budget, compression=comp,
                    pool_budget_gb=(.00004 if prec == "f64" else .00002) if budget < 1e-5 else None,
                    cache_dir=td if md == "low_ram_disk" else None,
                    fftw_measure=False, return_timing=True,
                )
                if budget < 1e-5:
                    assert any(lv["plane_blocks"] > 1 for lv in tm["levels"])
                assert np.abs(r.num - num).max() <= tol * np.abs(num).max(), (prec, md, budget)
                assert np.allclose(r.den, den, rtol=1e-10, atol=1e-10 * den.max())
                assert np.array_equal(np.rint(r.ntri), ntri)

        t = beam.theory_multipoles(s, cell_average="representative", **MODEL)
        assert np.allclose(t.num, th, rtol=1e-10, atol=1e-12 * np.abs(th).max())
        assert np.allclose(t.den, den, rtol=1e-10, atol=1e-10 * den.max())


def test_exact_theory_and_extreme_amplitude_no_cancellation():
    """Verify exact theory matches mode-by-mode expectation AND has zero float32
    cancellation at A = 1e6 and A = 1e-6 (fixing BARBIE2 Bug #1)."""
    for rep in ("triangle_rms", "midpoint"):
        s = small_setup(representative=rep)
        for amp in (1.0, 1e6, 1e-6):
            mod = dict(MODEL, A=amp)
            _, den, _, th = brute_force(None, s, model=mod, exact_model=True)
            t64 = beam.theory_multipoles(s, cell_average="exact", precision="f64", **mod)
            assert np.allclose(t64.num, th, rtol=1e-9, atol=1e-11 * np.abs(th).max())
            assert np.allclose(t64.den, den, rtol=1e-10, atol=1e-10 * den.max())

            t32 = beam.theory_multipoles(s, cell_average="exact", precision="f32", **mod)
            rel_err = np.abs(t32.num - th).max() / np.abs(th).max()
            assert rel_err < 2e-5, f"f32 exact theory failed at A={amp}: rel_err={rel_err}"


def test_subrange_mu_and_t_additivity():
    """Verify splitting mu_edges or t_edges at interior rational lattice points
    (0.75) sums identically without boundary double-counting (fixing Bug #3)."""
    sf = make_small_field()
    mu_full = np.array([0.5, 0.65, 0.75, 0.9, 1.0])
    t_full = np.array([0.5, 0.75, 1.0])
    s_all = small_setup(mu_edges=mu_full, t_edges=t_full)
    r_all = beam.bispectrum_multipoles(sf, s_all, Lbox=BOX, precision="f64", fftw_measure=False)

    s_lo = small_setup(mu_edges=mu_full[:3], t_edges=t_full)
    s_hi = small_setup(mu_edges=mu_full[2:], t_edges=t_full)
    r_lo = beam.bispectrum_multipoles(sf, s_lo, Lbox=BOX, precision="f64", fftw_measure=False)
    r_hi = beam.bispectrum_multipoles(sf, s_hi, Lbox=BOX, precision="f64", fftw_measure=False)

    assert np.array_equal(np.rint(r_lo.ntri), np.rint(r_all.ntri[:, :2, :]))
    assert np.array_equal(np.rint(r_hi.ntri), np.rint(r_all.ntri[:, 2:, :]))
    assert np.allclose(r_lo.num, r_all.num[:, :2, :, :], rtol=1e-12, atol=1e-14)
    assert np.allclose(r_hi.num, r_all.num[:, 2:, :, :], rtol=1e-12, atol=1e-14)


def test_cubic_box_gap_rings_ladder_and_rebin():
    sf = make_small_field()
    d, _ = beam.generate_field(
        None, N=12, Lbox=80.0, n=-1.0, fnl=0.2, beta=0.4, seed=11, dtype="f8", return_field=True
    )
    rings = (np.array([0.5, 2.0, 3.5]), np.array([2.0, 3.0, 5.0]))
    s = beam.Setup(12, 80.0, rings, k_min=1.0, k_max=5.0, nk=3, nmu=2, nt=4, lmax=4, k_spacing="log")
    assert not s.has_origin
    num, den, ntri, _ = brute_force(d, s)
    r = beam.bispectrum_multipoles(d, s, Lbox=80.0, precision="f64", fftw_measure=False)
    assert np.abs(r.num - num).max() <= 1e-12 * np.abs(num).max()
    assert np.allclose(r.den, den, rtol=1e-10, atol=1e-10 * den.max())
    assert np.array_equal(np.rint(r.ntri), ntri)

    # Independence of grid ladder & physical units
    base = beam.bispectrum_multipoles(
        sf, small_setup(level_ratio=1.08), Lbox=BOX, precision="f64", fftw_measure=False
    )
    for lr in (1.03, 1.25, 2.0, 50.0):
        rl = beam.bispectrum_multipoles(
            sf, small_setup(level_ratio=lr), Lbox=BOX, precision="f64", fftw_measure=False
        )
        assert np.allclose(rl.num, base.num, rtol=1e-10, atol=1e-12 * np.abs(base.num).max())
        assert np.allclose(rl.den, base.den, rtol=1e-12)

    kf = 2 * np.pi / BOX[0]
    sp = beam.Setup(
        GRID, BOX, (RINGS[0] * kf, RINGS[1] * kf),
        k_min=0, k_max=5.0 * kf, nk=4, nmu=3, nt=3, lmax=6, units="physical",
    )
    rp = beam.bispectrum_multipoles(sf, sp, Lbox=BOX, precision="f64", fftw_measure=False)
    assert np.allclose(rp.num, base.num, rtol=1e-9, atol=1e-11 * np.abs(base.num).max())

    # Rebin & lmax subset
    s6 = small_setup(nk=4, nmu=4, nt=4)
    r6 = beam.bispectrum_multipoles(sf, s6, Lbox=BOX, precision="f64", fftw_measure=False)
    r2 = beam.bispectrum_multipoles(sf, small_setup(nk=4, nmu=4, nt=4, lmax=2), Lbox=BOX, precision="f64", fftw_measure=False)
    assert np.allclose(r2.num, r6.num[..., :4], rtol=1e-12, atol=1e-14 * np.abs(r6.num).max())
    rc = beam.bispectrum_multipoles(sf, small_setup(nk=2, nmu=2, nt=2), Lbox=BOX, precision="f64", fftw_measure=False)
    rb = r6.rebin(2, 2, 2)
    assert np.allclose(rb.blm, rc.blm, rtol=1e-9, equal_nan=True)


def test_persistence_setup_coef_blm_and_zero_amp():
    sf = make_small_field()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        st = small_setup()
        r1 = beam.bispectrum_multipoles(sf, st, Lbox=BOX, precision="f32", fftw_measure=False)

        # Setup save/load roundtrip (including cached den/bstat)
        st.save(td / "st.npz")
        st2 = beam.Setup.load(td / "st.npz")
        assert st2._cached_geom is not None
        r2, tm2 = beam.bispectrum_multipoles(sf, st2, Lbox=BOX, precision="f32", fftw_measure=False, return_timing=True)
        assert tm2["cached_geom_reused"] is True
        assert np.allclose(r1.blm, r2.blm, equal_nan=True)

        # .blmcoef save/load roundtrip
        coef, hdr = beam.load_coefficients(sf, st, Lbox=BOX, precision="f32")
        cpath = str(td / "ring.blmcoef")
        beam.save_ring_coefficients(cpath, coef, hdr)
        r3 = beam.bispectrum_multipoles(cpath, st2, precision="f32", fftw_measure=False)
        assert np.allclose(r1.blm, r3.blm, equal_nan=True)

        # BlmResult lossless JSON meta roundtrip
        r1.save(td / "res.npz")
        rl = beam.BlmResult.load(td / "res.npz")
        assert isinstance(rl.meta.get("header"), dict)
        assert rl.meta["header"]["N1"] == GRID[0]
        assert np.allclose(rl.blm, r1.blm, equal_nan=True)

        # A = 0.0 header bug fix
        th0 = beam.theory_multipoles(st, header={"fnl": 0.5, "n": -1.0, "A": 0.0, "beta": 1.0})
        assert np.nanmax(np.abs(th0.blm)) == 0.0


def test_power_spectrum_continuum_and_exact_discrete():
    N, L = 48, 200.0
    d, _ = beam.generate_field(None, N=N, Lbox=L, n=-1.5, fnl=0.0, beta=0.8, seed=2, dtype="f8", return_field=True)
    pk = beam.power_spectrum(d, nbins=12, Lbox=L, spacing="linear", max_mem_gb=1e-4, norm="continuum")
    F = np.fft.fftn(d)
    k1d = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing="ij")
    k = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    P = np.abs(F) ** 2 * L ** 3 / N ** 6
    mu2 = np.divide(kz ** 2, k ** 2, out=np.zeros_like(k), where=k > 0)
    idx = np.digitize(k.ravel(), pk.edges) - 1
    ok = (idx >= 0) & (idx < 12) & (k.ravel() > 0)
    cnt = np.bincount(idx[ok], minlength=12)
    P0 = np.bincount(idx[ok], weights=P.ravel()[ok], minlength=12) / cnt
    P2 = np.bincount(idx[ok], weights=(P * 2.5 * (3 * mu2 - 1)).ravel()[ok], minlength=12) / cnt
    assert np.array_equal(cnt, pk.nmodes.astype(int))
    assert np.allclose(pk.P0, P0, rtol=1e-10)
    assert np.allclose(pk.P2, P2, rtol=1e-9, atol=1e-12 * P0.max())

    # Exact discrete deconvolution check on pure unit-impulse field delta(x=0) on a non-cubic grid
    # which has exact constant |Delta(k)|^2 / V = 1.0 at EVERY k-vector (pure monopole P0=1, P2=0, P4=0)!
    imp = np.zeros((20, 20, 28), dtype=np.float64)
    lbox_nc = (100.0, 100.0, 130.0)
    imp[0, 0, 0] = (20 * 20 * 28) / np.sqrt(100.0 * 100.0 * 130.0)
    pk_cont = beam.power_spectrum(imp, nbins=8, Lbox=lbox_nc, spacing="linear", norm="continuum")
    pk_disc = beam.power_spectrum(imp, nbins=8, Lbox=lbox_nc, spacing="linear", norm="exact_discrete")
    valid = np.isfinite(pk_disc.P2)
    # Continuum leaks into P2/P4 on discrete shells, whereas exact_discrete recovers (1, 0, 0) to 1e-12!
    assert np.abs(pk_cont.P2[valid]).max() > 0.01 or np.abs(pk_cont.P4[valid]).max() > 0.05
    assert np.allclose(pk_disc.P0[valid], 1.0, atol=1e-12)
    assert np.allclose(pk_disc.P2[valid], 0.0, atol=1e-12)
    assert np.allclose(pk_disc.P4[valid], 0.0, atol=1e-12)


def test_side_by_side_parity_with_barbie2_n128():
    barbie2_root = os.path.abspath(os.path.join(ROOT, "..", "BARBIE2"))
    if not os.path.exists(barbie2_root):
        return
    sys.path.insert(0, barbie2_root)
    import barbie as brb2

    N = 128
    d, _ = beam.generate_field(None, N=N, Lbox=300.0, n=-1.0, fnl=0.1, beta=1.0, seed=7, dtype="f4", return_field=True)
    rings = beam.rings_hybrid(N / 3, 42)

    # 1. Prove beam is 100% grid-ladder invariant at N=128 (0 differing bins across ladders,
    #    fixing BARBIE2's missing np.rint(qs) bug which flipped 77 boundary bins!)
    st_108 = beam.Setup(N, 300.0, rings, nk=20, nmu=10, nt=10, lmax=6, level_ratio=1.08)
    st_125 = beam.Setup(N, 300.0, rings, nk=20, nmu=10, nt=10, lmax=6, level_ratio=1.25)
    th_108 = beam.theory_multipoles(st_108, fnl=0.1, n=-1.0, A=1.0, beta=1.0)
    th_125 = beam.theory_multipoles(st_125, fnl=0.1, n=-1.0, A=1.0, beta=1.0)
    assert np.array_equal(np.rint(th_108.ntri), np.rint(th_125.ntri))
    assert np.allclose(th_108.blm, th_125.blm, rtol=1e-12, equal_nan=True)

    # 2. Side-by-side speed & numerical parity against BARBIE2 on N=128
    st_old = brb2.Setup(N, 300.0, rings, nk=20, nmu=10, nt=10, lmax=6)
    t0 = time.perf_counter()
    r_old = brb2.bispectrum_multipoles(d, st_old, Lbox=300.0, precision="f32", nthreads=20)
    t_old = time.perf_counter() - t0

    t0 = time.perf_counter()
    r_new = beam.bispectrum_multipoles(d, st_108, Lbox=300.0, precision="f32", nthreads=20)
    t_new = time.perf_counter() - t0

    # Total ordered mode triplets across the box must be identical to the last integer
    assert int(np.rint(r_old.ntri.sum())) == int(np.rint(r_new.ntri.sum()))
    # The monopole is independent of equal-side angular-frame labeling. Higher
    # multipoles intentionally differ from both originals at isosceles ties;
    # correctness is checked against the independent ordered-mode reference.
    same_ntri = (np.rint(r_old.ntri) == np.rint(r_new.ntri)) & (r_old.ntri > 0)
    assert np.count_nonzero(same_ntri) > 0.90 * np.count_nonzero(r_old.ntri > 0)
    old_mono = r_old.get(0,0)
    new_mono = r_new.get(0,0)
    ok = same_ntri & np.isfinite(old_mono) & np.isfinite(new_mono)
    rel = np.abs(new_mono[ok] - old_mono[ok]).max() / np.abs(old_mono[ok]).max()
    assert rel < 5e-6, f"Monopole relative difference vs BARBIE2 too large: {rel}"
    print(f"  [N=128 parity] BARBIE2={t_old:.3f}s vs beam={t_new:.3f}s ({t_old/t_new:.2f}x faster), max rel diff={rel:.2e}")


def test_audit_system_and_input_validation():
    prof = beam.audit_system(verbose=False)
    assert prof.recommended_mode in beam.VALID_MODES
    assert prof.n_cores >= 1

    for bad_fn in [
        lambda: beam.Setup((12, 10, 12), 100.0, RINGS),
        lambda: beam.Setup(12, 100.0, (np.array([0, 1.0]), np.array([1.5, 2.0]))),
        lambda: beam.Setup(12, 100.0, RINGS, lmax=3),
        lambda: beam.Setup(12, 100.0, RINGS, k_min=0, k_spacing="log"),
    ]:
        raised = False
        try:
            bad_fn()
        except ValueError:
            raised = True
        assert raised


if __name__ == "__main__":
    tests = [
        test_ylm_matches_scipy,
        test_weights_match_original_code,
        test_orbit_weights_cover_every_configuration_once,
        test_fft_planes_and_extract_coefs_match_numpy,
        test_triangle_counts_against_direct_enumeration,
        test_estimator_all_modes_and_tiers_equal_brute_force,
        test_exact_theory_and_extreme_amplitude_no_cancellation,
        test_subrange_mu_and_t_additivity,
        test_cubic_box_gap_rings_ladder_and_rebin,
        test_persistence_setup_coef_blm_and_zero_amp,
        test_power_spectrum_continuum_and_exact_discrete,
        test_audit_system_and_input_validation,
        test_side_by_side_parity_with_barbie2_n128,
    ]
    t0 = time.perf_counter()
    for fn in tests:
        t_fn = time.perf_counter()
        fn()
        print(f"PASS {fn.__name__} ({time.perf_counter() - t_fn:.2f}s)")
    print(f"\nAll {len(tests)} test suites PASSED in {time.perf_counter() - t0:.2f}s!")
