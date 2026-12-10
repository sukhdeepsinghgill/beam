"""Scientific and file-safety regressions; run directly without pytest."""
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import beam as blm
from beam.reference import brute_force


def raises_value(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def small_setup(**kwargs):
    options = dict(k_max=4., nk=3, nmu=3, nt=3, lmax=4, nthreads=2)
    options.update(kwargs)
    return blm.Setup(12, 100., blm.rings_linear(4., 3), **options)


def test_coefficient_cache_is_bound_to_ordered_modes():
    s = small_setup()
    d = np.random.default_rng(10).normal(size=s.N)
    coef, hdr = blm.load_coefficients(d, s, Lbox=100., nthreads=2, precision="f64")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "field.blmcoef"
        blm.save_ring_coefficients(path, coef, hdr)
        loaded, _ = blm.load_coefficients(path, s)
        assert isinstance(loaded, np.memmap)
        assert np.array_equal(loaded, coef)
        wrong_box = small_setup()
        wrong_box.L = (101.,) * 3
        raises_value(lambda: blm.load_coefficients(path, wrong_box))
        wrong_shape = small_setup()
        wrong_shape.N = (14,) * 3
        raises_value(lambda: blm.load_coefficients(path, wrong_shape))
        # Same mode count and union; a different ring partition reorders ux/uy.
        other = blm.Setup(12, 100., ([0, 1.5], [1.5, 4.]), k_max=4., nthreads=2)
        assert other.nmode == s.nmode
        raises_value(lambda: blm.load_coefficients(path, other))
        raises_value(lambda: blm.save_ring_coefficients(path, coef[:-1], hdr, setup=s))
        # Ordinary extraction -> save -> measurement yields the same numerator.
        r = blm.bispectrum_multipoles(d, s, Lbox=100., nthreads=2, precision="f64", compression="none")
        q = blm.bispectrum_multipoles(path, s, nthreads=2, precision="f64", compression="none")
        assert np.allclose(r.num, q.num, rtol=2e-12, atol=np.max(np.abs(r.num))*1e-14)
        # Truncated payload is rejected before C can access its memory.
        with open(path, "r+b") as f:
            f.truncate(path.stat().st_size - 8)
        raises_value(lambda: blm.load_ring_coefficients(path))


def test_coefficient_cache_invalid_dtype_is_rejected():
    import json
    import struct
    s = small_setup()
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"bad.blmcoef"
        hdr=dict(N1=12,N2=12,N3=12,L1=100.,L2=100.,L3=100.)
        for dtype in ("f8","O","V16",">c16","c32"):
            meta=dict(header=hdr,shape=[s.pmax+1,s.nmode],dtype=dtype)
            js=json.dumps(meta).encode()
            with path.open("wb") as f:
                f.write(b"BLMCOEF1"+struct.pack("<II",1,len(js))+js)
            raises_value(lambda: blm.load_ring_coefficients(path))


def test_setup_cache_rejects_older_angular_denominators():
    s=small_setup()
    blm.theory_multipoles(s,fnl=.2,n=-1.,nthreads=2)
    assert s._cached_geom is not None
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"new.npz"
        s.save(path)
        with np.load(path,allow_pickle=False) as z:
            payload={k:z[k] for k in z.files}
        for version in (None,1,2):
            old=dict(payload)
            if version is None:
                old.pop("cache_version",None)
            else:
                old["cache_version"]=version
            old.pop("angular_weight_convention",None)
            old["cached_den"]=np.zeros_like(payload["cached_den"])
            oldpath=Path(td)/"old.npz"
            np.savez(oldpath,**old)
            raises_value(lambda: blm.Setup.load(oldpath))
        wrong=dict(payload,angular_weight_convention="legacy-stable-side-sort")
        np.savez(Path(td)/"wrong.npz",**wrong)
        raises_value(lambda: blm.Setup.load(Path(td)/"wrong.npz"))
        loaded=blm.Setup.load(path)
        assert np.array_equal(loaded._cached_geom["den"],s._cached_geom["den"])


def test_legacy_cache_requires_regeneration():
    import json
    import struct
    s = small_setup()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "legacy.blmcoef"
        hdr = dict(N1=12, N2=12, N3=12, L1=100., L2=100., L3=100.)
        meta = dict(header=hdr, shape=[s.pmax+1, s.nmode], dtype="c8")
        js = json.dumps(meta).encode()
        with path.open("wb") as f:
            f.write(b"BLMCOEF1" + struct.pack("<II", 1, len(js)) + js)
            np.zeros((s.pmax+1, s.nmode), np.complex64).tofile(f)
        raises_value(lambda: blm.load_coefficients(path, s))


def test_invalid_geometry_and_complex_fields_rejected():
    rings = blm.rings_linear(4., 3)
    for kw in [dict(N=12.5), dict(N=0), dict(N=(12, 12, -2)), dict(Lbox=0),
               dict(Lbox=float("nan")), dict(level_ratio=1), dict(level_ratio=float("inf")),
               dict(k_edges=[0, float("nan"), 4]), dict(mu_edges=[]), dict(t_edges=[[.5,1.]]),
               dict(nk=0), dict(nmu=2.5), dict(rings=([0], [float("inf")]))]:
        args = dict(N=12, Lbox=100., rings=rings, nthreads=2)
        args.update(kw)
        raises_value(lambda: blm.Setup(**args))
    raises_value(lambda: blm.Setup(12, 100., ([.1], [.2]), nthreads=2))
    s = small_setup()
    raises_value(lambda: blm.load_coefficients(np.zeros(s.N, complex), s, Lbox=100.))
    raises_value(lambda: blm.load_coefficients(np.zeros(s.N), s, Lbox=100., precision="typo"))
    raises_value(lambda: blm.load_coefficients(np.zeros(s.N), s, Lbox=100., max_plane_gb=-1))


def test_ring_helpers_validate_and_honor_ring_count():
    import warnings
    for fn in (blm.rings_linear, blm.rings_hybrid):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)   # rings_hybrid warns: 80 x 1.0 > 4
            lo, hi = fn(4., 80)
        assert len(lo) == len(hi) == 80
        assert lo[0] == 0 and hi[-1] == 4.
        raises_value(lambda: fn(4., 0))
        raises_value(lambda: fn(float("nan"), 3))
    raises_value(lambda: blm.rings_doubling(4., first_width=0))
    raises_value(lambda: blm.rings_doubling(4., per_block=0))
    raises_value(lambda: blm.rings_hybrid(4., 3, min_width=0))
    raises_value(lambda: blm.rings_log(4., 3, k_start=0))
    lo, hi = blm.rings_log(4., 1)
    assert len(lo) == len(hi) == 1 and lo[0] == 0 and hi[-1] == 4.


def test_disk_staging_matches_ram_all_precisions():
    s = blm.Setup(24,100.,blm.rings_linear(8.,6),k_max=8.,nk=3,nmu=2,nt=2,nthreads=2)
    d = np.random.default_rng(30).normal(size=s.N)
    caps = {"f32":.00006,"bfp16":.000031,"f64":.000115}
    with tempfile.TemporaryDirectory() as td:
        for precision in ("f32","f64","bfp16"):
            kw = dict(Lbox=100., precision=precision, nthreads=2, ram_budget_gb=2.,
                      return_timing=True, compression="bfp16" if precision == "bfp16" else "none")
            base, tb = blm.bispectrum_multipoles(d,s,mode="ram_fast",**kw)
            disk, ts = blm.bispectrum_multipoles(d,s,mode="low_ram_disk",cache_dir=td,
                                                pool_budget_gb=caps[precision],**kw)
            assert any(row["plane_blocks"] > 1 for row in ts["levels"])
            assert np.allclose(base.num,disk.num,rtol=2e-10,atol=1e-12*np.abs(base.num).max())
            assert np.array_equal(base.den,disk.den)
            assert np.array_equal(base.ntri,disk.ntri)
            # Disk staging constructs each active ring FFT once, as full RAM does.
            assert ts["n_ring_ffts"] == tb["n_ring_ffts"]
            assert ts["peak_scratch_gb"] > 0 and tb["peak_scratch_gb"] == 0
            assert not list(Path(td).glob("beam*")), "scratch files leaked"


def test_equal_side_angular_weights_respect_corner_symmetry():
    import itertools
    from scipy.special import sph_harm_y
    from beam._lib import lib
    for lmax in (0,2,4,6,10,16):
        s = small_setup(lmax=lmax, k_max=5., nk=1, nmu=1, nt=1)
        # Longest-side tie, shortest-side tie, equilateral, and a polar frame.
        for q, planes in [((4.,3.,1.), (0,1,-1)), ((4.,1.,1.), (0,1,-1)),
                          ((3.,3.,4.), (1,-1,0)), ((0.,3.,3.), (2,-1,-1)),
                          ((39.90909090909091,13.818181818181818,7.909090909090909), (2,4,-6))]:
            all_yr, all_y2, expected_yr, expected_y2 = [], [], [], []
            for perm in itertools.permutations(range(3)):
                qq = np.array(q)[list(perm)]
                pp = np.array(planes)[list(perm)]
                bi = np.zeros(1,np.int64); yr=np.zeros(s.nlm); y2=np.zeros(s.nlm); geo=np.zeros(7)
                ok=lib.blm_config(*map(float,qq),*map(int,pp),1.,s.kf,1,
                                 np.array([0.,100.]),1,np.array([.5,1.]),1,np.array([.5,1.]),
                                 lmax,bi,yr,y2,geo)
                assert ok
                all_yr.append(yr);all_y2.append(y2)
                K2 = qq+pp*pp
                order = np.argsort(-np.round(K2,12),kind="stable")
                K = np.sqrt(K2[order]); z=pp[order]
                mu=(K[0]**2+K[1]**2-K[2]**2)/(2*K[0]*K[1])
                pz=np.clip(z[0]/K[0],-1,1)
                degenerate = 1-mu*mu < 1e-12 or np.sqrt(1-pz*pz) < 1e-9
                cp = 1. if degenerate else (z[1]/K[1]+mu*pz)/(np.sqrt(1-mu*mu)*np.sqrt(1-pz*pz))
                Y=sph_harm_y(s.ells,s.ms,np.arccos(pz),np.arccos(np.clip(cp,-1,1)))
                re=Y.real.copy();sq=abs(Y)**2
                if degenerate:
                    re[s.ms>0]=0.;sq[s.ms>0]=0.
                expected_yr.append(re);expected_y2.append(sq)
            expected_yr=np.mean(expected_yr,axis=0);expected_y2=np.mean(expected_y2,axis=0)
            assert np.allclose(all_yr,expected_yr,rtol=1e-10,atol=2e-13), lmax
            assert np.allclose(all_y2,expected_y2,rtol=1e-10,atol=2e-13), lmax


def test_isosceles_cell_matches_full_ordered_mode_sum():
    # Regression reduced from an N256/80-ring discrepancy: equal longest 3D
    # lengths in different in-plane rings must average both angular frames.
    lo, hi = blm.rings_hybrid(256/3,80)
    sel = np.array([2,3,6])
    s = blm.Setup(24,300.,(lo[sel],hi[sel]),k_edges=np.linspace(0,256/3,101)[:12],
                  nmu=50,nt=50,lmax=6,nthreads=2)
    d = np.random.default_rng(44).normal(size=s.N)
    num, den, ntri, _ = brute_force(d,s)
    r = blm.bispectrum_multipoles(d,s,Lbox=300.,precision="f64",nthreads=2,compression="none")
    assert ntri[7,16,49] == 528
    assert np.isclose(den[7,16,49,13],2.274657397,rtol=1e-8)
    assert np.allclose(r.den,den,rtol=2e-10,atol=2e-11*den.max())
    assert np.allclose(r.num,num,rtol=2e-10,atol=2e-11*np.abs(num).max())
    assert np.array_equal(np.rint(r.ntri),ntri)


def test_numerically_vanishing_harmonic_support_is_reported():
    # Actual measured N256 node artifact: num=.0725,den=2.033e-29,ntri=720
    # yielded an enormous false finite multipole in both originals.
    s = small_setup(lmax=6,nk=1,nmu=1,nt=1)
    num = np.ones((1,1,1,16));den=np.ones_like(num)
    den[...,5] = 2.033044507415479e-29
    num[...,5] = .0725092207282104
    bstat=np.zeros((1,1,1,4));bstat[...,0]=720
    info=dict(ells=s.ells,ms=s.ms,k_edges=s.k_edges,mu_edges=s.mu_edges,t_edges=s.t_edges)
    r=blm.BlmResult(num,den,bstat,np.ones((1,1,1),np.int64),info,"data",1.)
    assert not r.supported[...,5].item()
    assert np.isnan(r.get(4,1)).all()
    assert r.supported[...,0].all() and np.isfinite(r.get(0,0)).all()
    assert r.den[...,5].item() == den[...,5].item()


def test_reduced_fft_strict_support_bound():
    # Genuine closure count is 2. M=4 adds +/-4 cyclic closures; M>1+1+2 is exact.
    a, b, c = (-1, 1), (-1, 1), (-2, 2)
    direct = sum(x+y+z == 0 for x in a for y in b for z in c)
    sums = {}
    for M in (4, 5, 6, 8, 12):
        transforms = []
        for modes in (a, b, c):
            F = np.zeros((M, M), complex)
            for u in modes:
                F[u % M, 0] += 1
            transforms.append(np.fft.ifft2(F)*M*M)
        sums[M] = np.prod(transforms, axis=0).sum().real / (M*M)
    assert np.isclose(sums[4], 4)
    assert direct == 2 and all(np.isclose(sums[M], direct) for M in (5,6,8,12))
    s = small_setup()
    for g, M in enumerate(s.levM):
        tr = s.tr[s.levstart[g]:s.levstart[g+1]]
        assert np.all(M > s.ring_mcomp[tr].sum(axis=1))


def test_above_original_n_over_three_and_zero_field_counts():
    # Exercise exact integer closure up to near Nyquist on odd and even grids.
    for N in (9, 10):
        kmax = 4.5
        s = blm.Setup(N, (80.,80.,110.), blm.rings_linear(kmax, 3), k_max=kmax,
                      nk=3, nmu=2, nt=2, lmax=4, nthreads=2)
        d = np.random.default_rng(N).normal(size=s.N)
        num, den, ntri, _ = brute_force(d, s)
        r = blm.bispectrum_multipoles(d, s, Lbox=s.L, precision="f64", nthreads=2, compression="none")
        assert np.allclose(r.num, num, rtol=1e-10, atol=np.abs(num).max()*1e-12)
        assert np.allclose(r.den, den, rtol=1e-11, atol=1e-9)
        assert np.array_equal(np.rint(r.ntri), ntri)
        r0 = blm.bispectrum_multipoles(np.zeros(s.N), s, Lbox=s.L, precision="f64", nthreads=2)
        assert np.array_equal(r0.num, np.zeros_like(r0.num))
        assert np.array_equal(np.rint(r0.ntri), ntri)
        assert np.max(ntri) > 0
        assert np.nanmax(np.abs(r0.blm)) == 0
        raises_value(lambda: r0.rebin(0))
        raises_value(lambda: r0.rebin(1.5))


def test_model_and_setup_cache_validation():
    s = small_setup()
    for kwargs in [dict(A=-1), dict(A=float("nan")), dict(beta=float("inf")),
                   dict(pk=lambda k: np.full_like(k, -1.)), dict(pk=lambda k: np.full_like(k, np.nan))]:
        args = dict(fnl=.2, n=-1., cell_average="exact", nthreads=2)
        args.update(kwargs)
        raises_value(lambda: blm.theory_multipoles(s, **args))
    with tempfile.TemporaryDirectory() as td:
        path = Path(td)/"setup.npz"
        s.save(path)
        q = blm.Setup.load(path)
        assert np.array_equal(s.tr, q.tr)
        assert np.array_equal(s.tq, q.tq)


def test_brbfield_header_rejects_invalid_units_and_layout():
    import json
    import struct
    from beam import io
    header = dict(N1=12, N2=12, N3=12, L1=100., L2=100., L3=100.,
                  dtype="f4", space="real", order="C", los_axis=2)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "bad.brb"
        for change in (dict(L1=float("nan")), dict(L3=-1), dict(N1=0),
                       dict(dtype="c8"), dict(order="F"), dict(los_axis=0), dict(space="fourier")):
            payload = json.dumps(dict(header, **change)).encode()
            path.write_bytes(io.MAGIC + struct.pack("<II", io.VERSION, len(payload)) + payload)
            raises_value(lambda: blm.read_header(path))


def test_result_records_actual_pool_and_coefficient_precision():
    s = small_setup()
    d = np.random.default_rng(194).normal(size=s.N).astype(np.float32)
    r = blm.bispectrum_multipoles(d, s, Lbox=100., precision="f32",
                                compression="bfp16", nthreads=2)
    assert r.meta["coefficient_dtype"] == "complex64"
    assert r.meta["pool_precision"] == "bfp16"
    assert r.meta["compression"] == "bfp16" and r.meta["lossy_compression"]


def test_lattice_values_on_bin_edges_are_binned_exactly():
    # L3 != L1 makes k_par = p * 0.8 inexact; several lattice triangles have
    # t exactly 2/3 (a bin edge). Round-off must not decide their bin: beam
    # and the independent NumPy reference must agree triangle for triangle.
    shape, L = (24, 24, 30), (300., 300., 375.)
    s = blm.Setup(shape, L, blm.rings_linear(8., 8), k_max=8., nk=5, nmu=6, nt=6, nthreads=2)
    d = np.random.default_rng(3).normal(size=shape)
    num, den, ntri, _ = brute_force(d, s)
    r = blm.bispectrum_multipoles(d, s, Lbox=L, precision="f64", nthreads=2)
    assert np.array_equal(np.rint(r.ntri), ntri)
    assert np.allclose(r.den, den, rtol=1e-10, atol=1e-12 * den.max())
    assert np.allclose(r.num, num, rtol=1e-10, atol=1e-12 * np.abs(num).max())


def test_relative_support_masks_ill_conditioned_multipoles():
    s = small_setup()
    d = np.random.default_rng(7).normal(size=s.N)
    r = blm.bispectrum_multipoles(d, s, Lbox=100., precision="f64", nthreads=2)
    rs = r.relative_support
    assert rs.shape == r.blm.shape
    assert np.all(np.isnan(rs[r.ntri == 0]))
    assert np.nanmax(rs[..., 0]) > 0.5                     # monopole is well sampled
    bm = r.blm_masked(1e-6)
    assert np.all(np.isnan(bm[rs < 1e-6]))
    ok = np.isfinite(bm)
    assert np.array_equal(bm[ok], r.blm[ok])


if __name__ == "__main__":
    t0 = time.perf_counter()
    tests = sorted((k,v) for k,v in globals().copy().items() if k.startswith("test_"))
    for name, fn in tests:
        fn()
        print("PASS", name, flush=True)
    print(f"All {len(tests)} regressions passed in {time.perf_counter()-t0:.2f}s")
