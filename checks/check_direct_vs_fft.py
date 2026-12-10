"""Compare beam (FFT ring estimator) with the direct triangle-search estimator (beam.direct).
    python3 check_direct_vs_fft.py        (a few minutes; N up to 32)
"""
import sys, time, numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import beam as blm
from beam.direct import direct_blm

def run(shape, L, rings, nk, nmu, nt, rep, seed):
    rng = np.random.default_rng(seed)
    g = rng.standard_normal(shape)
    field = g + 0.4 * (g * g - 1)                    # mildly non-Gaussian
    N = shape[0]
    st = blm.Setup(shape, L, rings=rings, k_min=0, k_max=N / 3, nk=nk, nmu=nmu, nt=nt,
                   lmax=6, representative=rep, nthreads=4)
    t0 = time.time()
    r = blm.bispectrum_multipoles(field, st, Lbox=L, precision="f64", nthreads=4)
    t1 = time.time()
    d = direct_blm(field, L, st.ring_lo, st.ring_hi, st.k_edges_grid, st.mu_edges, st.t_edges,
                   lmax=6, representative=rep, pmax=st.pmax)
    t2 = time.time()
    ntri_ok = np.array_equal(np.rint(r.ntri), np.rint(d["ntri"]))
    den_err = np.abs(r.den - d["den"]).max() / np.abs(d["den"]).max()
    num_err = np.abs(r.num - d["num"]).max() / np.abs(d["num"]).max()
    a, b = r.blm, d["blm"]
    both = np.isfinite(a) & np.isfinite(b)
    scale = np.nanmax(np.abs(b[..., 0]))
    blm_err = np.abs(a[both] - b[both]).max() / scale
    nan_mismatch = int(np.count_nonzero(np.isfinite(a) != np.isfinite(b)))
    ncells = len(d["cells"]["n"])
    print(f"{str(shape):14s} {rep:12s} cells={ncells:7d} triangles={int(d['ntri'].sum()):10d} "
          f"ntri_equal={ntri_ok} den={den_err:.1e} num={num_err:.1e} blm={blm_err:.1e} "
          f"NaN-pattern-diffs={nan_mismatch}  (beam {t1-t0:.2f}s, direct {t2-t1:.1f}s)")
    return nan_mismatch, a, b, r

if __name__ == "__main__":
    out = []
    out.append(run((16, 16, 16), 100.0, blm.rings_linear(16 / 3, 5), 4, 5, 5, "triangle_rms", 1))
    out.append(run((24, 24, 24), 300.0, blm.rings_doubling(8.0, per_block=3), 5, 6, 6, "triangle_rms", 2))
    out.append(run((24, 24, 24), 300.0, blm.rings_doubling(8.0, per_block=3), 5, 6, 6, "midpoint", 2))
    out.append(run((24, 24, 30), (300.0, 300.0, 375.0), blm.rings_linear(8.0, 8), 5, 6, 6, "triangle_rms", 3))
    out.append(run((32, 32, 32), 215.0, blm.rings_doubling(32 / 3, per_block=4), 6, 8, 8, "triangle_rms", 4))

    # NaN-pattern differences: are they all elements with no angular support?
    for (nm, a, b, r) in out:
        diff = np.isfinite(a) != np.isfinite(b)
        rel = r.relative_support[diff]
        print("NaN-pattern elements: max relative support = %.1e (beam NaN: %d, direct NaN: %d);"
              " max |B| difference on well-conditioned elements (support > 1e-6): %.1e" % (
              np.nanmax(rel) if rel.size else 0, int(np.sum(diff & ~np.isfinite(a))),
              int(np.sum(diff & ~np.isfinite(b))),
              np.nanmax(np.abs(a - b)[(r.relative_support > 1e-6) & np.isfinite(a) & np.isfinite(b)])
              / np.nanmax(np.abs(b[..., 0]))))
