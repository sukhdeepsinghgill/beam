"""Check binning weights: grid-by-grid triangle search vs beam FFT-exact theory."""
import sys, numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import beam as blm
from beam import weights as bw

def compare(shape, L, rings, nk, nb, rep, n=-2.0, beta=1.0):
    N = shape[0]
    st = blm.Setup(shape, L, rings=rings, k_min=0, k_max=N / 3, nk=nk, nmu=nb, nt=nb, lmax=6,
                   representative=rep, nthreads=4)
    ex = blm.theory_multipoles(st, fnl=1.0, n=n, beta=beta, cell_average="exact", precision="f64", nthreads=4)
    rp = blm.theory_multipoles(st, fnl=1.0, n=n, beta=beta, cell_average="representative", nthreads=4)
    d = bw.cell_weights_direct(shape, L, st.ring_lo, st.ring_hi, st.k_edges_grid, st.mu_edges,
                               st.t_edges, 6, rep, n, beta, pmax=st.pmax)
    def err(a, b):
        ok = np.isfinite(a) & np.isfinite(b) & (ex.relative_support > 1e-6)
        return np.max(np.abs(a[ok] - b[ok])) / np.nanmax(np.abs(b[..., 0]))
    w = d["w_cell"][d["good"]]
    print(f"{str(shape):13s} {rep:12s} cells={len(w):6d}  B_exact: direct vs beam FFT {err(d['B_exact'], ex.blm):.1e}"
          f"   B_rep: direct vs beam {err(d['B_rep'], rp.blm):.1e}"
          f"   per-cell w=B_rep/B_exact: median {np.median(w):.3f}, 5-95% [{np.percentile(w,5):.3f}, {np.percentile(w,95):.3f}]")

compare((24, 24, 24), 215.0, blm.rings_doubling(8.0, per_block=3), 4, 6, "triangle_rms")
compare((24, 24, 24), 215.0, blm.rings_doubling(8.0, per_block=3), 4, 6, "midpoint")
compare((24, 24, 30), (215.0, 215.0, 268.75), blm.rings_linear(8.0, 6), 4, 6, "triangle_rms")
compare((32, 32, 32), 215.0, blm.rings_doubling(32 / 3, per_block=4), 4, 6, "triangle_rms", n=-1.0, beta=0.5)

# continuum integral against a brute-force dense quadrature
k1, mu, t = 2.1, 0.8, 0.7
a = bw.continuum_blm(k1, mu, t, 6, -2.0, 1.0)
b = bw.continuum_blm(k1, mu, t, 6, -2.0, 1.0, nx=200, nphi=400)
print("continuum B_lm: 24x48 vs 200x400 quadrature, max rel diff %.1e" % (np.abs(a - b).max() / np.abs(b).max()))
# beta = 0: only the monopole survives and equals 2 fNL (P1P2+P2P3+P3P1) * sqrt(4pi) * sqrt(1/4pi)
c = bw.continuum_blm(k1, mu, t, 6, -2.0, 0.0)
k3 = k1 * np.sqrt(1 - 2 * t * mu + t * t)
P = lambda k: k ** -2.0
print("beta=0 monopole: %.12f expected %.12f; max |higher multipoles| %.1e" % (
      c[0], 2 * (P(k1) * P(t * k1) + P(t * k1) * P(k3) + P(k3) * P(k1)), np.abs(c[1:]).max()))
# weights are independent of fNL and A
st = blm.Setup(24, 215.0, rings=blm.rings_doubling(8.0, per_block=3), k_max=8, nk=4, nmu=6, nt=6, nthreads=4)
print("weights change when (fNL, A) = (1, 1) -> (0.37, 2.5): %.1e" % bw.check_weight_invariance(st))
