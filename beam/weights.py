"""Binning weights for the bispectrum multipoles B_l^m(k1, mu, t) — analytic, no field.

The estimator bins triangles twice (Gill & Bharadwaj 2025, Sec. III C):

  step 1  a CELL = three annular rings (r1, r2, r3) on three planes (n1, n2, n3).
          All closed triangles of the cell are averaged together.  Their sizes and
          shapes differ (wide rings => very different triangles), but the cell is
          then placed at ONE representative triangle (mean ring radius /
          rms triangle) to get k1, mu, t and the orientation p-hat.
  step 2  cells are combined into (k1, mu, t) bins with weights Re Y_lm N_tri.

Three analytic predictions for the same bins:

  B_exact  grid-by-grid: the model bispectrum is evaluated for EVERY closed
           triangle of every cell and averaged (what the estimator measures on
           average, both binning steps included).  Computed exactly with
           beam (cell_average="exact"); `cell_weights_direct` does the same by
           explicit triangle search for small grids, as a check.
  B_rep    the model at each cell's representative triangle, binned like the
           data ([B]_d of the paper: step 2 only).
  B_c      continuum multipoles at the bin's mean (k1, mu, t):
           sqrt((2l+1)/4pi) Int Y_lm^* B dOmega  ([B]_c of the paper).

Multiplicative correction weights (multiply the measured B_lm by them):

  W_cell = B_rep   / B_exact   removes step-1 (ring/plane cell) binning
  W_disc = B_c     / B_rep     removes step-2 (discreteness) binning; this is
                               1 / w of the paper's Eq. (17), w = [B]_d/[B]_c
  W_tot  = B_c     / B_exact = W_cell * W_disc

and additive versions D_* = target - source (better behaved where a multipole
crosses zero, where every ratio is ill-defined).

The weights do not depend on f_NL or on the power-spectrum amplitude A (both
cancel in every ratio; `check_weight_invariance` verifies it).  They depend on
the geometry (grid, rings, bins, representative) and on the model shape
(spectral index n, RSD beta).  They are computed once and cached on disk, and
then applied to any number of realisations.
"""
import hashlib
import json
import os

import numpy as np
from scipy.special import sph_harm_y

from . import direct as de

__all__ = ["model_bispectrum", "continuum_blm", "binning_weights", "apply_weights",
           "cell_weights_direct", "binned_from_cells", "check_weight_invariance"]


# ---------------------------------------------------------------------------
# Model:  B^s = 2 fNL [P1P2 + P2P3 + P3P1] (1+b mu1^2)(1+b mu2^2)(1+b mu3^2)
# ---------------------------------------------------------------------------
def _pk(k, n, A):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(k > 0, A * np.abs(k) ** n, 0.0)


def model_bispectrum(k1, k2, k3, mu1, mu2, mu3, n=-2.0, beta=1.0, fnl=1.0, A=1.0):
    """Tree-level bispectrum of the quadratic local non-Gaussian field with linear
    Kaiser RSD (paper Eqs. 19-21). k in physical units."""
    P1, P2, P3 = _pk(k1, n, A), _pk(k2, n, A), _pk(k3, n, A)
    rsd = (1 + beta * mu1 ** 2) * (1 + beta * mu2 ** 2) * (1 + beta * mu3 ** 2)
    return 2.0 * fnl * (P1 * P2 + P2 * P3 + P3 * P1) * rsd


def _model_from_vectors(kf, n, beta, fnl=1.0, A=1.0):
    """f(ka, kb, kc) for direct_estimator.enumerate_cells (vectors in kf units)."""
    def f(ka, kb, kc):
        out = []
        for v in (ka, kb, kc):
            k = np.sqrt((v * v).sum(1))
            out.append((k * kf, np.where(k > 0, v[:, 2] / np.where(k > 0, k, 1), 0.0)))
        (k1, m1), (k2, m2), (k3, m3) = out
        return model_bispectrum(k1, k2, k3, m1, m2, m3, n, beta, fnl, A)
    return f


# ---------------------------------------------------------------------------
# Continuum multipoles [B]_c
# ---------------------------------------------------------------------------
def continuum_blm(k1, mu, t, lmax=6, n=-2.0, beta=1.0, fnl=1.0, A=1.0, nx=24, nphi=48):
    """sqrt((2l+1)/4pi) Int Y*_lm(p) B^s(p, k1, mu, t) dOmega for arrays k1, mu, t.

    The orientation dependence is a polynomial of degree <= 6 in the components
    of p-hat, so Gauss-Legendre in cos(theta) (nx = 24) and a uniform phi grid
    (nphi = 48) give the integral to machine precision for lmax <= 16.
    Returns array [..., nlm] in the beam (l, m) order.
    """
    k1, mu, t = np.broadcast_arrays(np.asarray(k1, float), np.asarray(mu, float), np.asarray(t, float))
    shp = k1.shape
    k1, mu, t = k1.ravel(), mu.ravel(), t.ravel()
    x, wx = np.polynomial.legendre.leggauss(nx)
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    X, PH = np.meshgrid(x, phi, indexing="ij")
    W = (wx[:, None] * np.full(nphi, 2 * np.pi / nphi)[None, :]).ravel()
    pz = X.ravel()
    px = np.sqrt(1 - pz * pz) * np.cos(PH.ravel())
    th = np.arccos(pz)
    ph = PH.ravel()
    s = np.sqrt(np.clip(1 - mu * mu, 0, None))
    k3f = np.sqrt(np.clip(1 - 2 * t * mu + t * t, 0, None))
    m1 = pz[None, :] * np.ones_like(mu)[:, None]
    m2 = -mu[:, None] * pz[None, :] + s[:, None] * px[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        m3 = -((1 - t * mu)[:, None] * pz[None, :] + (t * s)[:, None] * px[None, :]) / k3f[:, None]
    m3 = np.nan_to_num(m3)
    B = model_bispectrum(k1[:, None], (t * k1)[:, None], (k3f * k1)[:, None], m1, m2, m3, n, beta, fnl, A)
    out = []
    for l in range(0, lmax + 1, 2):
        for m in range(l + 1):
            Y = sph_harm_y(l, m, th, ph)
            out.append(np.sqrt((2 * l + 1) / (4 * np.pi)) * (B * (np.conj(Y) * W)[None, :]).sum(1).real)
    return np.stack(out, axis=-1).reshape(shp + (len(out),))


# ---------------------------------------------------------------------------
# Bin-level weights from beam (FFT-exact cell averages)
# ---------------------------------------------------------------------------
def _geometry_hash(setup, n, beta, extra=""):
    h = hashlib.sha256()
    for a in (np.asarray(setup.N), np.asarray(setup.L), setup.ring_lo, setup.ring_hi,
              setup.k_edges_grid, setup.mu_edges, setup.t_edges):
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    h.update(json.dumps([setup.lmax, setup.representative, float(n), float(beta), extra]).encode())
    return h.hexdigest()[:16]


def _ratio(num, den, rel=1e-8):
    """num/den, NaN where |den| is negligible (a multipole crossing zero)."""
    scale = np.nanmax(np.abs(den), axis=(0, 1, 2), keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = num / den
    return np.where(np.abs(den) > rel * scale, r, np.nan)


def binning_weights(setup, n=-2.0, beta=1.0, cache_dir=None, nthreads=4, verbose=True):
    """Weights for every (k1, mu, t, l, m) bin of `setup` (a beam.Setup).

    Computed once per (geometry, n, beta) and cached in `cache_dir` (if given).
    Returns a dict of arrays [nk, nmu, nt, nlm]:
      B_exact, B_rep, B_c, W_cell, W_disc, W_tot, D_cell, D_disc, D_tot,
    and the bin coordinates k1, mu, t (triangle-weighted means).
    """
    from .bispectrum import theory_multipoles
    path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"binning_weights_{_geometry_hash(setup, n, beta)}.npz")
        if os.path.exists(path):
            if verbose:
                print("binning weights: loaded from cache", os.path.basename(path))
            with np.load(path) as z:
                return {k: z[k] for k in z.files}
    # f_NL = A = 1: the weights are ratios and do not depend on them
    th_ex = theory_multipoles(setup, fnl=1.0, n=n, A=1.0, beta=beta, cell_average="exact",
                                  precision="f64", nthreads=nthreads)
    th_rp = theory_multipoles(setup, fnl=1.0, n=n, A=1.0, beta=beta,
                                  cell_average="representative", nthreads=nthreads)
    B_exact, B_rep = th_ex.blm, th_rp.blm
    k1, mu, t = th_rp.k1, th_rp.mu, th_rp.t
    ok = np.isfinite(k1)
    B_c = np.full_like(B_rep, np.nan)
    B_c[ok] = continuum_blm(k1[ok], mu[ok], t[ok], setup.lmax, n, beta)
    out = dict(B_exact=B_exact, B_rep=B_rep, B_c=B_c, k1=k1, mu=mu, t=t, ntri=th_rp.ntri,
               W_cell=_ratio(B_rep, B_exact), W_disc=_ratio(B_c, B_rep), W_tot=_ratio(B_c, B_exact),
               D_cell=B_rep - B_exact, D_disc=B_c - B_rep, D_tot=B_c - B_exact,
               relative_support=th_rp.relative_support,
               n=np.float64(n), beta=np.float64(beta))
    if path:
        np.savez(path, **out)
        if verbose:
            print("binning weights: computed and cached ->", os.path.basename(path))
    return out


def apply_weights(blm_values, weights, kind="tot", additive=False, fnl=1.0, A=1.0):
    """Correct measured multipoles.

    kind = 'cell' (remove ring/plane cell binning), 'disc' (remove the paper's
    discreteness effect) or 'tot' (both: compare with the continuum theory).
    Multiplicative by default; additive=True adds the model offsets D_*
    (scaled by fnl * A^2, the model normalisation the offsets were computed with).
    """
    if additive:
        return blm_values + fnl * A * A * weights["D_" + kind]
    return blm_values * weights["W_" + kind]


def check_weight_invariance(setup, n=-2.0, beta=1.0, nthreads=4):
    """Return max relative change of the weights when f_NL and A are changed."""
    from .bispectrum import theory_multipoles
    res = []
    for fnl, A in ((1.0, 1.0), (0.37, 2.5)):
        ex = theory_multipoles(setup, fnl=fnl, n=n, A=A, beta=beta, cell_average="exact",
                                   precision="f64", nthreads=nthreads).blm
        rp = theory_multipoles(setup, fnl=fnl, n=n, A=A, beta=beta,
                                   cell_average="representative", nthreads=nthreads).blm
        res.append(_ratio(rp, ex))
    a, b = res
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[ok] - b[ok]) / np.maximum(1e-300, np.abs(a[ok]))))


# ---------------------------------------------------------------------------
# Grid-by-grid per-cell weights (explicit closed-triangle search, small grids)
# ---------------------------------------------------------------------------
def cell_weights_direct(N, L, ring_lo, ring_hi, k_edges_grid, mu_edges, t_edges, lmax=6,
                        representative="triangle_rms", n=-2.0, beta=1.0, pmax=None):
    """Per-cell model average over all closed triangles (grid by grid) versus the
    model at the cell representative.  Returns dict with per-cell arrays
    (key, n_tri, B_cell_exact, B_cell_rep, w_cell = B_rep/B_exact, k1, mu, t,
    ring widths) and the binned B_exact, B_rep for comparison with beam.
    """
    Lv = (float(L),) * 3 if np.ndim(L) == 0 else tuple(float(x) for x in L)
    Nv = (int(N),) * 3 if np.ndim(N) == 0 else tuple(int(x) for x in N)
    ratio = Lv[0] / Lv[2]
    if pmax is None:
        n3 = Nv[2]
        p_ny = n3 // 2 - 1 if n3 % 2 == 0 else (n3 - 1) // 2
        pmax = min(p_ny, max(0, int(np.ceil(float(k_edges_grid[-1]) / ratio - 1e-12)) - 1))
    grid = de.ModeGrid(Nv, Lv, ring_lo, ring_hi, pmax)
    f = _model_from_vectors(grid.kf, n, beta)
    cells = de.enumerate_cells(grid, per_triangle=[f])
    geo = de.cell_geometry(cells, grid, lmax, representative)
    B_exact_cell = cells["extra"][:, 0] / cells["n"]
    # model at the representative triangle: sides K (kf units), LOS components kpar
    K = geo["K"]
    with np.errstate(divide="ignore", invalid="ignore"):
        mus = np.where(K > 0, geo["kpar"] / K, 0.0)
    B_rep_cell = model_bispectrum(K[:, 0] * grid.kf, K[:, 1] * grid.kf, K[:, 2] * grid.kf,
                                  mus[:, 0], mus[:, 1], mus[:, 2], n, beta)
    binned = binned_from_cells(geo, cells["n"], dict(exact=B_exact_cell, rep=B_rep_cell),
                               np.asarray(k_edges_grid, float) * grid.kf, mu_edges, t_edges, lmax)
    r = cells["key"][:, :3]
    # ring widths by internal ring label (label 0 = origin ring, width 0)
    width = np.concatenate([[0.0], np.asarray(ring_hi) - np.asarray(ring_lo)])[grid.ring_raw]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = B_rep_cell / B_exact_cell
    return dict(key=cells["key"], n_tri=cells["n"], B_cell_exact=B_exact_cell,
                B_cell_rep=B_rep_cell, w_cell=w, k1=geo["k1"], mu=geo["mu"], t=geo["t"],
                good=geo["good"], max_ring_width=width[r].max(axis=1),
                **{"B_" + k: v for k, v in binned.items()})


def binned_from_cells(geo, ntri, cell_B, k_edges, mu_edges, t_edges, lmax):
    """Bin per-cell model values exactly like the estimator (Y weights x N_tri)."""
    ells, _ = de.ells_ms(lmax)
    pref = np.sqrt((2 * ells + 1) / (4 * np.pi))
    out = {}
    for name, B in cell_B.items():
        num, den, nt = de.bin_cells(geo, B * ntri, ntri, np.asarray(k_edges, float),
                                    np.asarray(mu_edges, float), np.asarray(t_edges, float))
        floor = nt[..., None] * (64 * np.finfo(float).eps) ** 2 * (2 * ells + 1) / (4 * np.pi)
        with np.errstate(divide="ignore", invalid="ignore"):
            b = pref * num / den
        b[~(den > floor)] = np.nan
        out[name] = b
    return out
