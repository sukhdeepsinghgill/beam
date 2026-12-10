"""Power spectrum multipoles P_0, P_2, P_4 of a real-space field, supporting
both standard continuum Yamamoto normalization and exact discrete 3x3 Legendre
deconvolution (eliminating low-k / Nyquist-corner P0 -> P2, P4 leakage)."""
from dataclasses import dataclass

import numpy as np

from . import io
from ._lib import lib, resolve_threads


@dataclass
class PowerResult:
    k: np.ndarray
    P0: np.ndarray
    P2: np.ndarray
    P4: np.ndarray
    nmodes: np.ndarray
    edges: np.ndarray
    header: dict

    def save(self, path):
        np.savetxt(
            path,
            np.c_[self.k, self.P0, self.P2, self.P4, self.nmodes],
            header="k  P0  P2  P4  nmodes",
        )


def fft_planes(arr, p0, p1, nthreads=None):
    """F(ix, iy, p) for planes p0..p1 as a complex128 array [p1-p0+1, N1, N2]."""
    arr, is32 = io.as_c_field(arr)
    n1, n2, n3 = arr.shape
    A = np.empty((p1 - p0 + 1, n1, n2), dtype=np.complex128)
    rc = lib.blm_fft_planes(
        arr.ctypes.data, is32, n1, n2, n3, p0, p1, A, resolve_threads(nthreads)
    )
    if rc != 0:
        raise RuntimeError(f"blm_fft_planes failed (code {rc})")
    return A


def power_spectrum(field, nbins=30, k_min=None, k_max=None, spacing="log", edges=None,
                   Lbox=None, nthreads=None, max_mem_gb=4.0, norm="continuum", save=None):
    """Spherically binned P_0, P_2, P_4 (line of sight = z).

    norm : 'continuum' (default: standard (2l+1)/N_modes estimator) or
           'exact_discrete' (inverts the exact discrete 3x3 Legendre coupling
           matrix per k-bin so an isotropic field has zero P_2, P_4 leakage
           even on sparse low-k shells and box corners).
    """
    if norm not in ("continuum", "exact_discrete"):
        raise ValueError("norm must be 'continuum' or 'exact_discrete'")
    arr, hdr = io.load_any(field, Lbox)
    arr, _ = io.as_c_field(arr)
    n1, n2, n3 = arr.shape
    L = (hdr["L1"], hdr["L2"], hdr["L3"])
    kf = 2 * np.pi / max(L)
    kny = np.pi * min(n1 / L[0], n2 / L[1], n3 / L[2])
    if edges is None:
        lo = kf if k_min is None else k_min
        hi = kny if k_max is None else k_max
        if spacing == "log":
            if lo <= 0:
                raise ValueError("log spacing needs k_min > 0")
            edges = np.geomspace(lo, hi, nbins + 1)
        else:
            edges = np.linspace(lo, hi, nbins + 1)
    edges = np.ascontiguousarray(edges, dtype=np.float64)
    nb = len(edges) - 1
    sums = np.zeros((nb, 3), dtype=np.float64)
    ksum = np.zeros(nb, dtype=np.float64)
    cnt = np.zeros(nb, dtype=np.float64)
    leg_mat = np.zeros((nb, 5), dtype=np.float64) if norm == "exact_discrete" else None
    nth = resolve_threads(nthreads)
    kzmax = min(edges[-1], np.pi * n3 / L[2])
    ptop = min(n3 // 2, int(np.floor(kzmax * L[2] / (2 * np.pi))) + 1)
    per = max(1, int(max_mem_gb * 1e9 / (16.0 * n1 * n2)))

    for p0 in range(0, ptop + 1, per):
        p1 = min(ptop, p0 + per - 1)
        A = fft_planes(arr, p0, p1, nth)
        if p0 == 0:
            A[0, 0, 0] = 0.0
        rc = lib.blm_power_accum(
            A, n1, n2, n3, p0, p1, L[0], L[1], L[2], nb, edges,
            sums, ksum, cnt,
            leg_mat.ctypes.data if leg_mat is not None else None,
            nth,
        )
        if rc != 0:
            raise RuntimeError(f"blm_power_accum failed (code {rc})")
        del A

    with np.errstate(divide="ignore", invalid="ignore"):
        k_mean = ksum / cnt
        if norm == "continuum":
            P0 = sums[:, 0] / cnt
            P2 = sums[:, 1] / cnt
            P4 = sums[:, 2] / cnt
        else:
            P0 = np.full(nb, np.nan)
            P2 = np.full(nb, np.nan)
            P4 = np.full(nb, np.nan)
            for b in range(nb):
                if cnt[b] <= 0:
                    continue
                s0 = cnt[b]
                s2, s4, s22, s24, s44 = leg_mat[b]
                M = np.array([
                    [s0, s2, s4],
                    [s2, s22, s24],
                    [s4, s24, s44],
                ], dtype=np.float64)
                rhs = np.array([sums[b, 0], sums[b, 1] / 5.0, sums[b, 2] / 9.0], dtype=np.float64)
                if np.linalg.cond(M) < 1e10:
                    sol = np.linalg.solve(M, rhs)
                    P0[b], P2[b], P4[b] = sol[0], sol[1], sol[2]
                else:
                    P0[b] = sums[b, 0] / s0

    res = PowerResult(
        k=k_mean, P0=P0, P2=P2, P4=P4, nmodes=cnt, edges=edges, header=dict(hdr)
    )
    if save:
        res.save(save)
    return res


def ng_power_correction(N, Lbox, n=-1.0, A=1.0, fnl=0.1, pk=None, nthreads=None):
    """O(fnl^2) term of the real-space power spectrum on the grid."""
    import scipy.fft as sfft
    from .field import _kgrid_axes

    N = io._normalise_shape(N)
    L = io._normalise_box(Lbox)
    V = L[0] * L[1] * L[2]
    ntot = float(N[0]) * N[1] * N[2]
    nth = resolve_threads(nthreads)
    kx, ky, kz = _kgrid_axes(N, L)
    k = np.sqrt(kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        P = pk(k) if pk is not None else A * k ** n
    P = np.where(k > 0, P, 0.0)
    xi = sfft.irfftn(P, s=N, workers=nth) * (ntot / V)
    P22 = 2.0 * fnl ** 2 * sfft.rfftn(xi * xi, workers=nth).real * (V / ntot)
    kf = 2 * np.pi / max(L)
    kny = np.pi * min(N[0] / L[0], N[1] / L[1], N[2] / L[2])
    e = np.linspace(0.5 * kf, kny, 200)
    idx = np.digitize(k.ravel(), e) - 1
    ok = (idx >= 0) & (idx < len(e) - 1)
    c = np.bincount(idx[ok], minlength=len(e) - 1).astype(float)
    kk = np.bincount(idx[ok], weights=k.ravel()[ok], minlength=len(e) - 1)
    pp = np.bincount(idx[ok], weights=P22.ravel()[ok], minlength=len(e) - 1)
    good = c > 0
    kk, pp = kk[good] / c[good], pp[good] / c[good]
    return lambda q: np.interp(q, kk, pp)
