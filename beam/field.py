"""Non-Gaussian redshift-space test fields with an analytic leading-order bispectrum.

    delta_G : Gaussian, P(k) = A k^n
    delta^r = delta_G + fnl (delta_G^2 - <delta_G^2>)          (real space)
    Delta^s(k) = (1 + beta mu_k^2) Delta^r(k),  mu_k = k_z/k   (linear RSD)

Seed-identical to BARBIE2's ``generate_field`` so head-to-head comparisons use
the exact same realization bit-for-bit.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.fft as sfft

from . import io
from ._lib import resolve_threads


def _kgrid_axes(N, L):
    kx = 2 * np.pi * np.fft.fftfreq(N[0], d=L[0] / N[0])
    ky = 2 * np.pi * np.fft.fftfreq(N[1], d=L[1] / N[1])
    kz = 2 * np.pi * np.fft.rfftfreq(N[2], d=L[2] / N[2])
    return kx, ky, kz


def generate_field(path=None, N=128, Lbox=300.0, n=-1.0, A=1.0, fnl=0.1, beta=0.0,
                   seed=1, dtype="f4", pk=None, nthreads=None, return_field=False):
    """Generate a non-Gaussian redshift-space field and optionally write it to `path`."""
    N = io._normalise_shape(N)
    L = io._normalise_box(Lbox)
    nth = resolve_threads(nthreads)
    rdt = np.float32 if dtype in ("f4", np.float32, "float32") else np.float64
    V = L[0] * L[1] * L[2]
    ntot = float(N[0]) * N[1] * N[2]

    seeds = np.random.SeedSequence(seed).spawn(N[0])
    w = np.empty(N, dtype=rdt)

    def fill(i):
        w[i] = np.random.default_rng(seeds[i]).standard_normal((N[1], N[2]), dtype=rdt)

    with ThreadPoolExecutor(nth) as ex:
        list(ex.map(fill, range(N[0])))

    F = sfft.rfftn(w, workers=nth, overwrite_x=True)
    del w
    kx, ky, kz = _kgrid_axes(N, L)
    kperp2 = ky[:, None] ** 2
    kz2 = kz[None, :] ** 2
    for i in range(N[0]):
        k2 = kx[i] ** 2 + kperp2 + kz2
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.sqrt(k2)
            P = pk(k) if pk is not None else A * k ** n
        P = np.where(k2 > 0, P, 0.0)
        F[i] *= np.sqrt(P * ntot / V).astype(rdt)
    d = sfft.irfftn(F, s=N, workers=nth, overwrite_x=True)
    del F

    sigma2 = (
        float(np.mean(d.astype(np.float64) ** 2))
        if ntot < 2e8
        else float(sum(np.sum(d[i].astype(np.float64) ** 2) for i in range(N[0])) / ntot)
    )
    if fnl != 0.0:
        for i in range(N[0]):
            d[i] += rdt(fnl) * (d[i] * d[i] - rdt(sigma2))
    if beta != 0.0:
        F = sfft.rfftn(d, workers=nth, overwrite_x=True)
        del d
        for i in range(N[0]):
            k2 = kx[i] ** 2 + kperp2 + kz2
            with np.errstate(divide="ignore", invalid="ignore"):
                mu2 = np.where(k2 > 0, kz2 / k2, 0.0)
            F[i] *= (1.0 + beta * mu2).astype(rdt)
        d = sfft.irfftn(F, s=N, workers=nth, overwrite_x=True)
        del F
    d = np.ascontiguousarray(d, dtype=rdt)

    meta = dict(
        fnl=float(fnl),
        n=None if pk is not None else float(n),
        A=None if pk is not None else float(A),
        beta=float(beta),
        seed=int(seed),
        sigma_G=float(np.sqrt(sigma2)),
        generator="beam.generate_field",
        model="delta = dG + fnl (dG^2 - <dG^2>), linear RSD along z",
    )
    if path is not None:
        hdr = io.write_field(path, d, L, **meta)
    else:
        hdr = dict(
            meta, N1=N[0], N2=N[1], N3=N[2], L1=L[0], L2=L[1], L3=L[2],
            dtype="f4" if rdt is np.float32 else "f8",
        )
    return (d, hdr) if return_field else hdr
