"""Geometry of the bispectrum multipole estimator: rings, modes, single-pass
real triangle counter, cost-optimal smooth FFT grid ladder, LPT heaviest-first
plane schedule, active shape-bin map, and persistent Setup disk caching."""
import warnings

import numpy as np

from . import io
from ._lib import lib, resolve_threads

SETUP_CACHE_VERSION = 3
ANGULAR_WEIGHT_CONVENTION = "equal-side-permutation-average-v1"


# ----------------------------------------------------------------------------
# Ring helpers (edges in grid units, i.e. units of fundamental kf = 2*pi/L1)
# ----------------------------------------------------------------------------
def _validate_ring_helper(k_max, n_rings, k_start=0.0):
    if not np.isfinite(k_max) or not np.isfinite(k_start) or not 0 <= k_start < k_max:
        raise ValueError("ring range must satisfy finite 0 <= k_start < k_max")
    if isinstance(n_rings, (bool, np.bool_)) or not isinstance(n_rings, (int, np.integer)) or n_rings < 1:
        raise ValueError("number of rings must be a positive integer")


def rings_linear(k_max, n_rings, k_start=0.0):
    """n_rings rings of equal width from k_start to k_max. Returns (lo, hi)."""
    _validate_ring_helper(k_max, n_rings, k_start)
    e = np.linspace(k_start, k_max, n_rings + 1)
    return e[:-1].copy(), e[1:].copy()


def rings_log(k_max, n_rings, k_start=1.0):
    """Log-spaced rings from k_start to k_max, preceded by [0, k_start)."""
    _validate_ring_helper(k_max, n_rings, k_start)
    if k_start <= 0:
        raise ValueError("logarithmic rings need k_start > 0")
    if n_rings == 1:
        return rings_linear(k_max, 1)
    e = np.geomspace(k_start, k_max, n_rings)
    e = np.concatenate([[0.0], e])
    return e[:-1].copy(), e[1:].copy()


def rings_doubling(k_max, per_block=10, first_width=1.0):
    """Scheme of Gill & Bharadwaj (2025): width `first_width` for `per_block`
    rings, doubling after every block, clipped at k_max."""
    _validate_ring_helper(k_max, per_block)
    if not np.isfinite(first_width) or first_width <= 0:
        raise ValueError("first_width must be finite and positive")
    e = [0.0]
    r = 0
    while e[-1] < k_max:
        e.append(min(k_max, e[-1] + first_width * 2 ** (r // per_block)))
        r += 1
    e = np.array(e)
    return e[:-1].copy(), e[1:].copy()


def rings_hybrid(k_max, n_rings, min_width=1.0):
    """Smooth geometric growth from `min_width` at low k_perp to k_max."""
    _validate_ring_helper(k_max, n_rings)
    if not np.isfinite(min_width) or min_width <= 0:
        raise ValueError("min_width must be finite and positive")
    if n_rings * min_width >= k_max:
        # n_rings rings of width >= min_width cannot fit below k_max.  The ring
        # count is kept (it is part of the contract), but the user is told that
        # the rings are narrower than requested: sub-unit rings multiply the
        # number of ring triplets and the run time without adding modes.
        warnings.warn(
            f"rings_hybrid: {n_rings} rings of width >= {min_width:g} do not fit below "
            f"k_max = {k_max:g}; returning {n_rings} linear rings of width "
            f"{k_max / n_rings:.3g}. Use fewer rings (<= {int(k_max // min_width)}) "
            "or explicit edges to honour min_width.", stacklevel=2)
        return rings_linear(k_max, n_rings)
    lo_g, hi_g = 1.0, 2.0
    for _ in range(200):
        g = 0.5 * (lo_g + hi_g)
        tot = min_width * (g ** n_rings - 1) / (g - 1) if g > 1 + 1e-14 else min_width * n_rings
        if tot < k_max:
            lo_g = g
        else:
            hi_g = g
    w = min_width * g ** np.arange(n_rings)
    e = np.concatenate([[0.0], np.cumsum(w)])
    e[-1] = k_max
    return e[:-1].copy(), e[1:].copy()


def _smooth_sizes(nmax):
    """Even 2^a 3^b 5^c FFTW-friendly grid sizes up to >= nmax."""
    out = set()
    lim = 2 * nmax + 16
    a = 1
    while a <= lim:
        b = a
        while b <= lim:
            c = b
            while c <= lim:
                if c % 2 == 0 and c >= 4:
                    out.add(c)
                c *= 5
            b *= 3
        a *= 2
    return np.array(sorted(out))


def _grid_ladder(need_min, need_max, ratio):
    sizes = _smooth_sizes(need_max)
    top = int(sizes[np.searchsorted(sizes, need_max)])
    lad = [int(min(top, sizes[np.searchsorted(sizes, max(4, need_min))]))]
    while lad[-1] < top:
        target = max(lad[-1] + 1, int(np.ceil(lad[-1] * ratio)))
        if target >= top:
            lad.append(top)
        else:
            lad.append(int(sizes[np.searchsorted(sizes, target)]))
    return np.array(lad, dtype=np.int32)


def _snap_grid_tol(arr, tol=1e-12):
    """Snap values within `tol` of an exact integer to eliminate physical->grid
    scale round-off discrepancies (e.g. (5.0 * kf) / kf = 4.999999999999999)."""
    r = np.rint(arr)
    with np.errstate(invalid="ignore"):
        return np.where(np.abs(arr - r) <= tol * np.maximum(1.0, np.abs(r)), r, arr)


class Setup:
    """All data-independent geometry, reduced-grid levels, LPT plane schedule,
    and active bin tables for a bispectrum multipole measurement.

    Build once (or ``Setup.load`` from disk) and reuse across any number of
    realisations and for ``theory_multipoles``. Once the first measurement or
    theory call evaluates the bin denominators and triangle statistics, they
    are cached on this ``Setup`` instance so subsequent realisations skip
    denominator/geometry accumulation automatically!
    """

    def __init__(self, N, Lbox, rings, k_min=0.0, k_max=None, nk=20, k_spacing="linear",
                 k_edges=None, nmu=10, nt=10, mu_edges=None, t_edges=None, lmax=6,
                 units="grid", representative="triangle_rms", level_ratio=1.10,
                 nthreads=None, verbose=False, _from_cache=None):
        if _from_cache is not None:
            self._init_from_cache(_from_cache)
            return

        if not np.isfinite(level_ratio) or level_ratio <= 1:
            raise ValueError("level_ratio must be finite and greater than one")
        for name, count in (("nk", nk), ("nmu", nmu), ("nt", nt)):
            if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.N = io._normalise_shape(N)
        self.L = io._normalise_box(Lbox)
        if self.N[0] != self.N[1] or abs(self.L[0] - self.L[1]) > 1e-12 * self.L[0]:
            raise ValueError("the bispectrum estimator needs N1 == N2 and L1 == L2 "
                             "(N3 and L3 may differ)")
        if lmax < 0 or lmax % 2 or lmax > 16:
            raise ValueError("lmax must be even and between 0 and 16")
        if units not in ("grid", "physical"):
            raise ValueError("units must be 'grid' or 'physical'")
        if representative not in ("triangle_rms", "midpoint"):
            raise ValueError("representative must be 'triangle_rms' or 'midpoint'")

        self.kf = 2 * np.pi / self.L[0]
        self.ratio = self.L[0] / self.L[2]
        self.volume = self.L[0] * self.L[1] * self.L[2]
        self.lmax = int(lmax)
        self.ells = np.array([l for l in range(0, lmax + 1, 2) for m in range(l + 1)])
        self.ms = np.array([m for l in range(0, lmax + 1, 2) for m in range(l + 1)])
        self.nlm = len(self.ells)
        self.representative = representative
        self.units = units
        self.level_ratio = float(level_ratio)
        scale = 1.0 if units == "grid" else 1.0 / self.kf

        # ---- k1, mu, t bins -------------------------------------------------
        if k_edges is not None:
            ke = _snap_grid_tol(np.asarray(k_edges, dtype=np.float64) * scale)
        else:
            kmx = self.N[0] / 3.0 if k_max is None else float(_snap_grid_tol(k_max * scale))
            kmn = float(_snap_grid_tol(k_min * scale))
            if k_spacing == "log":
                if kmn <= 0:
                    raise ValueError("log k spacing needs k_min > 0")
                ke = np.geomspace(kmn, kmx, nk + 1)
            elif k_spacing == "linear":
                ke = np.linspace(kmn, kmx, nk + 1)
            else:
                raise ValueError("k_spacing must be 'linear' or 'log'")
        if ke.ndim != 1 or len(ke) < 2 or not np.all(np.isfinite(ke)) or np.any(np.diff(ke) <= 0) or ke[0] < 0:
            raise ValueError("k1 bin edges must be increasing and non-negative")
        self.k_edges_grid = np.ascontiguousarray(ke)
        self.k_edges = np.ascontiguousarray(ke * self.kf)
        self.mu_edges = np.ascontiguousarray(
            np.linspace(0.5, 1.0, nmu + 1) if mu_edges is None else np.asarray(mu_edges, float)
        )
        self.t_edges = np.ascontiguousarray(
            np.linspace(0.5, 1.0, nt + 1) if t_edges is None else np.asarray(t_edges, float)
        )
        for e in (self.mu_edges, self.t_edges):
            if e.ndim != 1 or len(e) < 2 or not np.all(np.isfinite(e)) or np.any(np.diff(e) <= 0):
                raise ValueError("mu and t bin edges must be increasing")
        self.nk, self.nmu, self.nt = len(ke) - 1, len(self.mu_edges) - 1, len(self.t_edges) - 1
        kmax_g = float(ke[-1])

        # ---- planes ---------------------------------------------------------
        n3 = self.N[2]
        p_ny = n3 // 2 - 1 if n3 % 2 == 0 else (n3 - 1) // 2
        pmax = int(np.ceil(kmax_g / self.ratio - 1e-12)) - 1
        if pmax > p_ny:
            warnings.warn("k_max exceeds the Nyquist limit along the line of sight; "
                          "planes are truncated there.")
            pmax = p_ny
        self.pmax = max(pmax, 0)

        # ---- rings and modes ------------------------------------------------
        lo = _snap_grid_tol(np.atleast_1d(np.asarray(rings[0], dtype=np.float64)) * scale)
        hi = _snap_grid_tol(np.atleast_1d(np.asarray(rings[1], dtype=np.float64)) * scale)
        if lo.shape != hi.shape or lo.ndim != 1 or len(lo) == 0:
            raise ValueError("rings must be (lo, hi) with two 1-D arrays of equal length")
        if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)) or np.any(hi <= lo) or np.any(lo < 0):
            raise ValueError("every ring needs 0 <= lo < hi")
        order = np.argsort(lo)
        lo, hi = lo[order], hi[order]
        if np.any(lo[1:] < hi[:-1] - 1e-12):
            raise ValueError("rings overlap")
        mlim = self.N[0] // 2 - 1 if self.N[0] % 2 == 0 else (self.N[0] - 1) // 2
        keep = lo < kmax_g - 1e-13
        if not np.all(keep):
            if verbose:
                print(f"beam: dropping {np.count_nonzero(~keep)} ring(s) starting beyond k_max")
            lo, hi = lo[keep], hi[keep]
        if len(lo) == 0:
            raise ValueError("no ring lies below k_max")
        self.ring_lo, self.ring_hi = lo.copy(), hi.copy()

        R = int(min(mlim, np.ceil(hi.max())))
        if hi.max() > mlim + 1 and verbose:
            print("beam: rings reach beyond the Nyquist limit; modes are cut there")
        ax = np.arange(-R, R + 1)
        UX, UY = np.meshgrid(ax, ax, indexing="ij")
        U2 = (UX * UX + UY * UY).ravel()
        UX, UY = UX.ravel(), UY.ravel()
        rad = np.sqrt(U2.astype(np.float64))
        rid = np.searchsorted(lo, rad, side="right") - 1
        ok = (rid >= 0) & (rad < hi[np.clip(rid, 0, len(hi) - 1)])
        rid = np.where(ok, rid + 1, -1)
        has_origin = bool(np.any(ok & (U2 == 0)))
        rid[(U2 == 0) & ok] = 0
        sel = rid >= 0
        UX, UY, U2, rid = UX[sel], UY[sel], U2[sel], rid[sel]
        o = np.lexsort((UY, UX, rid))
        UX, UY, U2, rid = UX[o], UY[o], U2[o], rid[o]
        present = np.unique(rid)
        if len(present) == 0:
            raise ValueError("rings contain no modes on this grid")
        remap = -np.ones(len(lo) + 1, dtype=np.int64)
        remap[present] = np.arange(len(present))
        rid = remap[rid]
        self.has_origin = has_origin
        self.nring = len(present)
        self.ring_user_index = np.where(present == 0, -1, present - 1) if has_origin else present - 1
        self.ux = np.ascontiguousarray(UX, dtype=np.int32)
        self.uy = np.ascontiguousarray(UY, dtype=np.int32)
        self.u2 = np.ascontiguousarray(U2, dtype=np.float64)
        self.nmode = len(UX)
        self.rstart = np.ascontiguousarray(
            np.searchsorted(rid, np.arange(self.nring + 1)), dtype=np.int64
        )
        self.ring_nmodes = np.diff(self.rstart)
        rs = self.rstart
        self.ring_rmin = np.array([np.sqrt(self.u2[rs[i]:rs[i + 1]].min()) for i in range(self.nring)])
        self.ring_rmax = np.array([np.sqrt(self.u2[rs[i]:rs[i + 1]].max()) for i in range(self.nring)])
        self.ring_mcomp = np.array([max(np.abs(UX[rs[i]:rs[i + 1]]).max(),
                                        np.abs(UY[rs[i]:rs[i + 1]]).max())
                                    for i in range(self.nring)], dtype=np.int64)
        ui = self.ring_user_index
        self.ring_mid = np.where(ui >= 0, 0.5 * (lo[np.clip(ui, 0, None)] + hi[np.clip(ui, 0, None)]), 0.0)
        rlo = np.where(ui >= 0, lo[np.clip(ui, 0, None)], 0.0)
        self.rlo2 = np.ascontiguousarray(np.minimum(rlo, self.ring_rmin) ** 2)

        self._build_triplets(resolve_threads(nthreads))
        self._build_schedule()
        self._build_active_bins()
        self._cached_geom = None
        if verbose:
            print(self.summary())

    # ------------------------------------------------------------------
    def _build_triplets(self, nth):
        nr = self.nring
        rmin, rmax, mc = self.ring_rmin, self.ring_rmax, self.ring_mcomp
        t1, t2, t3 = [], [], []
        idx = np.arange(nr)
        for a in range(nr):
            for b in range(a + 1):
                c = idx[: b + 1]
                okc = rmin[a] <= rmax[b] + rmax[c] + 1e-9
                c = c[okc]
                if len(c):
                    t1.append(np.full(len(c), a))
                    t2.append(np.full(len(c), b))
                    t3.append(c)
        if not t1:
            raise ValueError("rings contain no candidate closed triplets")
        tr = np.stack([np.concatenate(t1), np.concatenate(t2), np.concatenate(t3)], axis=1)
        need = mc[tr[:, 0]] + mc[tr[:, 1]] + mc[tr[:, 2]] + 1
        ladder = _grid_ladder(int(need.min()), int(need.max()), self.level_ratio)
        lev = np.searchsorted(ladder, need)
        o = np.lexsort((tr[:, 2], tr[:, 1], tr[:, 0], lev))
        tr, lev = tr[o], lev[o]
        tr = np.ascontiguousarray(tr, dtype=np.int32)

        ntri = np.zeros(len(tr), dtype=np.float64)
        qs = np.zeros((len(tr), 3), dtype=np.float64)
        for g in range(len(ladder)):
            s = np.nonzero(lev == g)[0]
            if len(s) == 0:
                continue
            a, b = int(s[0]), int(s[-1] + 1)
            sub = np.ascontiguousarray(tr[a:b])
            nt_sub = np.zeros(b - a, dtype=np.float64)
            qs_sub = np.zeros((b - a, 3), dtype=np.float64)
            rc = lib.blm_setup_triplets(
                int(ladder[g]), nr, self.rstart, self.ux, self.uy, self.u2,
                b - a, sub, nth, nt_sub, qs_sub.ravel()
            )
            if rc != 0:
                raise RuntimeError(f"blm_setup_triplets failed (code {rc})")
            ntri[a:b] = np.rint(nt_sub)
            qs[a:b] = np.rint(qs_sub)

        good = ntri > 0.5
        if not np.any(good):
            raise ValueError("rings contain no closed triplets")
        tr, lev, ntri, qs = tr[good], lev[good], ntri[good], qs[good]
        q = qs / ntri[:, None]
        for c in range(3):
            q[:, c] = np.clip(q[:, c], self.ring_rmin[tr[:, c]] ** 2, self.ring_rmax[tr[:, c]] ** 2)
        e12 = tr[:, 0] == tr[:, 1]
        e23 = tr[:, 1] == tr[:, 2]
        all3 = e12 & e23
        q[all3] = q[all3].mean(axis=1, keepdims=True)
        only12 = e12 & ~e23
        q[only12, 0] = q[only12, 1] = 0.5 * (q[only12, 0] + q[only12, 1])
        only23 = e23 & ~e12
        q[only23, 1] = q[only23, 2] = 0.5 * (q[only23, 1] + q[only23, 2])
        self.triplet_q_rms = q.copy()

        if self.representative == "midpoint":
            mid = self.ring_mid
            a, b, c = mid[tr[:, 0]], mid[tr[:, 1]], mid[tr[:, 2]]
            s = np.sort(np.stack([a, b, c], axis=1), axis=1)
            closes = s[:, 2] <= s[:, 0] + s[:, 1] + 1e-12
            self.n_triplets_dropped_midpoint = int(np.count_nonzero(~closes))
            tr, lev, ntri = tr[closes], lev[closes], ntri[closes]
            q = np.stack([a, b, c], axis=1)[closes] ** 2

        if len(tr) == 0:
            raise ValueError("chosen representative leaves no closed triplets")
        used = np.unique(lev)
        relev = -np.ones(len(ladder), dtype=np.int64)
        relev[used] = np.arange(len(used))
        lev = relev[lev]
        self.levM = np.ascontiguousarray(ladder[used], dtype=np.int32)
        self.nlevel = len(used)
        self.tr = np.ascontiguousarray(tr, dtype=np.int32)
        self.tq = np.ascontiguousarray(q, dtype=np.float64)
        self.tntri = np.ascontiguousarray(ntri, dtype=np.float64)
        self.tlevel = lev
        self.ntrip = len(tr)
        self.levstart = np.ascontiguousarray(
            np.searchsorted(lev, np.arange(self.nlevel + 1)), dtype=np.int64
        )

    # ------------------------------------------------------------------
    def _build_schedule(self):
        """Build flat LPT-ordered plane triplets (tp1, tp2, tp3):
        - Ordered p1 = 0 .. pmax (HEAVIEST FIRST, eliminating hybrid P/E-core tail stalls!).
        - Within p1 = 0, skips p2 < 0 (orbit_weight is identically 0 for all p2 < 0 when p1 == 0).
        - Within each p1, steps {|p2|, |p3|} = {a, b} walk connected graph paths so
          consecutive plane triplets share planes in L2/L3 cache."""
        pm = self.pmax
        tp1, tp2, tp3 = [], [], []
        for p1 in range(pm + 1):
            groups = {}
            p2_lo = 0 if p1 == 0 else -pm
            for p2 in range(p2_lo, pm - p1 + 1):
                p3 = -p1 - p2
                if abs(p3) > pm:
                    continue
                a, b = abs(p2), abs(p3)
                key = (a, b) if a <= b else (b, a)
                groups.setdefault(key, []).append((p2, p3))
            inc = {}
            for key in groups:
                inc.setdefault(key[0], []).append(key)
                if key[1] != key[0]:
                    inc.setdefault(key[1], []).append(key)
            visited = set()
            starts = sorted(groups, key=lambda k: (min(len(inc[k[0]]), len(inc[k[1]])), k))
            for st in starts:
                if st in visited:
                    continue
                cur = st
                while cur is not None:
                    visited.add(cur)
                    for (p2, p3) in groups[cur]:
                        tp1.append(p1)
                        tp2.append(p2)
                        tp3.append(p3)
                    nxt = None
                    for node in (cur[1], cur[0]):
                        for k2 in inc[node]:
                            if k2 not in visited:
                                nxt = k2
                                break
                        if nxt is not None:
                            break
                    cur = nxt
        self.tp1 = np.ascontiguousarray(tp1, dtype=np.int32)
        self.tp2 = np.ascontiguousarray(tp2, dtype=np.int32)
        self.tp3 = np.ascontiguousarray(tp3, dtype=np.int32)
        self.n_plane_triplets = len(tp1)

    # ------------------------------------------------------------------
    def _build_active_bins(self):
        """Compress the 3D (ik, im, it) bin table by excluding (im, it) cells
        strictly below the triangle existence boundary 2 * mu * t >= 1."""
        mu_hi = self.mu_edges[1:][:, None]
        t_hi = self.t_edges[1:][None, :]
        shape_ok = (2.0 * (mu_hi + 1e-7) * (t_hi + 1e-7)) >= 1.0
        full_ok = np.broadcast_to(shape_ok[None, :, :], (self.nk, self.nmu, self.nt)).ravel()
        bin_map = np.full(full_ok.size, -1, dtype=np.int32)
        active_idx = np.nonzero(full_ok)[0]
        bin_map[active_idx] = np.arange(len(active_idx), dtype=np.int32)
        self.bin_map = np.ascontiguousarray(bin_map)
        self.active_raw_indices = active_idx
        self.nactive_bins = int(len(active_idx))

    # ------------------------------------------------------------------
    def shared_pool_bytes(self, precision="f32"):
        """Exact shared read-only pool memory (in bytes) of every grid level."""
        kmax2 = float(self.k_edges_grid[-1]) ** 2
        z2 = (np.arange(self.pmax + 1) * self.ratio) ** 2
        useful = (self.rlo2[:, None] * (1.0 - 1e-12) + z2[None, :]) < kmax2
        out = np.zeros(self.nlevel, dtype=np.float64)
        for g in range(self.nlevel):
            M = int(self.levM[g])
            M2p = ((M * M + 63) // 64) * 64
            ntile = M2p // 64
            sub = self.tr[self.levstart[g]:self.levstart[g + 1]]
            used = np.unique(sub)
            npr = int(useful[used, :].sum())
            if precision == "f64":
                sb = M2p * 16.0
            elif precision == "bfp16":
                sb = M2p * 4.0 + ntile * 4.0
            else:
                sb = M2p * 8.0
            out[g] = npr * sb
        return out

    def workspace_bytes(self, precision="f32"):
        """Alias returning shared pool bytes per level."""
        return self.shared_pool_bytes(precision)

    def cost_estimate(self):
        nl = np.diff(self.levstart).astype(np.float64)
        return float(np.sum(nl * self.levM.astype(np.float64) ** 2) * self.n_plane_triplets)

    def summary(self):
        sp32 = self.shared_pool_bytes("f32")
        sp16 = self.shared_pool_bytes("bfp16")
        lines = [
            f"beam Setup: grid {self.N}, box {self.L}, kf = {self.kf:.6g}",
            f"  k1 range [{self.k_edges[0]:.4g}, {self.k_edges[-1]:.4g}] in {self.nk} bins; "
            f"{self.nmu} mu bins x {self.nt} t bins ({self.nactive_bins}/{self.nk * self.nmu * self.nt} active); "
            f"lmax = {self.lmax} ({self.nlm} multipoles)",
            f"  rings: {self.nring} (incl. origin ring: {self.has_origin}), "
            f"{self.nmode} modes per plane, planes |p| <= {self.pmax}",
            f"  ring triplets with triangles: {self.ntrip}; active plane triplets: {self.n_plane_triplets}",
            f"  grid levels ({self.nlevel}): M = {self.levM.tolist()}",
            f"  peak shared level pool: {sp32.max() / 1e9:.3f} GB (f32), "
            f"{sp16.max() / 1e9:.3f} GB (bfp16), {2 * sp32.max() / 1e9:.3f} GB (f64)",
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Persistent Disk Caching (.npz)
    # ------------------------------------------------------------------
    def save(self, path):
        """Save this precomputed Setup (including cached bin denominators if
        available) to disk so future runs load in milliseconds."""
        payload = dict(
            cache_version=SETUP_CACHE_VERSION,
            angular_weight_convention=ANGULAR_WEIGHT_CONVENTION,
            N=np.array(self.N), L=np.array(self.L),
            kf=self.kf, ratio=self.ratio, volume=self.volume,
            lmax=self.lmax, ells=self.ells, ms=self.ms,
            representative=self.representative, units=self.units,
            level_ratio=self.level_ratio,
            k_edges_grid=self.k_edges_grid, k_edges=self.k_edges,
            mu_edges=self.mu_edges, t_edges=self.t_edges,
            pmax=self.pmax, ring_lo=self.ring_lo, ring_hi=self.ring_hi,
            has_origin=int(self.has_origin), nring=self.nring,
            ring_user_index=self.ring_user_index,
            ux=self.ux, uy=self.uy, u2=self.u2, rstart=self.rstart,
            ring_rmin=self.ring_rmin, ring_rmax=self.ring_rmax,
            ring_mcomp=self.ring_mcomp, ring_mid=self.ring_mid, rlo2=self.rlo2,
            levM=self.levM, tr=self.tr, tq=self.tq, tntri=self.tntri,
            tlevel=self.tlevel, levstart=self.levstart,
            tp1=self.tp1, tp2=self.tp2, tp3=self.tp3,
            has_cached_geom=int(self._cached_geom is not None),
        )
        if self._cached_geom is not None:
            payload["cached_den"] = self._cached_geom["den"]
            payload["cached_bstat"] = self._cached_geom["bstat"]
            payload["cached_ncfg"] = self._cached_geom["ncfg"]
        np.savez_compressed(path, **payload)

    def _init_from_cache(self, z):
        self.N = tuple(int(x) for x in z["N"])
        self.L = tuple(float(x) for x in z["L"])
        self.kf = float(z["kf"])
        self.ratio = float(z["ratio"])
        self.volume = float(z["volume"])
        self.lmax = int(z["lmax"])
        self.ells = np.asarray(z["ells"])
        self.ms = np.asarray(z["ms"])
        self.nlm = len(self.ells)
        self.representative = str(z["representative"])
        self.units = str(z["units"])
        self.level_ratio = float(z["level_ratio"])
        self.k_edges_grid = np.ascontiguousarray(z["k_edges_grid"])
        self.k_edges = np.ascontiguousarray(z["k_edges"])
        self.mu_edges = np.ascontiguousarray(z["mu_edges"])
        self.t_edges = np.ascontiguousarray(z["t_edges"])
        self.nk, self.nmu, self.nt = len(self.k_edges) - 1, len(self.mu_edges) - 1, len(self.t_edges) - 1
        self.pmax = int(z["pmax"])
        self.ring_lo = np.asarray(z["ring_lo"])
        self.ring_hi = np.asarray(z["ring_hi"])
        self.has_origin = bool(int(z["has_origin"]))
        self.nring = int(z["nring"])
        self.ring_user_index = np.asarray(z["ring_user_index"])
        self.ux = np.ascontiguousarray(z["ux"], dtype=np.int32)
        self.uy = np.ascontiguousarray(z["uy"], dtype=np.int32)
        self.u2 = np.ascontiguousarray(z["u2"], dtype=np.float64)
        self.nmode = len(self.ux)
        self.rstart = np.ascontiguousarray(z["rstart"], dtype=np.int64)
        self.ring_nmodes = np.diff(self.rstart)
        self.ring_rmin = np.asarray(z["ring_rmin"])
        self.ring_rmax = np.asarray(z["ring_rmax"])
        self.ring_mcomp = np.asarray(z["ring_mcomp"])
        self.ring_mid = np.asarray(z["ring_mid"])
        self.rlo2 = np.ascontiguousarray(z["rlo2"], dtype=np.float64)
        self.levM = np.ascontiguousarray(z["levM"], dtype=np.int32)
        self.nlevel = len(self.levM)
        self.tr = np.ascontiguousarray(z["tr"], dtype=np.int32)
        self.tq = np.ascontiguousarray(z["tq"], dtype=np.float64)
        self.tntri = np.ascontiguousarray(z["tntri"], dtype=np.float64)
        self.tlevel = np.asarray(z["tlevel"])
        self.ntrip = len(self.tr)
        self.levstart = np.ascontiguousarray(z["levstart"], dtype=np.int64)
        self.tp1 = np.ascontiguousarray(z["tp1"], dtype=np.int32)
        self.tp2 = np.ascontiguousarray(z["tp2"], dtype=np.int32)
        self.tp3 = np.ascontiguousarray(z["tp3"], dtype=np.int32)
        self.n_plane_triplets = len(self.tp1)
        self._build_active_bins()
        if int(z["has_cached_geom"]):
            self._cached_geom = dict(
                den=np.ascontiguousarray(z["cached_den"]),
                bstat=np.ascontiguousarray(z["cached_bstat"]),
                ncfg=np.ascontiguousarray(z["cached_ncfg"]),
            )
        else:
            self._cached_geom = None

    @staticmethod
    def load(path):
        with np.load(path, allow_pickle=False) as z:
            if (int(z.get("cache_version", 0)) != SETUP_CACHE_VERSION or
                    str(z.get("angular_weight_convention", "")) != ANGULAR_WEIGHT_CONVENTION):
                raise ValueError("unsupported Setup cache angular-weight convention; rebuild it with beam")
            return Setup(None, None, None, _from_cache=z)
