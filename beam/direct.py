"""Direct (triangle-by-triangle) estimator of the redshift-space bispectrum
multipoles B_l^m(k1, mu, t), written independently of beam's FFT engine.

Purpose: check beam. Instead of multiplying 2-D inverse FFTs D(r1,n1,x)
D(r2,n2,x) D(r3,n3,x), this code

  1. lists every Fourier mode k = (ux, uy, p) whose perpendicular part lies in
     one of the annular rings (k = 0 excluded, Nyquist excluded as in beam);
  2. loops over all ordered pairs (k1, k2), sets k3 = -k1 - k2 and keeps the
     triangle if k3 is also such a mode (explicit closed-triangle search);
  3. labels each corner by (ring, plane) and groups triangles into cells.
     A cell is the set of corner labels up to permutation of the corners and
     the overall sign flip k -> -k (both leave Re[D1 D2 D3] unchanged), so
     no orbit weights are needed: every ordered triangle is simply counted;
  4. per cell accumulates  sum Re[Delta(k1) Delta(k2) Delta(k3)],  the number
     of ordered triangles, and the mean |k_perp|^2 of each corner;
  5. evaluates the cell representative (triangle_rms or midpoint), the
     triangle shape (k1, mu, t), the orientation p-hat and Y_lm with SciPy,
     bins the cells exactly as Gill & Bharadwaj (2025), Eq. (15):

        B_lm = sqrt((2l+1)/4pi) V^2/Ntot^3  sum Re(Y) sum_tri Re(DDD)
                                            / sum |Y|^2 N_tri

The same triangle enumeration is reused by beam.weights to average a
model bispectrum over the exact triangles of each cell.

Cost grows like N^6; use it for N <= 32 (a few minutes at N = 32).
"""
import numpy as np
from scipy.special import sph_harm_y

__all__ = ["ModeGrid", "enumerate_cells", "cell_geometry", "bin_cells", "direct_blm"]


# ---------------------------------------------------------------------------
# Modes and rings
# ---------------------------------------------------------------------------
class ModeGrid:
    """All modes (ux, uy, p) with k_perp in a ring and |p| <= pmax.

    Ring labels: the origin u = 0 (when inside the first ring) gets its own
    label 0, rings are then numbered 1, 2, ... by increasing radius.  This is
    the ordering beam uses internally; any consistent order would do.
    """

    def __init__(self, N, L, ring_lo, ring_hi, pmax):
        self.N = (int(N[0]), int(N[1]), int(N[2])) if np.ndim(N) else (int(N),) * 3
        self.L = (float(L[0]), float(L[1]), float(L[2])) if np.ndim(L) else (float(L),) * 3
        if self.N[0] != self.N[1] or self.L[0] != self.L[1]:
            raise ValueError("need N1 == N2 and L1 == L2")
        self.kf = 2 * np.pi / self.L[0]
        self.ratio = self.L[0] / self.L[2]          # p * ratio = k_par in units of kf
        lo = np.asarray(ring_lo, float)
        hi = np.asarray(ring_hi, float)
        n1 = self.N[0]
        mlim = n1 // 2 - 1 if n1 % 2 == 0 else (n1 - 1) // 2
        R = int(min(mlim, np.ceil(hi.max())))
        ax = np.arange(-R, R + 1)
        UX, UY = np.meshgrid(ax, ax, indexing="ij")
        UX, UY = UX.ravel(), UY.ravel()
        rad = np.hypot(UX, UY)
        j = np.searchsorted(lo, rad, side="right") - 1
        ok = (j >= 0) & (rad < hi[np.clip(j, 0, len(hi) - 1)])
        lab = np.where(ok, j + 1, -1)
        lab[(UX == 0) & (UY == 0) & ok] = 0
        sel = lab >= 0
        UX, UY, lab = UX[sel], UY[sel], lab[sel]
        present = np.unique(lab)
        remap = -np.ones(len(lo) + 1, int)
        remap[present] = np.arange(len(present))
        lab = remap[lab]
        self.ring_raw = present          # 0 = origin ring, j + 1 = user ring j
        self.nring = len(present)
        self.has_origin = bool(present[0] == 0)
        # ring midpoints (origin ring -> 0), for the 'midpoint' representative
        mids = np.concatenate([[0.0], 0.5 * (lo + hi)])
        self.ring_mid = mids[present]
        self.pmax = int(pmax)
        P = np.arange(-self.pmax, self.pmax + 1)
        # 3-D mode list (exclude k = 0)
        ux = np.repeat(UX, len(P))
        uy = np.repeat(UY, len(P))
        rr = np.repeat(lab, len(P))
        pp = np.tile(P, len(UX))
        keep = ~((ux == 0) & (uy == 0) & (pp == 0))
        self.ux, self.uy, self.p, self.ring = ux[keep], uy[keep], pp[keep], rr[keep]
        self.nmode = len(self.ux)
        # lookup table (ux, uy, p) -> mode index (or -1)
        self.R = R
        self.lut = -np.ones((2 * R + 1, 2 * R + 1, 2 * self.pmax + 1), dtype=np.int64)
        self.lut[self.ux + R, self.uy + R, self.p + self.pmax] = np.arange(self.nmode)

    def lookup(self, ux, uy, p):
        R, pm = self.R, self.pmax
        inside = (np.abs(ux) <= R) & (np.abs(uy) <= R) & (np.abs(p) <= pm)
        idx = np.full(ux.shape, -1, dtype=np.int64)
        idx[inside] = self.lut[ux[inside] + R, uy[inside] + R, p[inside] + pm]
        return idx

    def field_values(self, delta_k):
        """Fourier coefficients Delta(k) of the listed modes from fftn(field)."""
        n1, n2, n3 = self.N
        return delta_k[self.ux % n1, self.uy % n2, self.p % n3]


# ---------------------------------------------------------------------------
# Triangle enumeration
# ---------------------------------------------------------------------------
def _canonical(r, p):
    """Canonical cell key of corner labels r, p (arrays [n, 3]).

    Corners are sorted by (ring, plane) descending; the overall sign flip
    p -> -p is applied when it gives a lexicographically larger label list.
    Returns (key components [n, 6], permutation [n, 3], flipped [n]).
    """
    def sort_labels(rr, ps):
        # sort descending by (r, p): use a combined integer
        code = rr * 100000 + (ps + 50000)
        perm = np.argsort(-code, axis=1, kind="stable")
        return perm, np.take_along_axis(rr, perm, 1), np.take_along_axis(ps, perm, 1)

    perm_a, ra, pa = sort_labels(r, p)
    perm_b, rb, pb = sort_labels(r, -p)
    # compare (ra, pa) with (rb, pb) lexicographically; rings are equal multisets
    diff = pa - pb
    first = np.argmax(diff != 0, axis=1)
    d = diff[np.arange(len(diff)), first]
    use_b = d < 0
    perm = np.where(use_b[:, None], perm_b, perm_a)
    rk = np.where(use_b[:, None], rb, ra)
    pk = np.where(use_b[:, None], pb, pa)
    return np.concatenate([rk, pk], axis=1), perm, use_b


def enumerate_cells(grid, kmax=None, chunk=1_500_000, per_triangle=None, values=None):
    """Find every ordered closed triangle and accumulate per-cell sums.

    grid         : ModeGrid
    kmax         : optional cut on the largest |k| of a triangle (grid units)
    per_triangle : optional list of callables f(k_a, k_b, k_c) -> array, each
                   evaluated for every triangle and summed per cell
                   (k_* are [n, 3] arrays in units of kf, corners in canonical order)
    values       : optional complex array of Delta(k) for grid modes; the sum
                   of Re[Delta Delta Delta] per cell is then returned as 'sre'

    Returns dict with 'key' [ncell, 6] (r1 r2 r3 p1 p2 p3), 'n' (ordered
    triangle counts), 'q' [ncell, 3] (mean |k_perp|^2 per canonical corner),
    optional 'sre', and 'extra' [ncell, len(per_triangle)].
    """
    ux, uy, p, ring = grid.ux, grid.uy, grid.p, grid.ring
    nm = grid.nmode
    rat = grid.ratio
    acc = {}
    nextra = len(per_triangle) if per_triangle else 0
    i_all = np.arange(nm)
    step = max(1, chunk // nm)
    for a0 in range(0, nm, step):
        ia = np.repeat(i_all[a0:a0 + step], nm)
        ib = np.tile(i_all, min(step, nm - a0))
        x3, y3, p3 = -(ux[ia] + ux[ib]), -(uy[ia] + uy[ib]), -(p[ia] + p[ib])
        ic = grid.lookup(x3, y3, p3)
        ok = ic >= 0
        ia, ib, ic = ia[ok], ib[ok], ic[ok]
        if len(ia) == 0:
            continue
        if kmax is not None:
            k2max = np.maximum.reduce([ux[i] ** 2 + uy[i] ** 2 + (p[i] * rat) ** 2 for i in (ia, ib, ic)])
            ok = k2max < kmax ** 2
            ia, ib, ic = ia[ok], ib[ok], ic[ok]
        idx = np.stack([ia, ib, ic], axis=1)
        r = ring[idx]
        pp = p[idx]
        key, perm, flip = _canonical(r, pp)
        idx = np.take_along_axis(idx, perm, 1)           # corners in canonical order
        u2 = ux[idx] ** 2 + uy[idx] ** 2
        # encode the key as one integer for grouping
        kk = key.astype(np.int64)
        code = (((((kk[:, 0] * 4096 + kk[:, 1]) * 4096 + kk[:, 2]) * 4096
                  + kk[:, 3] + 2048) * 4096 + kk[:, 4] + 2048) * 4096 + kk[:, 5] + 2048)
        uniq, inv = np.unique(code, return_inverse=True)
        cols = [np.ones(len(code)), u2[:, 0], u2[:, 1], u2[:, 2]]
        if values is not None:
            v = values[idx]
            cols.append((v[:, 0] * v[:, 1] * v[:, 2]).real)
        if nextra:
            kv = [np.stack([ux[idx[:, c]], uy[idx[:, c]], p[idx[:, c]] * rat], axis=1).astype(float)
                  for c in range(3)]
            for f in per_triangle:
                cols.append(np.asarray(f(kv[0], kv[1], kv[2]), float))
        sums = np.stack([np.bincount(inv, weights=c, minlength=len(uniq)) for c in cols], axis=1)
        first = np.zeros(len(uniq), dtype=np.int64)
        first[inv[::-1]] = np.arange(len(inv))[::-1]
        for j, c in enumerate(uniq):
            if c in acc:
                acc[c][1] += sums[j]
            else:
                acc[c] = [key[first[j]].copy(), sums[j].copy()]
    keys = np.array([v[0] for v in acc.values()])
    s = np.array([v[1] for v in acc.values()])
    out = dict(key=keys, n=s[:, 0], q=s[:, 1:4] / s[:, :1])
    col = 4
    if values is not None:
        out["sre"] = s[:, col]
        col += 1
    if nextra:
        out["extra"] = s[:, col:col + nextra]
    return out


# ---------------------------------------------------------------------------
# Cell geometry: representative triangle, shape, orientation, harmonics
# ---------------------------------------------------------------------------
def _harmonics(lmax, pz, cphi, m0only):
    """Re Y_lm and |Y_lm|^2 for even l <= lmax, 0 <= m <= l (beam order)."""
    theta = np.arccos(np.clip(pz, -1, 1))
    phi = np.arccos(np.clip(cphi, -1, 1))
    re, sq = [], []
    for l in range(0, lmax + 1, 2):
        for m in range(l + 1):
            y = sph_harm_y(l, m, theta, phi)
            yr = np.where(m0only & (m > 0), 0.0, y.real)
            ya = np.where(m0only & (m > 0), 0.0, np.abs(y) ** 2)
            re.append(yr)
            sq.append(ya)
    return np.stack(re, axis=-1), np.stack(sq, axis=-1)


def _frame(Ka, Kb, mu, za, zb, lmax):
    pz = np.clip(za / Ka, -1.0, 1.0)
    s2 = 1.0 - mu * mu
    sth = np.sqrt(np.maximum(0.0, 1.0 - pz * pz))
    m0only = (s2 < 1e-12) | (sth < 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        cphi = np.where(m0only, 1.0, (zb / Kb + mu * pz) / (np.sqrt(np.maximum(s2, 0)) * sth))
    return _harmonics(lmax, pz, np.clip(cphi, -1, 1), m0only)


def cell_geometry(cells, grid, lmax=6, representative="triangle_rms"):
    """Representative triangle of each cell -> k1, mu, t, Re Y_lm, |Y_lm|^2."""
    key = cells["key"]
    r = key[:, :3]
    z = key[:, 3:].astype(float) * grid.ratio
    if representative == "triangle_rms":
        q = cells["q"]
    elif representative == "midpoint":
        q = grid.ring_mid[r] ** 2
    else:
        raise ValueError("representative must be 'triangle_rms' or 'midpoint'")
    K2 = q + z * z
    order = np.argsort(-K2, axis=1, kind="stable")
    K2s = np.take_along_axis(K2, order, 1)
    zs = np.take_along_axis(z, order, 1)
    Ka, Kb, Kc = np.sqrt(K2s.T)
    good = K2s[:, 2] > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = np.clip((K2s[:, 0] + K2s[:, 1] - K2s[:, 2]) / (2 * Ka * Kb), -1, 1)
        t = Kb / Ka
    yre, y2 = _frame(Ka, Kb, mu, zs[:, 0], zs[:, 1], lmax)
    # equal sides: average the harmonics over the admissible corner labellings
    tol = 32.0 * 2.0 ** -52 * np.maximum(1.0, K2s[:, 0])
    tie12 = np.abs(K2s[:, 0] - K2s[:, 1]) <= tol
    tie23 = np.abs(K2s[:, 1] - K2s[:, 2]) <= tol
    nfr = np.ones(len(key))
    perms = [(0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    for pa, pb, _ in perms:
        both = tie12 & tie23
        allowed = both.copy()
        if (pa, pb) == (1, 0):
            allowed |= tie12 & ~tie23
        if (pa, pb) == (0, 2):
            allowed |= tie23 & ~tie12
        if not np.any(allowed):
            continue
        a, b = _frame(Ka, Kb, mu, zs[:, pa], zs[:, pb], lmax)
        yre = yre + np.where(allowed[:, None], a, 0.0)
        y2 = y2 + np.where(allowed[:, None], b, 0.0)
        nfr += allowed
    yre /= nfr[:, None]
    y2 /= nfr[:, None]
    if representative == "midpoint":
        # the in-plane triangle of ring mid-radii must close, otherwise the cell
        # has no representative triangle (beam convention: such cells are dropped)
        m = np.sort(grid.ring_mid[r], axis=1)
        good = good & (m[:, 2] <= m[:, 0] + m[:, 1] + 1e-12)
    return dict(k1=Ka * grid.kf, mu=mu, t=t, yre=yre, y2=y2, good=good,
                kpar=zs, K=np.stack([Ka, Kb, Kc], axis=1))


def _find_bin(e, v, incl_lo=False, incl_hi=False, tol=1e-10, edge_tol=1e-12):
    """Half-open bins [e_i, e_i+1). A value within edge_tol (relative) of an edge
    is put on the edge first: lattice triangles often sit exactly on an edge and
    round-off must not decide the bin (same rule as the beam C core)."""
    v = np.asarray(v, float)
    j = np.clip(np.searchsorted(e, v), 1, len(e) - 1)
    near = np.where(np.abs(v - e[j - 1]) <= np.abs(v - e[j]), e[j - 1], e[j])
    v = np.where(np.abs(v - near) <= edge_tol * np.maximum(1.0, np.abs(v)), near, v)
    i = np.searchsorted(e, v, side="right") - 1
    ok = (v >= e[0]) & (v < e[-1])
    if incl_hi:
        top = (v >= e[-1]) & (v <= e[-1] + tol)
        i = np.where(top, len(e) - 2, i)
        ok |= top
    if incl_lo:
        bot = (v < e[0]) & (v >= e[0] - tol)
        i = np.where(bot, 0, i)
        ok |= bot
    return np.where(ok, i, -1)


def bin_cells(geo, cell_values, ntri, k_edges, mu_edges, t_edges):
    """Bin cell sums: returns num [nk,nmu,nt,nlm], den, ntri-sum."""
    nk, nmu, nt = len(k_edges) - 1, len(mu_edges) - 1, len(t_edges) - 1
    ik = _find_bin(k_edges, geo["k1"])
    im = _find_bin(mu_edges, geo["mu"], abs(mu_edges[0] - 0.5) < 1e-12, abs(mu_edges[-1] - 1) < 1e-12)
    it = _find_bin(t_edges, geo["t"], abs(t_edges[0] - 0.5) < 1e-12, abs(t_edges[-1] - 1) < 1e-12)
    ok = geo["good"] & (ik >= 0) & (im >= 0) & (it >= 0)
    flat = (ik * nmu + im) * nt + it
    nlm = geo["yre"].shape[1]
    nb = nk * nmu * nt
    num = np.zeros((nb, nlm))
    den = np.zeros((nb, nlm))
    for j in range(nlm):
        num[:, j] = np.bincount(flat[ok], weights=(geo["yre"][:, j] * cell_values)[ok], minlength=nb)
        den[:, j] = np.bincount(flat[ok], weights=(geo["y2"][:, j] * ntri)[ok], minlength=nb)
    nt_b = np.bincount(flat[ok], weights=ntri[ok], minlength=nb)
    sh = (nk, nmu, nt)
    return num.reshape(sh + (nlm,)), den.reshape(sh + (nlm,)), nt_b.reshape(sh)


def ells_ms(lmax):
    ells = np.array([l for l in range(0, lmax + 1, 2) for m in range(l + 1)])
    ms = np.array([m for l in range(0, lmax + 1, 2) for m in range(l + 1)])
    return ells, ms


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def direct_blm(field, L, ring_lo, ring_hi, k_edges_grid, mu_edges, t_edges,
               lmax=6, representative="triangle_rms", pmax=None, chunk=1_500_000):
    """Direct-sum B_l^m of a real periodic field.

    field         : real array [N1, N2, N3]
    L             : box size (scalar or 3 values)
    ring_lo/hi    : ring edges in grid units (as given to beam.Setup)
    k_edges_grid  : k1 bin edges in grid units (Setup.k_edges_grid)
    mu_edges, t_edges : shape bin edges
    pmax          : largest |plane| index (default: as beam, from the top k1 edge)

    Returns dict(blm, num, den, ntri, cells, geo).
    """
    field = np.asarray(field, float)
    N = field.shape
    Lv = (float(L),) * 3 if np.ndim(L) == 0 else tuple(float(x) for x in L)
    ratio = Lv[0] / Lv[2]
    kmax_g = float(k_edges_grid[-1])
    if pmax is None:
        n3 = N[2]
        p_ny = n3 // 2 - 1 if n3 % 2 == 0 else (n3 - 1) // 2
        pmax = min(p_ny, max(0, int(np.ceil(kmax_g / ratio - 1e-12)) - 1))
    grid = ModeGrid(N, Lv, ring_lo, ring_hi, pmax)
    dk = np.fft.fftn(field)
    vals = grid.field_values(dk)
    cells = enumerate_cells(grid, chunk=chunk, values=vals)
    geo = cell_geometry(cells, grid, lmax, representative)
    k_edges = np.asarray(k_edges_grid, float) * grid.kf
    num, den, ntri = bin_cells(geo, cells["sre"], cells["n"], k_edges,
                               np.asarray(mu_edges, float), np.asarray(t_edges, float))
    ells, _ = ells_ms(lmax)
    vol = Lv[0] * Lv[1] * Lv[2]
    ntot = float(np.prod(N))
    pref = np.sqrt((2 * ells + 1) / (4 * np.pi)) * vol ** 2 / ntot ** 3
    with np.errstate(divide="ignore", invalid="ignore"):
        blm = pref * num / den
    # no angular support: the denominator is zero up to round-off
    floor = ntri[..., None] * (64 * np.finfo(float).eps) ** 2 * (2 * ells + 1) / (4 * np.pi)
    blm[~(den > floor) | ~(ntri[..., None] > 0)] = np.nan
    return dict(blm=blm, num=num, den=den, ntri=ntri, cells=cells, geo=geo, grid=grid)
