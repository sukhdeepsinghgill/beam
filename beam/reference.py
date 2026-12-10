"""Independent NumPy mode-by-mode brute-force reference estimator for testing."""
import itertools
import numpy as np
from scipy.special import sph_harm_y


def brute_force(field, setup, model=None, exact_model=False):
    s = setup
    n1, n2, n3 = s.N
    F = (
        np.zeros(s.N, dtype=np.complex128)
        if field is None
        else np.fft.fftn(np.asarray(field, dtype=np.float64))
    )
    F[0, 0, 0] = 0.0
    nr, rs = s.nring, s.rstart
    ux, uy = s.ux.astype(np.int64), s.uy.astype(np.int64)
    ring_of = np.repeat(np.arange(nr), np.diff(rs))
    lut = {(int(a), int(b)): j for j, (a, b) in enumerate(zip(ux, uy))}

    nm = len(ux)
    wx = -(ux[:, None] + ux[None, :])
    wy = -(uy[:, None] + uy[None, :])
    j3 = np.array([[lut.get((int(wx[i, j]), int(wy[i, j])), -1) for j in range(nm)] for i in range(nm)])
    I, J = np.nonzero(j3 >= 0)
    K = j3[I, J]
    key = (ring_of[I] * nr + ring_of[J]) * nr + ring_of[K]
    u2 = (ux * ux + uy * uy).astype(np.float64)
    cnt = np.bincount(key, minlength=nr ** 3).astype(np.float64)
    if s.representative == "triangle_rms":
        with np.errstate(divide="ignore", invalid="ignore"):
            qa = np.bincount(key, weights=u2[I], minlength=nr ** 3) / cnt
            qb = np.bincount(key, weights=u2[J], minlength=nr ** 3) / cnt
            qc = np.bincount(key, weights=u2[K], minlength=nr ** 3) / cnt
        valid = cnt > 0
    else:
        mid2 = s.ring_mid ** 2
        ra, rb, rc = np.unravel_index(np.arange(nr ** 3), (nr, nr, nr))
        qa, qb, qc = mid2[ra], mid2[rb], mid2[rc]
        srt = np.sort(np.stack([s.ring_mid[ra], s.ring_mid[rb], s.ring_mid[rc]], 1), 1)
        valid = (cnt > 0) & (srt[:, 2] <= srt[:, 0] + srt[:, 1] + 1e-12)

    nlm = s.nlm
    shape = (s.nk, s.nmu, s.nt)
    nbin = s.nk * s.nmu * s.nt
    num = np.zeros((nbin, nlm))
    den = np.zeros((nbin, nlm))
    th = np.zeros((nbin, nlm))
    ntri = np.zeros(nbin)
    pm = s.pmax

    def Fp(j, p):
        return F[ux[j] % n1, uy[j] % n2, p % n3]

    def snap(e, v):
        # values within 1e-12 (relative) of a bin edge lie on it (same rule as the C core)
        j = np.clip(np.searchsorted(e, v), 1, len(e) - 1)
        near = np.where(np.abs(v - e[j - 1]) <= np.abs(v - e[j]), e[j - 1], e[j])
        return np.where(np.abs(v - near) <= 1e-12 * np.maximum(1.0, np.abs(v)), near, v)

    def incl(e, v):
        v = snap(e, v)
        incl_lo = abs(e[0] - 0.5) < 1e-12
        incl_hi = abs(e[-1] - 1.0) < 1e-12
        b = np.searchsorted(e, v, side="right") - 1
        b[(v < e[0]) | (v >= e[-1])] = -1
        if incl_hi:
            b[(v >= e[-1]) & (v <= e[-1] + 1e-10)] = len(e) - 2
        if incl_lo:
            b[(v < e[0]) & (v >= e[0] - 1e-10)] = 0
        return b

    for p1 in range(-pm, pm + 1):
        for p2 in range(-pm, pm + 1):
            p3 = -p1 - p2
            if abs(p3) > pm:
                continue
            ok = valid[key]
            if s.has_origin:
                if p1 == 0:
                    ok = ok & (ring_of[I] != 0)
                if p2 == 0:
                    ok = ok & (ring_of[J] != 0)
                if p3 == 0:
                    ok = ok & (ring_of[K] != 0)
            if not ok.any():
                continue
            i, j, k, ky = I[ok], J[ok], K[ok], key[ok]
            prod = (Fp(i, p1) * Fp(j, p2) * Fp(k, p3)).real
            z = np.array([p1, p2, p3]) * s.ratio
            K2 = np.stack([qa[ky] + z[0] ** 2, qb[ky] + z[1] ** 2, qc[ky] + z[2] ** 2], 1)
            order = np.argsort(-K2, axis=1, kind="stable")
            K2s = np.take_along_axis(K2, order, 1)
            zs = z[order]
            pos = K2s[:, 2] > 0
            Ka, Kb, Kc = np.sqrt(K2s[:, 0]), np.sqrt(K2s[:, 1]), np.sqrt(np.abs(K2s[:, 2]))
            k1 = Ka * s.kf
            with np.errstate(divide="ignore", invalid="ignore"):
                t = Kb / Ka
                mu = np.clip((K2s[:, 0] + K2s[:, 1] - K2s[:, 2]) / (2 * Ka * Kb), -1, 1)
                m1, m2, m3 = zs[:, 0] / Ka, zs[:, 1] / Kb, zs[:, 2] / Kc
            k1 = snap(s.k_edges, k1)
            ik = np.searchsorted(s.k_edges, k1, side="right") - 1
            ik[(k1 < s.k_edges[0]) | (k1 >= s.k_edges[-1])] = -1
            im, it = incl(s.mu_edges, mu), incl(s.t_edges, t)
            good = pos & (ik >= 0) & (im >= 0) & (it >= 0)
            if not good.any():
                continue
            # Equal-length sides have no distinguished corner label. Average
            # all tied frames so ordered-permutation reduction is exact even at
            # isosceles/equilateral representative cells. Independently evaluated
            # with NumPy/SciPy; no calls to native config_eval.
            tie_tol = 32 * np.finfo(float).eps * np.maximum(1., K2s[:, 0])
            tie12 = np.abs(K2s[:, 0] - K2s[:, 1]) <= tie_tol
            tie23 = np.abs(K2s[:, 1] - K2s[:, 2]) <= tie_tol
            frames = []
            for perm in itertools.permutations(range(3)):
                use = np.ones(len(Ka), dtype=bool)
                for dst, src in enumerate(perm):
                    if dst != src:
                        use &= ((tie12 if {dst, src} == {0, 1} else tie23)
                                if abs(dst-src) == 1 else (tie12 & tie23))
                if not use.any():
                    continue
                zz = zs[:, perm]
                pz = np.clip(zz[:, 0] / Ka, -1, 1)
                s2 = 1 - mu * mu
                sth = np.sqrt(np.maximum(0, 1 - pz * pz))
                degenerate = (s2 < 1e-12) | (sth < 1e-9)
                with np.errstate(divide="ignore", invalid="ignore"):
                    cphi = np.clip((zz[:, 1] / Kb + mu * pz) /
                                   (np.sqrt(np.abs(s2)) * sth), -1, 1)
                cphi[degenerate] = 1.
                frames.append((use, np.arccos(pz), np.arccos(cphi), degenerate))
            frame_count = sum(frame[0] for frame in frames)
            b = ((ik * s.nmu + im) * s.nt + it)[good]
            if model is not None:
                P = model["pk"] if model.get("pk") is not None else (lambda q: model["A"] * q ** model["n"])
                Pa, Pb, Pc = P(k1), P(Kb * s.kf), P(Kc * s.kf)
                be = model["beta"]
                Bm = (
                    2 * model["fnl"] * (Pa * Pb + Pb * Pc + Pc * Pa)
                    * (1 + be * m1 ** 2) * (1 + be * m2 ** 2) * (1 + be * m3 ** 2)
                )
                if exact_model:
                    kk, mm = [], []
                    for jj_, pp_ in ((i, p1), (j, p2), (k, p3)):
                        kz_ = pp_ * s.ratio
                        kn = np.sqrt(u2[jj_] + kz_ ** 2)
                        kk.append(P(kn * s.kf))
                        mm.append(1 + be * (kz_ / kn) ** 2)
                    Bm = (
                        2 * model["fnl"] * (kk[0] * kk[1] + kk[1] * kk[2] + kk[2] * kk[0])
                        * mm[0] * mm[1] * mm[2]
                    )
            np.add.at(ntri, b, 1.0)
            for jj, (l, m) in enumerate(zip(s.ells, s.ms)):
                yre = np.zeros(len(Ka))
                y2 = np.zeros(len(Ka))
                for use, theta, phi, degenerate in frames:
                    Y = sph_harm_y(int(l), int(m), theta, phi)
                    re, sq = Y.real.copy(), np.abs(Y) ** 2
                    if m > 0:
                        re[degenerate] = 0.
                        sq[degenerate] = 0.
                    yre[use] += re[use]
                    y2[use] += sq[use]
                yre /= frame_count
                y2 /= frame_count
                np.add.at(num[:, jj], b, (yre * prod)[good])
                np.add.at(den[:, jj], b, y2[good])
                if model is not None:
                    np.add.at(th[:, jj], b, (yre * Bm)[good])
    rs_ = lambda a: a.reshape(shape + a.shape[1:])
    return rs_(num), rs_(den), ntri.reshape(shape), rs_(th)
