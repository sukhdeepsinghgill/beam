"""Reproduce the validation of Gill & Bharadwaj, PRD 111, 043507 (2025) with beam and
remove the binning effects with the analytic weights of beam.weights.

Used by examples/paper_validation.ipynb: every notebook cell calls one or two functions
of this module. Needs matplotlib.
"""
import os
import time
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, LogNorm, SymLogNorm

import beam as blm
from . import weights as bw

# ---------------------------------------------------------------------------
# Colours (validated reference palette of the dataviz guidelines)
# ---------------------------------------------------------------------------
SERIES = {"linear": "#257de0", "Lisos": "#f47230", "Sisos": "#00b894"}
LABEL = {"linear": r"Linear ($\mu\approx1$)", "Lisos": r"L isosceles ($t\approx1$)",
         "Sisos": r"S isosceles ($2\mu t\approx1$)"}
BLUE_SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f4a3a3", "#ec4647", "#9e1f20"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue_seq", BLUE_SEQ)
DELTA_CMAP = ListedColormap(["#b6d5f8", "#6aabf1", "#2370cd", "#0f4a96", "#081f40"])
DELTA_NORM = BoundaryNorm([0, 1, 3, 5, 7], 5, extend="max")
INK, GRID = "#222222", "#d9d9d9"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 9,
    "axes.edgecolor": "#888888", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.grid": False, "lines.linewidth": 2.0, "legend.frameon": False,
})


# ---------------------------------------------------------------------------
# Parameters and folders
# ---------------------------------------------------------------------------
def default_params():
    """The paper's set-up (Sec. IV B). Edit in the notebook's first cell."""
    return dict(
        N=384, L=215.0,                       # grid points per side, box size [Mpc]
        PK_INDEX=-2.0, PK_AMP=1.0,            # P(k) = A k^n, k in Mpc^-1
        FNL=0.5, BETA=1.0,                    # f_NG and linear RSD parameter beta_1
        N_REAL=50, SEED0=1,                   # number of realisations, first seed
        K1=2.1, K1_HALF_WIDTH=0.08,           # k1 bin [K1/(1+w), K1*(1+w)] in Mpc^-1
        RING_PER_BLOCK=10, RING_FIRST_WIDTH=1.0,  # ring width 1, doubling every 10 rings
        BINS={0: 11, 2: 11, 4: 8, 6: 6},      # number of mu (= t) bins used for each l
        REPRESENTATIVE="triangle_rms",        # 'midpoint' = mean ring radius, as in the paper
        PRECISION="f32", MODE="auto", NTHREADS=4,
        FIELD_DTYPE="f4", DATA_DIR="beam_data", RESULTS_DIR="beam_results", NBODY_PATH=None,
        ERRBAR_SIGMA={0: 5, 2: 5, 4: 3, 6: 3},
        SIGMA="mean",                         # 'mean': error of the mean; 'realisation': rms of one realisation
        RUNTIME_NG=[32, 48, 64, 96, 128, 160],
        WEIGHT_DEMO_N=32, WEIGHT_DEMO_PER_BLOCK=3,
    )


def prepare(P):
    """Create the data/results folders (relative paths are relative to the current directory)."""
    for key in ("DATA_DIR", "RESULTS_DIR"):
        os.makedirs(P[key], exist_ok=True)
    os.makedirs(os.path.join(P["RESULTS_DIR"], "figures"), exist_ok=True)
    print(f"beam {blm.__version__}, {blm.max_threads()} threads available, AVX2: {bool(blm.has_avx2())}")
    print(f"fields  -> {P['DATA_DIR']}\nresults -> {P['RESULTS_DIR']}")
    return P


def _savefig(fig, P, name):
    path = os.path.join(P["RESULTS_DIR"], "figures", name)
    fig.savefig(path, bbox_inches="tight")
    return path


# ---------------------------------------------------------------------------
# Fields
# ---------------------------------------------------------------------------
def field_path(P, i):
    return os.path.join(P["DATA_DIR"], f"field_N{P['N']}_L{P['L']:g}_seed{P['SEED0'] + i}.brb")


def _results_cached(P, path):
    tag = os.path.splitext(os.path.basename(path))[0]
    return all(os.path.exists(os.path.join(P["RESULTS_DIR"], f"blm_{tag}_{nb}x{nb}_{P['REPRESENTATIVE']}.npz"))
               for nb in set(P["BINS"].values()))


def generate_fields(P):
    """Gaussian field with P(k) = A k^n, quadratic non-Gaussianity f_NG and linear
    Kaiser RSD along z (paper Eqs. 19-21). Existing files are reused, and a field
    whose B_lm results are already saved is not generated again (except the first,
    which the field-check cell reads)."""
    paths, t0, made, skipped = [], time.time(), 0, 0
    for i in range(P["N_REAL"]):
        path = field_path(P, i)
        if not os.path.exists(path):
            if i > 0 and _results_cached(P, path):
                skipped += 1
            else:
                blm.generate_field(path, N=P["N"], Lbox=P["L"], n=P["PK_INDEX"], A=P["PK_AMP"],
                                   fnl=P["FNL"], beta=P["BETA"], seed=P["SEED0"] + i,
                                   dtype=P["FIELD_DTYPE"], nthreads=P["NTHREADS"])
                made += 1
        paths.append(path)
    gb = sum(os.path.getsize(p) for p in paths if os.path.exists(p)) / 1e9
    print(f"{len(paths)} realisations: {made} fields generated, {skipped} not needed (results cached); "
          f"{gb:.1f} GB of fields on disk ({time.time() - t0:.0f} s)")
    return paths


def read_field(path):
    """Read a BRBFIELD file: (memory-mapped array, header)."""
    return blm.read_field(path)


def read_nbody_field(path, P, omega_m=0.31, scheme="tsc", length_unit_mpc_h=1.0):
    """Redshift-space density field of an N-body / galaxy sample for beam.

    * .npy / .brb : an already gridded redshift-space density contrast
      (line of sight = third axis); box size from P['L'] (or the .brb header).
    * .hdf5 / .h5 : a Gadget-4/AREPO snapshot: particles are read, moved to redshift
      space along z with their peculiar velocities, and painted on a P['N']^3 grid
      (TSC, interlaced, window-compensated). Positions in Mpc/h by default; pass
      length_unit_mpc_h=1e-3 for kpc/h. See docs/NBODY.md.
    Returns (delta, header). The test-model theory and the binning weights of this
    notebook do NOT describe N-body data; shot noise is not subtracted.
    """
    from . import nbody
    if path is None:
        raise ValueError("set P['NBODY_PATH'] to use an N-body field")
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r"), dict(L1=P["L"], L2=P["L"], L3=P["L"])
    if path.endswith(".brb"):
        return blm.read_field(path)
    if path.endswith((".hdf5", ".h5")):
        pos, vel, box, z = nbody.read_gadget_hdf5(path)
        pos = pos * length_unit_mpc_h
        box = box * length_unit_mpc_h
        s = nbody.to_redshift_space(pos, vel, box, z, omega_m=omega_m)
        delta = nbody.paint(s, box, P["N"], scheme=scheme, interlace=True)
        nbar = nbody.number_density(len(s), box)
        return delta, dict(L1=box, L2=box, L3=box, redshift=z, nbar=nbar, n_particles=len(s))
    raise NotImplementedError("unknown format: grid it with beam.nbody (docs/NBODY.md)")


def show_field(field, hdr, P):
    """Slice of the field and its power-spectrum multipoles against linear theory."""
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    sl = np.asarray(field[:, :, 0])
    v = np.percentile(np.abs(sl), 99)
    im = ax[0].imshow(sl.T, origin="lower", cmap=DIVERGING, vmin=-v, vmax=v,
                      extent=[0, hdr["L1"], 0, hdr["L2"]])
    fig.colorbar(im, ax=ax[0], label=r"$\delta^s$")
    ax[0].set(xlabel="x [Mpc]", ylabel="y [Mpc]", title="slice z = 0 (line of sight out of the page)")
    pk = blm.power_spectrum(np.asarray(field), nbins=25, Lbox=(hdr["L1"], hdr["L2"], hdr["L3"]),
                            nthreads=P["NTHREADS"])
    b = P["BETA"]
    lin = P["PK_AMP"] * pk.k ** P["PK_INDEX"]
    ax[1].loglog(pk.k, pk.P0, "o", ms=4, color=SERIES["linear"], label=r"$P_0$ measured")
    ax[1].loglog(pk.k, lin * (1 + 2 * b / 3 + b * b / 5), color=SERIES["linear"], lw=1.5,
                 label=r"Kaiser $P_0$ (Gaussian part)")
    ax[1].loglog(pk.k, np.abs(pk.P2), "s", ms=4, color=SERIES["Lisos"], label=r"$|P_2|$ measured")
    ax[1].loglog(pk.k, lin * (4 * b / 3 + 4 * b * b / 7), color=SERIES["Lisos"], lw=1.5,
                 label=r"Kaiser $P_2$")
    ax[1].axvline(P["K1"], color="#888888", lw=1, ls=":")
    ax[1].text(P["K1"], ax[1].get_ylim()[0] * 2, r" $k_1$", color=INK)
    ax[1].set(xlabel=r"$k$ [Mpc$^{-1}$]", ylabel=r"$P_\ell(k)$ [Mpc$^3$]", title="power spectrum")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    _savefig(fig, P, "field_check.png")
    return fig


# ---------------------------------------------------------------------------
# Set-up and measurement
# ---------------------------------------------------------------------------
def shape_edges(nb):
    """nb bins whose centres run from 0.5 to 1 (so t = 1 and mu = 1 are bin centres)."""
    h = 0.5 / (nb - 1)
    return np.linspace(0.5 - h / 2, 1.0 + h / 2, nb + 1)


def make_setups(P):
    """One beam.Setup per distinct (mu, t) binning in P['BINS']."""
    kf = 2 * np.pi / P["L"]
    k1g = P["K1"] / kf
    w = P["K1_HALF_WIDTH"]
    rings = blm.rings_doubling(P["N"] / 3, per_block=P["RING_PER_BLOCK"], first_width=P["RING_FIRST_WIDTH"])
    setups = {}
    for nb in sorted(set(P["BINS"].values()), reverse=True):
        e = shape_edges(nb)
        setups[nb] = blm.Setup(P["N"], P["L"], rings=rings, k_edges=[k1g / (1 + w), k1g * (1 + w)],
                               mu_edges=e, t_edges=e, lmax=6, representative=P["REPRESENTATIVE"],
                               nthreads=P["NTHREADS"])
    s = setups[max(setups)]
    print(s.summary())
    print(f"k1 bin: [{s.k_edges[0]:.3f}, {s.k_edges[1]:.3f}] Mpc^-1;  (mu, t) binnings: "
          + ", ".join(f"{nb}x{nb}" for nb in setups))
    return setups


def measure_all(paths, setups, P):
    """B_lm of every field for every binning (results are saved and reused)."""
    out = {nb: dict(blm=[], seconds=[]) for nb in setups}
    rdir = P["RESULTS_DIR"]
    t0 = time.time()
    for i, path in enumerate(paths):
        tag = os.path.splitext(os.path.basename(path))[0]
        for nb, st in setups.items():
            f = os.path.join(rdir, f"blm_{tag}_{nb}x{nb}_{P['REPRESENTATIVE']}.npz")
            if os.path.exists(f):
                r = blm.BlmResult.load(f)
                sec = r.meta.get("timing", {}).get("wall_s", np.nan)
            else:
                ts = time.time()
                r = blm.bispectrum_multipoles(path, st, precision=P["PRECISION"], mode=P["MODE"],
                                              nthreads=P["NTHREADS"])
                sec = time.time() - ts
                r.save(f)
            out[nb]["blm"].append(r.blm)
            out[nb]["seconds"].append(sec)
            out[nb]["last"] = r
        print(f"\rrealisation {i + 1}/{len(paths)}  ({time.time() - t0:.0f} s)", end="", flush=True)
    print()
    for nb in out:
        r = out[nb].pop("last")
        out[nb].update(blm=np.array(out[nb]["blm"]), ntri=r.ntri, k1=r.k1, mu=r.mu, t=r.t,
                       mu_edges=r.mu_edges, t_edges=r.t_edges, relative_support=r.relative_support)
    return out


def theory(setups, P, cell_average="representative"):
    """Binned analytic prediction through the same cells and bins ([B]_d of the paper)."""
    th = {}
    for nb, st in setups.items():
        th[nb] = blm.theory_multipoles(st, fnl=P["FNL"], n=P["PK_INDEX"], A=P["PK_AMP"],
                                       beta=P["BETA"], cell_average=cell_average,
                                       precision="f64", nthreads=P["NTHREADS"]).blm
    return th


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def _idx(l, m):
    return (l // 2) ** 2 + m


def _centres(e):
    return 0.5 * (e[1:] + e[:-1])


def _stats(res, P, l, m, factor=None):
    nb = P["BINS"][l]
    x = res[nb]["blm"][:, 0, :, :, _idx(l, m)]
    if factor is not None:
        x = x * factor
    R = x.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # empty bins below 2 mu t = 1
        mean = np.nanmean(x, axis=0)
        sig = np.nanstd(x, axis=0, ddof=1) if R > 1 else np.full_like(mean, np.nan)
    if P.get("SIGMA", "mean") == "mean":
        sig = sig / np.sqrt(R)
    return nb, mean, sig


def _cuts(mean, mu_e, t_e):
    """1-D cuts through a [nmu, nt] map: linear (mu~1), L isosceles (t~1), S isosceles (2mu t~1)."""
    mc, tc = _centres(mu_e), _centres(t_e)
    lin = (tc, mean[-1, :])
    liso = (mc, mean[:, -1])
    s_idx = []
    for i, m in enumerate(mc):
        j = int(np.clip(np.searchsorted(t_e, 1 / (2 * m), side="right") - 1, 0, len(tc) - 1))
        while j < len(tc) - 1 and not np.isfinite(mean[i, j]):
            j += 1
        s_idx.append(j)
    s_idx = np.array(s_idx)
    siso = (mc, mean[np.arange(len(mc)), s_idx])
    return dict(linear=lin, Lisos=liso, Sisos=siso), s_idx


def _cut_values(a, mu_e, t_e, s_idx):
    return dict(linear=a[-1, :], Lisos=a[:, -1], Sisos=a[np.arange(a.shape[0]), s_idx])


def _symnorm(vals):
    v = np.nanmax(np.abs(vals))
    if not np.isfinite(v) or v == 0:
        v = 1.0
    return SymLogNorm(linthresh=max(v * 1e-2, 1e-12), vmin=-v, vmax=v, base=10)


def _boundary(ax):
    mu = np.linspace(0.5, 1.0, 200)
    ax.plot(mu, 1 / (2 * mu), color=INK, lw=0.8, ls="--")


def _map(ax, data, mu_e, t_e, **kw):
    im = ax.pcolormesh(mu_e, t_e, np.ma.masked_invalid(data).T, **kw)
    _boundary(ax)
    ax.set(xlim=(mu_e[0], mu_e[-1]), ylim=(t_e[0], t_e[-1]))
    return im


def plot_ntri(res, P):
    """Paper Fig. 3: number of triangles N_tri(mu, t) at fixed k1."""
    nb = max(res)
    nt = res[nb]["ntri"][0]
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    im = _map(ax, np.where(nt > 0, nt, np.nan), res[nb]["mu_edges"], res[nb]["t_edges"], cmap=SEQUENTIAL)
    fig.colorbar(im, ax=ax, label=r"$N_{\rm tri}$")
    ax.set(xlabel=r"$\mu$", ylabel=r"$t$",
           title=rf"triangles per bin, $k_1 = {P['K1']}$ Mpc$^{{-1}}$ (N = {P['N']})")
    ax.text(0.52, 0.52, r"$2\mu t = 1$", color=INK, fontsize=8)
    fig.tight_layout()
    _savefig(fig, P, "ntri_mu_t.png")
    return fig


def plot_multipoles(res, theo, lms, P, title=None, fname=None, theory_label=r"$[\bar B]_{\rm d}$"):
    """Paper Figs. 4-6: per (l, m) row the mean map, Delta = |mean - theory| / sigma_mean,
    and the three 1-D cuts with error bars (ERRBAR_SIGMA x sigma_mean)."""
    fig, axes = plt.subplots(len(lms), 3, figsize=(12, 3.0 * len(lms)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    for row, (l, m) in enumerate(lms):
        nb, mean, sig = _stats(res, P, l, m)
        mu_e, t_e = res[nb]["mu_edges"], res[nb]["t_edges"]
        th = theo[nb][0, :, :, _idx(l, m)]
        ok = res[nb]["relative_support"][0, :, :, _idx(l, m)] > 1e-6
        mean_m = np.where(ok, mean, np.nan)
        a = axes[row, 0]
        nrm = _symnorm(mean_m)
        im = _map(a, mean_m, mu_e, t_e, cmap=DIVERGING, norm=nrm)
        cb = fig.colorbar(im, ax=a, label=rf"$\bar B_{l}^{m}$")
        v = nrm.vmax
        cb.set_ticks([-v, -v / 10, 0, v / 10, v], labels=[f"{x:.2g}" for x in (-v, -v / 10, 0, v / 10, v)])
        a.set(ylabel=r"$t$")
        a.text(0.03, 0.04, rf"$\bar B_{l}^{m}$", transform=a.transAxes, color=INK)
        a = axes[row, 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            delta = np.abs(mean_m - th) / sig
        im = _map(a, delta, mu_e, t_e, cmap=DELTA_CMAP, norm=DELTA_NORM)
        fig.colorbar(im, ax=a, label=rf"$\Delta_{l}^{m}$", ticks=[0, 1, 3, 5, 7])
        a.text(0.03, 0.04, rf"$\Delta_{l}^{m}$", transform=a.transAxes, color=INK)
        a = axes[row, 2]
        cut, s_idx = _cuts(mean_m, mu_e, t_e)
        cth = _cut_values(th, mu_e, t_e, s_idx)
        csg = _cut_values(sig, mu_e, t_e, s_idx)
        k = P["ERRBAR_SIGMA"][l]
        for name in ("linear", "Lisos", "Sisos"):
            x, y = cut[name]
            ls = {"linear": "--", "Lisos": "-", "Sisos": "-."}[name]
            a.plot(x, cth[name], ls, color=SERIES[name], lw=2, label=LABEL[name] + " theory")
            a.errorbar(x, y, yerr=k * csg[name], fmt="o", ms=4.5, color=SERIES[name], mec="white",
                       mew=0.8, elinewidth=1.2, capsize=2, label=None)
        allv = np.concatenate([np.ravel(v) for v in cth.values()] + [np.ravel(cut[n][1]) for n in cut])
        allv = allv[np.isfinite(allv)]
        if allv.size and np.all(allv > 0) and allv.max() / allv.min() > 30:
            a.set_yscale("log")          # signed multipoles keep a linear axis
        a.set(ylabel=rf"$B_{l}^{m}$")
        a.axhline(0, color=GRID, lw=0.8, zorder=0)
        if row == 0:
            a.legend(fontsize=7.5, loc="best", title=f"points: estimator, bars {k}$\\sigma$", title_fontsize=7.5)
    for a in axes[-1, :2]:
        a.set_xlabel(r"$\mu$")
    axes[-1, 2].set_xlabel(r"$\mu$ (L, S isosceles) or $t$ (linear)")
    R = res[P["BINS"][lms[0][0]]]["blm"].shape[0]
    fig.suptitle(title or (rf"$k_1 = {P['K1']}$ Mpc$^{{-1}}$, {R} realisations, N = {P['N']}, "
                           rf"theory = {theory_label}, $\sigma$ = " + ("error of the mean" if P.get("SIGMA", "mean") == "mean"
                                                      else "rms of one realisation")), y=1.0)
    fig.tight_layout()
    if fname:
        _savefig(fig, P, fname)
    return fig


def runtime_scaling(P):
    """Paper Fig. 2: time of the FFT step (T_I) and of the triangle step (T_II), and
    N_tri, for all closed triangles up to N/3 (fields generated in memory)."""
    rows = []
    for N in P["RUNTIME_NG"]:
        d, hdr = blm.generate_field(None, N=N, Lbox=P["L"], n=P["PK_INDEX"], fnl=P["FNL"],
                                    beta=P["BETA"], seed=7, nthreads=P["NTHREADS"], return_field=True)
        st = blm.Setup(N, P["L"], rings=blm.rings_doubling(N / 3, per_block=P["RING_PER_BLOCK"]),
                       k_min=0, k_max=N / 3, nk=10, nmu=10, nt=10, lmax=6, nthreads=P["NTHREADS"])
        t0 = time.time()
        r, tm = blm.bispectrum_multipoles(d, st, Lbox=P["L"], precision=P["PRECISION"],
                                          nthreads=P["NTHREADS"], return_timing=True)
        wall = time.time() - t0
        T1 = tm["field_fft_s"] + tm["fft_s"]
        rows.append(dict(N=N, T_I=T1, T_II=wall - T1, ntri=float(r.ntri.sum()), wall=wall))
        print(f"N = {N:4d}: T_I = {T1:7.2f} s, T_II = {wall - T1:7.2f} s, N_tri = {r.ntri.sum():.3e}")
    return rows


def plot_runtime(rows, P):
    N = np.array([r["N"] for r in rows], float)
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for key, col, p, lab in (("T_I", SERIES["Sisos"], 3, r"$T_{\rm I}$ (FFTs)"),
                             ("T_II", SERIES["Lisos"], 4, r"$T_{\rm II}$ (triangles)")):
        y = np.array([r[key] for r in rows])
        ax.loglog(N, y, "o-", color=col, label=lab)
        ax.loglog(N, y[-1] * (N / N[-1]) ** p, "--", color=col, lw=1.2, label=rf"$\propto N_g^{p}$")
    ax.set(xlabel=r"$N_g$", ylabel=f"time [s] ({P['NTHREADS']} threads)")
    fig.tight_layout()
    fig2, bx = plt.subplots(figsize=(5.2, 3.2))
    nt = np.array([r["ntri"] for r in rows])
    bx.loglog(N, nt, "o-", color=SERIES["linear"], label=r"$N_{\rm tri}$")
    bx.loglog(N, nt[-1] * (N / N[-1]) ** 6, "--", color=SERIES["linear"], lw=1.2, label=r"$\propto N_g^6$")
    bx.set(xlabel=r"$N_g$", ylabel="closed triangles")
    for a in (ax, bx):
        a.legend(fontsize=8)
    fig2.tight_layout()
    _savefig(fig, P, "runtime.png")
    _savefig(fig2, P, "ntri_scaling.png")
    return fig, fig2


# ---------------------------------------------------------------------------
# Binning weights
# ---------------------------------------------------------------------------
def cell_weights_demo(P):
    """Grid-by-grid search on a small grid: per-cell B_rep / B_exact for both
    representatives (mean ring radius = 'midpoint', and 'triangle_rms')."""
    N = P["WEIGHT_DEMO_N"]
    rings = blm.rings_doubling(N / 3, per_block=P["WEIGHT_DEMO_PER_BLOCK"])
    st = blm.Setup(N, P["L"], rings=rings, k_max=N / 3, nk=4, nmu=6, nt=6, nthreads=P["NTHREADS"])
    out = {}
    for rep in ("midpoint", "triangle_rms"):
        t0 = time.time()
        out[rep] = bw.cell_weights_direct(N, P["L"], st.ring_lo, st.ring_hi, st.k_edges_grid,
                                          st.mu_edges, st.t_edges, 6, rep, P["PK_INDEX"], P["BETA"],
                                          pmax=st.pmax)
        w = out[rep]["w_cell"][out[rep]["good"]]
        print(f"{rep:12s}: {len(w)} cells, {int(out[rep]['n_tri'].sum()):,} triangles searched "
              f"({time.time() - t0:.0f} s); B_rep/B_exact median {np.median(w):.3f}, "
              f"5-95 % [{np.percentile(w, 5):.3f}, {np.percentile(w, 95):.3f}]")
    return out


def plot_cell_weights(cw, P):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for a, rep in zip(ax, ("midpoint", "triangle_rms")):
        c = cw[rep]
        g = c["good"] & np.isfinite(c["w_cell"])
        widths = np.unique(c["max_ring_width"][g])
        data = [c["w_cell"][g & (c["max_ring_width"] == w)] for w in widths]
        bp = a.boxplot(data, positions=np.arange(len(widths)), widths=0.55, showfliers=False,
                       patch_artist=True, medianprops=dict(color=INK, lw=1.5))
        for b in bp["boxes"]:
            b.set(facecolor="#9dc8f7", edgecolor="#1757ac")
        a.axhline(1, color=GRID, lw=1, zorder=0)
        a.set_xticks(np.arange(len(widths)), [f"{w:g}" for w in widths])
        a.set(xlabel="widest ring of the cell [grid units]",
              title={"midpoint": "representative = mean ring radius (paper)",
                     "triangle_rms": "representative = rms triangle (beam default)"}[rep])
    ax[0].set_ylabel(r"cell weight  $B_{\rm rep}/\langle B\rangle_{\rm cell}$")
    fig.suptitle(f"Grid-by-grid search, N = {P['WEIGHT_DEMO_N']}: model at the representative "
                 "triangle vs the average over all closed triangles of the cell", y=1.02)
    fig.tight_layout()
    _savefig(fig, P, "cell_weights_demo.png")
    return fig


def weights(setups, P):
    """Bin-level weights for every binning, computed once and cached on disk."""
    cache = os.path.join(P["RESULTS_DIR"], "weights_cache")
    return {nb: bw.binning_weights(st, P["PK_INDEX"], P["BETA"], cache_dir=cache,
                                   nthreads=P["NTHREADS"]) for nb, st in setups.items()}


def plot_weight_maps(wts, P, lms=((0, 0), (2, 0), (2, 2), (4, 0))):
    fig, axes = plt.subplots(len(lms), 3, figsize=(11, 3.0 * len(lms)), squeeze=False)
    names = (("W_cell", r"$W_{\rm cell} = [B]_{\rm rep}/[B]_{\rm exact}$"),
             ("W_disc", r"$W_{\rm disc} = [B]_{\rm c}/[B]_{\rm rep}$"),
             ("W_tot", r"$W_{\rm tot} = [B]_{\rm c}/[B]_{\rm exact}$"))
    norm = plt.Normalize(0.5, 1.5)
    for row, (l, m) in enumerate(lms):
        nb = P["BINS"][l]
        e = shape_edges(nb)
        for col, (key, lab) in enumerate(names):
            a = axes[row, col]
            im = _map(a, wts[nb][key][0, :, :, _idx(l, m)], e, e, cmap=DIVERGING, norm=norm)
            a.set_title(f"{lab},  $(\\ell,m)=({l},{m})$")
            if col == 0:
                a.set_ylabel(r"$t$")
            if row == len(lms) - 1:
                a.set_xlabel(r"$\mu$")
        fig.colorbar(im, ax=axes[row, :].tolist(), label="weight (1 = no correction)", shrink=0.9)
    fig.suptitle("Analytic binning weights (white: multipole crosses zero, ratio undefined)", y=1.0)
    _savefig(fig, P, "weight_maps.png")
    return fig


def weighted_summary(res, wts, P, lms):
    """chi^2 per bin of the mean estimate against two theories.

    Multiplying the estimate by a weight W = target / source rescales its error
    by the same W, so  (W x estimate) vs target  has exactly the chi^2 of
    estimate vs source.  Hence two numbers per multipole tell the whole story:
      vs [B]_rep   : the paper's comparison (step-1 cell binning NOT modelled)
      vs [B]_exact : step-1 binning modelled; identical to (x W_cell vs [B]_rep)
                     and to (x W_tot vs [B]_c).
    """
    rows = []
    s = P["FNL"] * P["PK_AMP"] ** 2          # weights were computed with f_NL = A = 1
    for l, m in lms:
        nb = P["BINS"][l]
        j = _idx(l, m)
        w = wts[nb]
        ok = res[nb]["relative_support"][0, :, :, j] > 1e-6
        line = {"(l,m)": f"({l},{m})"}
        _, mean, sig = _stats(res, P, l, m)
        for name, target in (("vs [B]_rep (paper)", w["B_rep"]), ("vs [B]_exact (= weighted)", w["B_exact"])):
            th = s * target[0, :, :, j]
            g = ok & np.isfinite(mean) & np.isfinite(th) & (sig > 0)
            line[name] = float(np.mean(((mean - th) / sig)[g] ** 2)) if g.any() else np.nan
        bias = s * (w["B_rep"] - w["B_exact"])[0, :, :, j]
        g = ok & np.isfinite(bias) & (sig > 0)
        line["|step-1 bias|/sigma (median)"] = float(np.median(np.abs(bias[g] / sig[g]))) if g.any() else np.nan
        rows.append(line)
    hdr = list(rows[0].keys())
    print(("{:>7s}" + "{:>30s}" * (len(hdr) - 1)).format(*hdr))
    for r in rows:
        print(("{:>7s}" + "{:>30.2f}" * (len(hdr) - 1)).format(*r.values()))
    print("chi^2 = mean of [(mean estimate - theory)/sigma_mean]^2 over well-conditioned bins (~1: agreement).")
    return rows


def plot_weighted(res, wts, P, lms=((0, 0), (2, 0), (2, 2), (4, 0))):
    """For each multipole: the L-isosceles and linear cuts, raw against [B]_rep,
    corrected by W_cell against [B]_rep, corrected by W_tot against [B]_c."""
    s = P["FNL"] * P["PK_AMP"] ** 2
    cols = (("no weights", None, "B_rep", r"$[B]_{\rm rep}$ (= $[\bar B]_{\rm d}$)"),
            (r"$\times W_{\rm cell}$", "W_cell", "B_rep", r"$[B]_{\rm rep}$"),
            (r"$\times W_{\rm tot}$", "W_tot", "B_c", r"$[B]_{\rm c}$ (continuum)"))
    fig, axes = plt.subplots(len(lms), 3, figsize=(12, 2.9 * len(lms)), squeeze=False, sharey="row")
    for row, (l, m) in enumerate(lms):
        nb = P["BINS"][l]
        j = _idx(l, m)
        e = shape_edges(nb)
        ok = res[nb]["relative_support"][0, :, :, j] > 1e-6
        for col, (title, wkey, tkey, tlab) in enumerate(cols):
            a = axes[row, col]
            factor = None if wkey is None else wts[nb][wkey][0, :, :, j]
            _, mean, sig = _stats(res, P, l, m, factor)
            mean = np.where(ok, mean, np.nan)
            th = s * wts[nb][tkey][0, :, :, j]
            cut, s_idx = _cuts(mean, e, e)
            cth, csg = _cut_values(th, e, e, s_idx), _cut_values(sig, e, e, s_idx)
            for name in ("linear", "Lisos"):
                x, y = cut[name]
                a.plot(x, cth[name], "--" if name == "linear" else "-", color=SERIES[name], lw=2,
                       label=LABEL[name] + ": " + tlab)
                a.errorbar(x, y, yerr=3 * csg[name], fmt="o", ms=4.5, color=SERIES[name], mec="white",
                           mew=0.8, elinewidth=1.2, capsize=2)
            if wkey is None:
                cex = _cut_values(s * wts[nb]["B_exact"][0, :, :, j], e, e, s_idx)
                for name in ("linear", "Lisos"):
                    a.plot(cut[name][0], cex[name], ":", color=INK, lw=1.3,
                           label=r"$[B]_{\rm exact}$" if name == "linear" else None)
            a.axhline(0, color=GRID, lw=0.8, zorder=0)
            a.set_title(f"$(\\ell,m)=({l},{m})$, {title}")
            if row == 0:
                a.legend(fontsize=7)
            if col == 0:
                a.set_ylabel(rf"$B_{l}^{m}$")
            if row == len(lms) - 1:
                a.set_xlabel(r"$\mu$ (L isosceles) or $t$ (linear)")
    fig.suptitle("Measured mean (points, 3$\\sigma$ bars) with and without binning weights", y=1.0)
    fig.tight_layout()
    _savefig(fig, P, "weighted_cuts.png")
    return fig


def weights_for_representative(P, representative):
    """Weights for another cell representative (analytic only; nothing is re-measured)."""
    Q = dict(P, REPRESENTATIVE=representative)
    return weights(make_setups(Q), Q)


def weight_table(wsets, P, lms=((0, 0), (2, 0), (2, 1), (2, 2), (4, 0), (4, 2), (6, 0))):
    """Median and 5-95 % range of every weight, for each set of weights in `wsets`
    (dict: name -> output of weights())."""
    print(f"{'weights':>14s} {'(l,m)':>6s} " + " ".join(f"{k:>26s}" for k in ("W_cell", "W_disc", "W_tot")))
    for name, wts in wsets.items():
        for l, m in lms:
            nb = P["BINS"][l]
            j = _idx(l, m)
            cells = []
            for key in ("W_cell", "W_disc", "W_tot"):
                w = wts[nb][key][0, :, :, j]
                ok = np.isfinite(w) & (wts[nb]["relative_support"][0, :, :, j] > 1e-6)
                cells.append(f"{np.median(w[ok]):6.3f} [{np.percentile(w[ok], 5):6.3f},{np.percentile(w[ok], 95):6.3f}]"
                             if ok.any() else "-")
            print(f"{name:>14s} {f'({l},{m})':>6s} " + " ".join(f"{c:>26s}" for c in cells))
    print("median [5 %, 95 %] over (mu, t) bins at k1; 1 = no correction")


def fnl_order_test(P, seeds=(1, 2, 3), workdir=None):
    """Separate the O(f_NL^3) part of the test field's bispectrum from the tree level.

    For the same Gaussian seed, fields with +f and -f give
        T(f) = [B(f) - B(-f)] / 2f = B_tree + noise + c f^2
    (even orders, including the Gaussian noise, cancel). With f = 0.5 and 0.25,
    c f^2 is the cubic correction and (4 T(0.25) - T(0.5)) / 3 the tree level.
    Uses the 11 x 11 binning; fields are written to `workdir` and deleted.
    """
    workdir = workdir or os.path.join(P["DATA_DIR"], "fnl_test")
    os.makedirs(workdir, exist_ok=True)
    st = make_setups(dict(P, BINS={0: 11, 2: 11, 4: 11, 6: 11}))[11]
    ex = weights({11: st}, P)[11]["B_exact"][0]
    f0 = abs(P["FNL"])
    T = {f0: [], f0 / 2: []}
    for seed in seeds:
        B = {}
        for f in (f0, -f0, f0 / 2, -f0 / 2):
            path = os.path.join(workdir, f"f{f}_s{seed}.brb")
            blm.generate_field(path, N=P["N"], Lbox=P["L"], n=P["PK_INDEX"], A=P["PK_AMP"], fnl=f,
                               beta=P["BETA"], seed=seed, nthreads=P["NTHREADS"])
            B[f] = blm.bispectrum_multipoles(path, st, precision=P["PRECISION"], nthreads=P["NTHREADS"]).blm[0]
            os.remove(path)
        for f in (f0, f0 / 2):
            T[f].append((B[f] - B[-f]) / (2 * f))
    T1, T2 = np.mean(T[f0], 0), np.mean(T[f0 / 2], 0)
    c = (T1 - T2) / (f0 ** 2 - (f0 / 2) ** 2)
    tree = T2 - (f0 / 2) ** 2 * c
    amp = P["PK_AMP"] ** 2
    print(f"{'(l,m)':>6s} {'measured/[B]_exact':>20s} {'cubic term':>12s} {'tree level/[B]_exact':>22s}")
    for l, m in ((0, 0), (2, 0), (2, 2), (4, 0)):
        j = _idx(l, m)
        e = amp * ex[..., j]
        ok = np.isfinite(e) & (np.abs(e) > 0.05 * np.nanmax(np.abs(e)))
        print(f"{f'({l},{m})':>6s} {np.median((T1[..., j] / e)[ok]):20.4f} "
              f"{np.median((f0 ** 2 * c[..., j] / e)[ok]):+12.4f} {np.median((tree[..., j] / e)[ok]):22.4f}")
    print(f"(medians over bins with |B| > 5 % of max; f_NL = {f0}, {len(seeds)} seeds)")
    return dict(T=T1, cubic=f0 ** 2 * c, tree=tree, B_exact=amp * ex)
