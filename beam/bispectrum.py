"""Bispectrum multipoles B_l^m(k1, mu, t): measurement, binned theory,
adaptive 4-mode memory/storage execution, and work estimation."""
import ctypes as C
import json
import os
import sys
import time

import numpy as np

from . import io
from ._lib import PROGRESS, lib, resolve_threads
from .geometry import Setup
from .system import resolve_execution_policy, select_mode


class BlmResult:
    """Binned redshift-space bispectrum multipoles B_l^m(k1, mu, t)."""

    def __init__(self, num, den, bstat, ncfg, setup_info, kind, norm, meta=None):
        self.num, self.den = num, den
        self.bstat, self.nconfig = bstat, ncfg
        self.info = dict(setup_info)
        self.kind = kind
        self.norm = float(norm)
        self.meta = dict(meta or {})
        self.ells = np.asarray(self.info["ells"])
        self.ms = np.asarray(self.info["ms"])
        self.k_edges = np.asarray(self.info["k_edges"])
        self.mu_edges = np.asarray(self.info["mu_edges"])
        self.t_edges = np.asarray(self.info["t_edges"])

    @property
    def supported(self):
        """Resolvable angular support; tiny roundoff at harmonic nodes is absent.

        The floor is a squared floating-point angular roundoff bound, scaled by
        triangle count and the harmonic addition-theorem bound. Raw accumulators
        remain available, including values below this numerical support floor.
        """
        floor = (self.ntri[..., None] * (64 * np.finfo(np.float64).eps) ** 2
                 * (2 * self.ells + 1) / (4 * np.pi))
        return np.isfinite(self.den) & (self.den > floor) & (self.ntri[..., None] > 0)

    @property
    def relative_support(self):
        """Angular conditioning of every (bin, l, m): den / (ntri / 4 pi).

        For triangle orientations spread over the sphere <|Y_lm|^2> = 1/(4 pi),
        so this is ~1 for a well-sampled multipole.  Values far below 1 (e.g.
        high m in bins whose triangles are nearly aligned with the line of
        sight) mean the estimate divides by a tiny harmonic weight and is
        dominated by noise.  NaN where a bin has no triangles.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.ntri[..., None] > 0,
                            self.den * (4 * np.pi) / self.ntri[..., None], np.nan)

    def blm_masked(self, min_support=1e-6):
        """B_lm with poorly conditioned elements (relative_support < min_support)
        set to NaN, in addition to the unsupported ones already NaN in ``blm``."""
        out = self.blm
        with np.errstate(invalid="ignore"):
            out[~(self.relative_support >= min_support)] = np.nan
        return out

    @property
    def blm(self):
        pref = np.sqrt((2 * self.ells + 1) / (4 * np.pi)) * self.norm
        with np.errstate(divide="ignore", invalid="ignore"):
            out = pref * self.num / self.den
        out[~self.supported] = np.nan
        return out

    @property
    def ntri(self):
        return self.bstat[..., 0]

    def _mean(self, i):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.bstat[..., 0] > 0, self.bstat[..., i] / self.bstat[..., 0], np.nan)

    @property
    def k1(self):
        return self._mean(1)

    @property
    def mu(self):
        return self._mean(2)

    @property
    def t(self):
        return self._mean(3)

    @property
    def k_centers(self):
        return 0.5 * (self.k_edges[1:] + self.k_edges[:-1])

    @property
    def mu_centers(self):
        return 0.5 * (self.mu_edges[1:] + self.mu_edges[:-1])

    @property
    def t_centers(self):
        return 0.5 * (self.t_edges[1:] + self.t_edges[:-1])

    def index(self, l, m):
        if l % 2 or l < 0 or l > self.ells.max() or m < 0 or m > l:
            raise KeyError(f"(l, m) = ({l}, {m}) not available")
        return (l // 2) ** 2 + m

    def get(self, l, m):
        return self.blm[..., self.index(l, m)]

    def rebin(self, fk=1, fmu=1, ft=1):
        nk, nmu, nt, _ = self.num.shape
        if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or x < 1 for x in (fk, fmu, ft)):
            raise ValueError("rebin factors must be positive integers")
        if nk % fk or nmu % fmu or nt % ft:
            raise ValueError("rebin factors must divide the number of bins")

        def red(a):
            tail = a.shape[3:]
            a = a.reshape(nk // fk, fk, nmu // fmu, fmu, nt // ft, ft, *tail)
            return a.sum(axis=(1, 3, 5))

        info = dict(self.info)
        info["k_edges"] = self.k_edges[::fk]
        info["mu_edges"] = self.mu_edges[::fmu]
        info["t_edges"] = self.t_edges[::ft]
        return BlmResult(
            red(self.num), red(self.den), red(self.bstat), red(self.nconfig),
            info, self.kind, self.norm, self.meta,
        )

    def save(self, path):
        meta_js = json.dumps(self.meta, default=str)
        np.savez_compressed(
            path,
            num=self.num, den=self.den, bstat=self.bstat, nconfig=self.nconfig,
            ells=self.ells, ms=self.ms, k_edges=self.k_edges, mu_edges=self.mu_edges,
            t_edges=self.t_edges, kind=self.kind, norm=self.norm,
            meta_json=np.array(meta_js),
        )

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        info = dict(
            ells=z["ells"], ms=z["ms"], k_edges=z["k_edges"],
            mu_edges=z["mu_edges"], t_edges=z["t_edges"],
        )
        if "meta_json" in z:
            meta = json.loads(str(z["meta_json"]))
        elif "meta" in z:
            meta = {"saved_meta": str(z["meta"])}
        else:
            meta = {}
        return BlmResult(
            z["num"], z["den"], z["bstat"], z["nconfig"], info,
            str(z["kind"]), float(z["norm"]), meta,
        )

    def to_table(self, path=None, l=None, m=None):
        nk, nmu, nt, nlm = self.num.shape
        ik, im, it = np.meshgrid(np.arange(nk), np.arange(nmu), np.arange(nt), indexing="ij")
        cols = [
            ik.ravel(), im.ravel(), it.ravel(),
            self.k1.ravel(), self.mu.ravel(), self.t.ravel(), self.ntri.ravel(),
        ]
        names = ["ik", "imu", "it", "k1", "mu", "t", "ntri"]
        b = self.blm
        sel = range(nlm) if l is None else [self.index(l, m)]
        for j in sel:
            cols.append(b[..., j].ravel())
            names.append(f"B_{self.ells[j]}_{self.ms[j]}")
        tab = np.stack(cols, axis=1)
        tab = tab[self.ntri.ravel() > 0]
        if path:
            np.savetxt(path, tab, header="  ".join(names))
        return tab

    def __repr__(self):
        nk, nmu, nt, nlm = self.num.shape
        filled = int(np.count_nonzero(self.ntri > 0))
        return (
            f"<BlmResult {self.kind}: {nk} k1 x {nmu} mu x {nt} t bins, "
            f"{nlm} multipoles (lmax={self.ells.max()}), {filled} bins with triangles>"
        )


# ---------------------------------------------------------------------------
def _setup_info(s):
    return dict(
        ells=s.ells, ms=s.ms, k_edges=s.k_edges,
        mu_edges=s.mu_edges, t_edges=s.t_edges,
    )


def _make_progress(show, label):
    if not show:
        return None
    t0 = time.time()
    state = {"last": -1}

    def cb(frac):
        pct = min(100, int(100 * frac))
        if pct != state["last"]:
            state["last"] = pct
            el = time.time() - t0
            eta = el * (1 - frac) / frac if frac > 1e-6 else float("nan")
            sys.stdout.write(f"\r{label}: {pct:3d}%  elapsed {el:7.1f}s  eta {eta:7.1f}s")
            sys.stdout.flush()
        return 0

    return PROGRESS(cb)


def _expand_active(s, arr_active, tail_shape, dtype=np.float64):
    full = np.zeros((s.nk * s.nmu * s.nt,) + tail_shape, dtype=dtype)
    full[s.active_raw_indices] = arr_active.reshape((s.nactive_bins,) + tail_shape)
    return full.reshape((s.nk, s.nmu, s.nt) + tail_shape)


def _maybe_load_wisdom(wisdom_dir):
    if not wisdom_dir:
        return None, None
    os.makedirs(wisdom_dir, exist_ok=True)
    wf32 = os.path.join(wisdom_dir, "fftwf_wisdom.dat").encode("utf-8")
    wf64 = os.path.join(wisdom_dir, "fftw_wisdom.dat").encode("utf-8")
    lib.blm_import_wisdom(wf32, wf64)
    return wf32, wf64


def _maybe_save_wisdom(wf32, wf64):
    if wf32 or wf64:
        lib.blm_export_wisdom(wf32 or b"", wf64 or b"")


def _run_engine(s, coef, coef_g, model, policy, nthreads, fftw_measure, progress, label):
    nab = s.nactive_bins
    mode_theory = 1 if coef_g is not None else 0
    do_fast_model = model is not None and not mode_theory

    need_geom = 1 if s._cached_geom is None else 0
    num_act = np.zeros(nab * s.nlm, dtype=np.float64) if (coef is not None and not mode_theory) else None
    th_act = np.zeros(nab * s.nlm, dtype=np.float64) if (do_fast_model or mode_theory) else None
    den_act = np.zeros(nab * s.nlm, dtype=np.float64) if need_geom else None
    bstat_act = np.zeros(nab * 4, dtype=np.float64) if need_geom else None
    ncfg_act = np.zeros(nab, dtype=np.int64) if need_geom else None
    stats = np.zeros(16 + 5 * s.nlevel + 8, dtype=np.float64)

    lnk = np.zeros(2, dtype=np.float64)
    lnp = np.zeros(2, dtype=np.float64)
    ntab = 0
    fnl = beta = amp = ns = 0.0
    fbar = gbar = None

    if mode_theory:
        fnl = float(model["fnl_scaled"])
    elif do_fast_model:
        fnl, beta = float(model["fnl"]), float(model.get("beta", 0.0))
        if model.get("pk") is not None:
            kk = np.geomspace(0.25 * min(s.kf, 2 * np.pi / s.L[2]), 1.05 * s.k_edges[-1], 4096)
            pp = np.asarray(model["pk"](kk), dtype=np.float64)
            if np.any(pp <= 0) or not np.all(np.isfinite(pp)):
                raise ValueError("pk(k) must be finite and positive over the k range")
            lnk, lnp, ntab = np.log(kk), np.log(pp), len(kk)
        else:
            amp, ns = float(model.get("A", 1.0)), float(model["n"])
        if model.get("cell_average", "ring") == "ring":
            fbar, gbar = ring_averaged_model(s, model)

    wf32, wf64 = _maybe_load_wisdom(policy["wisdom_dir"] if fftw_measure else None)

    coef_is_f32 = 0
    if coef is not None and not mode_theory:
        coef_is_f32 = 1 if coef.dtype == np.complex64 else 0

    ip = np.array([
        s.nring, int(s.has_origin), s.pmax, s.nmode, s.ntrip, s.nlevel,
        s.nk, s.nmu, s.nt, s.lmax,
        int(do_fast_model and fbar is None), ntab,
        int(policy["req_fmt"]), int(policy["allow_bfp16"]),
        resolve_threads(nthreads), int(fftw_measure),
        mode_theory, need_geom, coef_is_f32,
        s.n_plane_triplets, s.nactive_bins,
    ], dtype=np.int64)

    dp = np.array([
        s.ratio, s.kf, fnl, beta, amp, ns, float(policy["ram_budget_bytes"]),
    ], dtype=np.float64)

    cb = _make_progress(progress, label)
    scratch_b = policy["scratch_dir_bytes"]
    rc = lib.blm_run(
        ip, dp, s.rstart, s.ux, s.uy, s.rlo2,
        coef.ctypes.data if coef is not None else None,
        coef_g.ctypes.data if coef_g is not None else None,
        s.tr, s.tq, s.tntri, s.levM, s.levstart,
        s.tp1, s.tp2, s.tp3, s.bin_map,
        s.k_edges, s.mu_edges, s.t_edges,
        np.ascontiguousarray(lnk), np.ascontiguousarray(lnp),
        fbar.ctypes.data if fbar is not None else None,
        gbar.ctypes.data if gbar is not None else None,
        scratch_b if scratch_b else None,
        num_act.ctypes.data if num_act is not None else None,
        den_act.ctypes.data if den_act is not None else None,
        th_act.ctypes.data if th_act is not None else None,
        bstat_act.ctypes.data if bstat_act is not None else None,
        ncfg_act.ctypes.data if ncfg_act is not None else None,
        stats,
        C.cast(cb, C.c_void_p) if cb is not None else None,
    )
    if progress:
        sys.stdout.write("\n")
    if rc == 1:
        raise InterruptedError("bispectrum calculation cancelled; partial results were discarded")
    if rc < 0:
        raise RuntimeError(
            f"blm_run failed (code {rc}); -2 = out of memory, -3 = FFTW plan error, "
            "-4 = internal consistency error, -5 = scratch disk allocation/read/write failure"
        )
    if fftw_measure:
        _maybe_save_wisdom(wf32, wf64)

    if need_geom:
        den_full = _expand_active(s, den_act, (s.nlm,))
        bstat_full = _expand_active(s, bstat_act, (4,))
        ncfg_full = _expand_active(s, ncfg_act, (), dtype=np.int64)
        s._cached_geom = dict(den=den_full, bstat=bstat_full, ncfg=ncfg_full)
    else:
        den_full = s._cached_geom["den"]
        bstat_full = s._cached_geom["bstat"]
        ncfg_full = s._cached_geom["ncfg"]

    num_full = _expand_active(s, num_act, (s.nlm,)) if num_act is not None else None
    th_full = _expand_active(s, th_act, (s.nlm,)) if th_act is not None else None

    fmt_names = {0: "f32", 1: "bfp16", 2: "f64"}
    timing = dict(
        mode=policy["mode"],
        ram_budget_gb=policy["ram_budget_gb"],
        process_budget_gb=policy.get("process_budget_gb"),
        resource_plan=policy.get("resource_plan"),
        fft_s=float(stats[0]),
        kernel_s=float(stats[1]),
        config_s=float(stats[2]),
        n_ring_ffts=float(stats[3]),
        n_configs=float(stats[4]),
        n_pixel_triplets=float(stats[5]),
        wall_s=float(stats[6]),
        peak_pool_gb=float(stats[8] / 1e9),
        peak_scratch_gb=float(stats[9] / 1e9),
        cached_geom_reused=not bool(need_geom),
        levels=[
            dict(
                M=int(s.levM[g]),
                wall_s=float(stats[16 + 5 * g + 0]),
                pool_format=fmt_names.get(int(stats[16 + 5 * g + 1]), "f32"),
                plane_blocks=int(stats[16 + 5 * g + 2]),
                n_ffts=int(stats[16 + 5 * g + 3]),
                pool_gb=float(stats[16 + 5 * g + 4] / 1e9),
            )
            for g in range(s.nlevel)
        ],
    )
    out = dict(num=num_full, den=den_full, thnum=th_full, bstat=bstat_full, ncfg=ncfg_full)
    return out, timing


def ring_averaged_model(s, model):
    beta = float(model.get("beta", 0.0))
    pk = model.get("pk")
    if pk is None:
        amp, ns = float(model.get("A", 1.0)), float(model["n"])
        pk = lambda k: amp * k ** ns
    z2 = (np.arange(s.pmax + 1) * s.ratio) ** 2
    fbar = np.zeros((s.nring, s.pmax + 1), dtype=np.float64)
    gbar = np.zeros((s.nring, s.pmax + 1), dtype=np.float64)
    for r in range(s.nring):
        u2 = s.u2[s.rstart[r]:s.rstart[r + 1]]
        k2 = u2[:, None] + z2[None, :]
        ok = k2 > 0
        k2s = np.where(ok, k2, 1.0)
        R = 1.0 + beta * z2[None, :] / k2s
        P = np.where(ok, pk(np.sqrt(k2s) * s.kf), 0.0)
        if not np.all(np.isfinite(P)) or np.any(P < 0):
            raise ValueError("pk(k) must be finite and non-negative")
        cnt = np.maximum(ok.sum(axis=0), 1)
        fbar[r] = (P * R * ok).sum(axis=0) / cnt
        gbar[r] = (R * ok).sum(axis=0) / cnt
    return np.ascontiguousarray(fbar), np.ascontiguousarray(gbar)


def _model_mode_functions(s, model):
    beta = float(model.get("beta", 0.0))
    pk = model.get("pk")
    if pk is None:
        amp, ns = float(model.get("A", 1.0)), float(model["n"])
        pk = lambda k: amp * k ** ns
    z2 = (np.arange(s.pmax + 1) * s.ratio) ** 2
    k2 = z2[:, None] + s.u2[None, :]
    ok = k2 > 0
    k2s = np.where(ok, k2, 1.0)
    g = np.where(ok, 1.0 + beta * z2[:, None] / k2s, 0.0)
    P = np.where(ok, pk(np.sqrt(k2s) * s.kf), 0.0)
    if not np.all(np.isfinite(P)) or np.any(P < 0):
        raise ValueError("pk(k) must be finite and non-negative")
    f = P * g
    return f, g


def load_coefficients(field, setup, Lbox=None, precision="f32", max_plane_gb=2.5, nthreads=None):
    """Stream-FFT a real-space field and extract only the ring modes F(u, p)
    for 0 <= p <= pmax directly in C (no full-volume intermediate plane array)."""
    if precision not in ("f32", "bfp16", "f64"):
        raise ValueError("precision must be 'f32', 'bfp16', or 'f64'")
    if not np.isfinite(max_plane_gb) or max_plane_gb <= 0:
        raise ValueError("max_plane_gb must be finite and positive")
    if isinstance(field, (str, bytes)) or hasattr(field, "__fspath__"):
        p = os.fsdecode(field)
        if p.endswith(".blmcoef"):
            coef, hdr = io.load_ring_coefficients(p, mmap=True)
            io.validate_coefficient_header(hdr, setup)
            if coef.shape != (setup.pmax + 1, setup.nmode):
                raise ValueError("coefficient cache shape does not match the setup")
            return coef, hdr
    arr, hdr = io.load_any(field, Lbox)
    if tuple(arr.shape) != tuple(setup.N):
        raise ValueError(f"field shape {arr.shape} does not match setup grid {setup.N}")
    for i, key in enumerate(("L1", "L2", "L3")):
        if abs(hdr[key] - setup.L[i]) > 1e-9 * setup.L[i]:
            raise ValueError("field box size does not match the setup")
    arr, field_is_f32 = io.as_c_field(arr)
    out_f32 = 1 if precision in ("f32", "bfp16") else 0
    dt = np.complex64 if out_f32 else np.complex128
    coef = np.empty((setup.pmax + 1, setup.nmode), dtype=dt)
    rc = lib.blm_extract_coefs(
        arr.ctypes.data, field_is_f32, setup.N[0], setup.N[1], setup.N[2],
        setup.pmax, setup.nmode, setup.ux, setup.uy, out_f32,
        coef.ctypes.data, int(max_plane_gb * 1e9), resolve_threads(nthreads),
    )
    del arr
    if rc != 0:
        raise RuntimeError(f"blm_extract_coefs failed (code {rc})")
    hdr = dict(hdr, coefficient_signature=io.coefficient_signature(setup))
    return coef, hdr


def bispectrum_multipoles(field, setup=None, Lbox=None, precision="f32", nthreads=None,
                          mode="auto", ram_budget_gb=None, workspace_gb=None, pool_budget_gb=None,
                          compression="auto", cache_dir=None, ask_mode=False,
                          tile=None, fftw_measure=False, progress=False,
                          return_timing=False, **setup_kwargs):
    """Measure B_l^m(k1, mu, t) for all even l <= lmax and 0 <= m <= l.

    Parameters
    ----------
    field : path to a .brb / .npy / .blmcoef file, or an in-memory 3D ndarray
    setup : a ``beam.Setup`` (built automatically from **setup_kwargs if omitted)
    precision : 'f32' (default), 'bfp16' (2x compressed RAM pool), or 'f64'
    mode : 'auto' (default: hardware audit picks optimal mode), 'cluster_max',
           'ram_fast', 'low_ram_disk', or 'ultra_compact'
    ram_budget_gb : optional total process RAM ceiling in decimal GB; planning reserves
           the input, extracted coefficients, FFT scratch, outputs, and thread buffers.
           ``workspace_gb`` is accepted as an alias for this ceiling.
    pool_budget_gb : optional smaller cap on ring-transform pools (for disk staging
           or recomputation testing), within the total process ceiling.
    compression : 'auto' (default, no lossy quantization), 'none', or explicitly
           'bfp16' (lossy block quantization; validate its error for your science).
    cache_dir : optional directory for FFTW wisdom and bounded disk staging (in low_ram_disk)
    ask_mode : if True, audits the workstation and interactively asks the user
           to confirm or pick one of the 4 execution modes before running
    """
    del tile  # fixed optimal 64-pixel tile in C core; accepted for BARBIE2 API parity
    if setup is None:
        if isinstance(field, (str, bytes, os.PathLike)) and os.fsdecode(field).endswith(".blmcoef"):
            _, hdr = io.load_ring_coefficients(field, mmap=True)
        else:
            _, hdr = io.load_any(field, Lbox)
        if "rings" not in setup_kwargs:
            raise ValueError("pass rings=(lo, hi) or a prebuilt Setup")
        setup = Setup(
            (hdr["N1"], hdr["N2"], hdr["N3"]),
            (hdr["L1"], hdr["L2"], hdr["L3"]),
            nthreads=nthreads,
            **setup_kwargs,
        )
    elif setup_kwargs:
        raise TypeError("setup given: unexpected arguments " + ", ".join(setup_kwargs))

    if ram_budget_gb is None and workspace_gb is not None:
        ram_budget_gb = workspace_gb
    if ask_mode and mode == "auto":
        mode = select_mode(setup=setup, workdir=cache_dir or ".", interactive=True)

    policy = resolve_execution_policy(
        mode=mode, precision=precision, ram_budget_gb=ram_budget_gb,
        compression=compression, cache_dir=cache_dir, setup=setup, nthreads=nthreads, field=field,
        pool_budget_gb=pool_budget_gb,
    )

    t0 = time.time()
    coef, hdr = load_coefficients(
        field, setup, Lbox=Lbox, precision=precision,
        max_plane_gb=policy["max_plane_bytes"] / 1e9, nthreads=nthreads,
    )
    t_fft = time.time() - t0

    out, timing = _run_engine(
        setup, coef, None, None, policy, nthreads, fftw_measure, progress, "beam B_lm"
    )
    coefficient_dtype = str(coef.dtype)
    del coef
    timing["field_fft_s"] = t_fft
    ntot = float(setup.N[0]) * setup.N[1] * setup.N[2]
    norm = setup.volume ** 2 / ntot ** 3
    res = BlmResult(
        out["num"], out["den"], out["bstat"], out["ncfg"], _setup_info(setup),
        "data", norm, dict(header=hdr, precision=precision, mode=policy["mode"],
                           pool_precision=policy["resource_plan"]["precision"],
                           compression="bfp16" if policy["resource_plan"]["lossy_compression"] else "none",
                           lossy_compression=policy["resource_plan"]["lossy_compression"],
                           coefficient_dtype=coefficient_dtype, timing=timing),
    )
    return (res, timing) if return_timing else res


def theory_multipoles(setup, fnl=None, n=None, A=1.0, beta=0.0, pk=None, header=None,
                      cell_average="ring", precision="f64", nthreads=None,
                      mode="auto", ram_budget_gb=None, workspace_gb=None, pool_budget_gb=None,
                      cache_dir=None, progress=False):
    """Binned analytic theory prediction pushed through the exact same cells,
    weights, and bins as the data.

    Angular weights and bin membership use one representative per ring cell in
    every mode; 'exact' refers to mode-by-mode model-amplitude averaging within
    those cells. Check convergence with narrower rings for wide/squeezed cells.

    cell_average='exact' uses beam's single-pass amplitude-normalized real
    (Df, Dg) kernel (~6x faster than BARBIE2's 3-pass polarization formula and
    completely free of (f+g)^3 - (f-g)^3 float32 cancellation at large/small P(k)).
    """
    if cell_average not in ("exact", "ring", "representative"):
        raise ValueError("cell_average must be 'exact', 'ring' or 'representative'")
    if header is not None:
        if not isinstance(header, dict):
            header, _ = io.read_header(str(header))
        fnl = header["fnl"] if fnl is None else fnl
        if pk is None:
            n = header.get("n") if n is None else n
            if header.get("A") is not None:
                A = header["A"]
        beta = header.get("beta", beta)
    if fnl is None or (n is None and pk is None):
        raise ValueError("need fnl and either n (power-law index) or pk")

    if ram_budget_gb is None and workspace_gb is not None:
        ram_budget_gb = workspace_gb

    if not all(np.isfinite(v) for v in (fnl, beta, A)) or (n is not None and not np.isfinite(n)) or A < 0:
        raise ValueError("model parameters must be finite and A must be non-negative")

    model = dict(
        fnl=float(fnl), beta=float(beta), A=float(A),
        n=float(n) if n is not None else 0.0, pk=pk, cell_average=cell_average,
    )

    if cell_average == "exact":
        prec = "f32" if precision in ("f32", "bfp16") else "f64"
        policy = resolve_execution_policy(
            mode=mode, precision=prec, ram_budget_gb=ram_budget_gb,
            compression="none", cache_dir=cache_dir, setup=setup, nthreads=nthreads, pool_budget_gb=pool_budget_gb,
        )
        f, g = _model_mode_functions(setup, model)
        sf = float(np.max(np.abs(f)))
        sg = float(np.max(np.abs(g)))
        if sf == 0.0 or sg == 0.0 or model["fnl"] == 0.0:
            # Run fast geometry-only pass if needed, zero numerator
            out, timing = _run_engine(
                setup, None, None,
                dict(fnl=0.0, beta=0.0, A=1.0, n=0.0, pk=None, cell_average="representative"),
                policy, nthreads, False, progress, "beam exact theory",
            )
            out["thnum"] = np.zeros_like(out["den"])
        else:
            f_norm = np.ascontiguousarray(f / sf, dtype=np.float64)
            g_norm = np.ascontiguousarray(g / sg, dtype=np.float64)
            del f, g
            model_sc = dict(model, fnl_scaled=model["fnl"] * (sf * sf * sg))
            out, timing = _run_engine(
                setup, f_norm, g_norm, model_sc, policy, nthreads, False,
                progress, "beam exact theory",
            )
            del f_norm, g_norm
    else:
        policy = resolve_execution_policy(
            mode=mode, precision="f32", ram_budget_gb=ram_budget_gb,
            compression="none", cache_dir=cache_dir, setup=setup, nthreads=nthreads, pool_budget_gb=pool_budget_gb, geometry_only=True,
        )
        out, timing = _run_engine(
            setup, None, None, model, policy, nthreads, False, progress, "beam theory"
        )

    return BlmResult(
        out["thnum"], out["den"], out["bstat"], out["ncfg"], _setup_info(setup),
        "theory", 1.0,
        dict(model={k: v for k, v in model.items() if k != "pk"}, timing=timing),
    )


def estimate_work(setup, nthreads=None, ns_per_pixel_triplet=None):
    """Dry run counting exact active cells, pixel-triplet operations, and
    memory footprints across formats without touching field data."""
    policy = resolve_execution_policy(mode="ram_fast", precision="f32", setup=setup, nthreads=nthreads, geometry_only=True)
    out, timing = _run_engine(
        setup, None, None,
        dict(fnl=0.0, n=0.0, A=1.0, beta=0.0, pk=None, cell_average="representative"),
        policy, nthreads, False, False, "",
    )
    res = dict(
        n_cells=timing["n_configs"],
        n_pixel_triplets=timing["n_pixel_triplets"],
        bins_with_triangles=int(np.count_nonzero(out["bstat"][..., 0] > 0)),
        shared_pool_gb_f32=float(setup.shared_pool_bytes("f32").max() / 1e9),
        shared_pool_gb_bfp16=float(setup.shared_pool_bytes("bfp16").max() / 1e9),
        coefficients_gb_f32=8.0 * (setup.pmax + 1) * setup.nmode / 1e9,
        coefficients_gb_f64=16.0 * (setup.pmax + 1) * setup.nmode / 1e9,
        recommended_mode=policy["profile"].recommended_mode,
        dry_run_s=timing["wall_s"],
    )
    if ns_per_pixel_triplet:
        res["kernel_core_hours"] = res["n_pixel_triplets"] * ns_per_pixel_triplet * 1e-9 / 3600
    return res
