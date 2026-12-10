"""Hardware audit and explicit resource planning (all GB values are decimal).

``ram_budget_gb`` bounds estimated total process RAM, including the input,
coefficients, FFT buffers, thread scratch and output. ``pool_budget_gb`` can
separately restrict the transformed-ring working pool. Lossy compression is
used only when explicitly requested; ``compression='auto'`` preserves f32.
"""
from dataclasses import dataclass
import math
import os
import platform
import shutil

import numpy as np

from ._lib import has_avx2, max_threads, resolve_threads

VALID_MODES = ("auto", "cluster_max", "ram_fast", "low_ram_disk", "ultra_compact")
MODE_DESCRIPTIONS = {
    "cluster_max": "Large node: full RAM pools when feasible, bounded RAM windows otherwise",
    "ram_fast": "Workstation: RAM pools or bounded recomputed plane windows, no scratch files",
    "low_ram_disk": "RAM plus SSD: fitting pools in RAM; stage larger pools once to bounded scratch files",
    "ultra_compact": "Constrained RAM/storage: smaller recomputed RAM windows, no scratch files",
}


@dataclass
class SystemProfile:
    cpu_model: str
    n_cores: int
    avx2_fma: bool
    total_ram_gb: float
    avail_ram_gb: float
    total_disk_gb: float
    free_disk_gb: float
    workdir: str
    recommended_mode: str
    peak_level_f32_gb: float = 0.0
    peak_level_bfp16_gb: float = 0.0

    def summary(self):
        lines = [
            "beam hardware audit (decimal GB)",
            f"  CPU: {self.cpu_model}; {self.n_cores} available threads; AVX2/FMA: {self.avx2_fma}",
            f"  RAM: {self.total_ram_gb:.2f} GB effective total, {self.avail_ram_gb:.2f} GB available",
            f"  Disk ({self.workdir}): {self.total_disk_gb:.1f} GB total, {self.free_disk_gb:.1f} GB free",
        ]
        if self.peak_level_f32_gb:
            lines.append(f"  Largest full pool: {self.peak_level_f32_gb:.3f} GB f32; "
                         f"{self.peak_level_bfp16_gb:.3f} GB optional bfp16")
        lines.append(f"  Recommended: {self.recommended_mode}: {MODE_DESCRIPTIONS[self.recommended_mode]}")
        return "\n".join(lines)


def _read_cpu_model():
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def _cgroup_remaining():
    """Return effective (limit, remaining) bytes, supporting nested v1/v2 cgroups."""
    candidates = [("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                  ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")]
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as f:
            for line in f:
                _, controllers, rel = line.strip().split(":", 2)
                rel = rel.lstrip("/")
                if not controllers or "memory" in controllers.split(","):
                    root = "/sys/fs/cgroup" if not controllers else "/sys/fs/cgroup/memory"
                    base = os.path.normpath(os.path.join(root, rel))
                    limit_name = "memory.max" if not controllers else "memory.limit_in_bytes"
                    used_name = "memory.current" if not controllers else "memory.usage_in_bytes"
                    # Parent cgroups may impose a limit even when this leaf
                    # reports 'max'; honor every visible enclosing constraint.
                    while base == root or base.startswith(root + "/"):
                        candidates.append((base + "/" + limit_name, base + "/" + used_name))
                        if base == root:
                            break
                        base = os.path.dirname(base)
    except (OSError, ValueError):
        pass
    limits = []
    for lp, up in candidates:
        try:
            with open(lp, encoding="ascii") as f:
                limit = int(f.read().strip())
            with open(up, encoding="ascii") as f:
                used = int(f.read().strip())
            if 0 < limit < 2**60:
                limits.append((limit, max(0, limit - used)))
        except (OSError, ValueError):
            pass
    if limits:
        return min(x[0] for x in limits), min(x[1] for x in limits)
    return None


def _read_mem_gb():
    values = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                key, rest = line.split(":", 1)
                if key in ("MemTotal", "MemAvailable"):
                    values[key] = int(rest.split()[0]) * 1024
    except (OSError, ValueError):
        pass
    total = values.get("MemTotal")
    if total is None:
        try:
            total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            total = 8e9
    avail = values.get("MemAvailable", total * .5)
    cg = _cgroup_remaining()
    if cg is not None:
        total, avail = min(total, cg[0]), min(avail, cg[1])
    return float(total / 1e9), float(max(0, avail) / 1e9)


def _rss_bytes():
    try:
        with open("/proc/self/statm", encoding="ascii") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError, AttributeError):
        return int(128e6)


def _existing_directory(path):
    path = os.path.abspath(os.fsdecode(path or "."))
    while not os.path.isdir(path):
        parent = os.path.dirname(path)
        if parent == path:
            return os.getcwd()
        path = parent
    return path


def audit_system(setup=None, workdir=".", verbose=False):
    wdir = _existing_directory(workdir)
    try:
        du = shutil.disk_usage(wdir)
        disk, free = du.total / 1e9, du.free / 1e9
    except OSError:
        disk = free = 0.
    total, avail = _read_mem_gb()
    peak32 = peak16 = 0.
    if setup is not None:
        peak32 = float(np.max(setup.shared_pool_bytes("f32"), initial=0) / 1e9)
        peak16 = float(np.max(setup.shared_pool_bytes("bfp16"), initial=0) / 1e9)
    # Disk-assisted execution is opt-in: its benefit depends on FFT cost and SSD
    # throughput, and its scratch requirement may exceed currently free space.
    rec = "cluster_max" if avail >= 96 else ("ram_fast" if avail >= 12 else "ultra_compact")
    nth = max_threads()
    try:
        nth = min(nth, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    prof = SystemProfile(_read_cpu_model(), nth, has_avx2(), total, avail, disk,
                         free, wdir, rec, peak32, peak16)
    if verbose:
        print(prof.summary())
    return prof


def select_mode(setup=None, workdir=".", interactive=False):
    prof = audit_system(setup, workdir, verbose=True)
    if not interactive:
        return prof.recommended_mode
    modes = VALID_MODES[1:]
    print("\nChoose a mode:")
    for i, mode in enumerate(modes, 1):
        print(f"  [{i}] {mode}: {MODE_DESCRIPTIONS[mode]}")
    answer = input(f"Mode [default {prof.recommended_mode}]: ").strip()
    if not answer:
        return prof.recommended_mode
    if answer in ("1", "2", "3", "4"):
        return modes[int(answer) - 1]
    if answer in modes:
        return answer
    raise ValueError(f"mode must be one of {modes}")


def _positive_gb(value, name):
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value * 1e9


def _input_reserve(setup, field):
    """Additional input residency, keeping mapped input pages in the RAM estimate."""
    if setup is None:
        return 0
    nbytes = int(np.prod(setup.N, dtype=np.int64)) * 8
    if field is None:
        return nbytes  # conservative unknown real-space dtype
    if isinstance(field, np.ndarray):
        # Count all pages even for lazily committed arrays or a memmap whose
        # pages have not yet faulted in. Some already-resident input may thus
        # be counted twice; the estimate deliberately errs toward headroom.
        native = field.dtype in (np.dtype("f4"), np.dtype("f8"))
        extra = field.size * (field.dtype.itemsize if native else 8) if (
            not native or not field.flags.c_contiguous) else 0
        return field.nbytes + extra
    try:
        path = os.fsdecode(field)
        if path.endswith(".blmcoef"):
            return 0
        if path.endswith(".npy"):
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            native = arr.dtype in (np.dtype("f4"), np.dtype("f8"))
            copied = not native or not arr.flags.c_contiguous
            # Conversion/contiguity copies can coexist with the original mapping.
            return arr.nbytes + (arr.size * (arr.dtype.itemsize if native else 8) if copied else 0)
        from .io import read_header
        hdr, _ = read_header(path)
        return int(np.prod(setup.N, dtype=np.int64)) * np.dtype(hdr["dtype"]).itemsize
    except (OSError, ValueError, TypeError, KeyError):
        return nbytes


def _pool_geometry(setup, precision):
    if setup is None:
        return []
    full = setup.shared_pool_bytes(precision)
    rows = []
    z2 = (np.arange(setup.pmax + 1) * setup.ratio) ** 2
    for g, M in enumerate(setup.levM):
        sub = setup.tr[setup.levstart[g]:setup.levstart[g + 1]]
        used = np.unique(sub)
        npr = np.count_nonzero(setup.rlo2[used, None] * (1. - 1e-12) + z2[None, :] < setup.k_edges_grid[-1] ** 2, axis=0)
        padded = ((int(M) ** 2 + 63) // 64) * 64
        slot = padded * (16 if precision == "f64" else 8)
        if precision == "bfp16":
            slot = padded * 4 + (padded // 64) * 4
        plane = int(npr.max(initial=0)) * slot
        rows.append(dict(M=int(M), full_pool_bytes=int(full[g]), max_plane_bytes=plane,
                         minimum_window_bytes=3 * plane))
    return rows


def resolve_execution_policy(mode="auto", precision="f32", ram_budget_gb=None,
                             compression="auto", cache_dir=None, setup=None,
                             nthreads=None, field=None, pool_budget_gb=None, geometry_only=False):
    """Resolve resources before FFTs. Insufficient RAM/disk fails before allocation.

    The returned ``ram_budget_bytes`` is C-engine workspace, after non-engine
    reserves. ``ram_budget_gb`` and ``process_budget_gb`` describe the total cap.
    Estimates include full input residency and conservative thread buffers; they
    are planning limits rather than an operating-system hard RSS limit.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}")
    if precision not in ("f32", "f64", "bfp16"):
        raise ValueError("precision must be 'f32', 'f64', or 'bfp16'")
    if compression not in ("auto", "none", "bfp16"):
        raise ValueError("compression must be 'auto', 'none', or 'bfp16'")
    if precision == "f64" and compression == "bfp16":
        raise ValueError("f64 precision is incompatible with lossy bfp16 compression")
    requested = _positive_gb(ram_budget_gb, "ram_budget_gb")
    pool_cap = _positive_gb(pool_budget_gb, "pool_budget_gb")
    prof = audit_system(setup, workdir=cache_dir or ".")
    eff_mode = prof.recommended_mode if mode == "auto" else mode
    # Use exactly the same affinity-aware resolution as extraction and C setup.
    nth = resolve_threads(nthreads)
    if nth < 1:
        raise ValueError("nthreads must be positive")
    baseline = _rss_bytes()
    # MemAvailable is after existing RSS; preserve OS/other-process headroom.
    usable = min(prof.total_ram_gb * 1e9 * .90, baseline + prof.avail_ram_gb * 1e9 * .80)
    cap = min(requested, usable) if requested is not None else usable
    if eff_mode == "ultra_compact" and requested is None:
        cap = min(cap, baseline + prof.avail_ram_gb * 1e9 * .55)
    fmt = "bfp16" if precision == "bfp16" or compression == "bfp16" else precision
    req_fmt = {"f32": 0, "bfp16": 1, "f64": 2}[fmt]
    levels = _pool_geometry(setup, fmt)
    if geometry_only:
        for row in levels:
            row.update(full_pool_bytes=0, max_plane_bytes=0, minimum_window_bytes=0)
    maxM = max((x["M"] for x in levels), default=0)
    coef_bytes = 0 if setup is None else (setup.pmax + 1) * setup.nmode * (16 if precision == "f64" else 8)
    if field is not None and not isinstance(field, np.ndarray):
        try:
            if os.fsdecode(field).endswith(".blmcoef"):
                from .io import load_ring_coefficients
                cached, _ = load_ring_coefficients(field, mmap=True)
                coef_bytes = cached.nbytes
                del cached
        except (OSError, TypeError, ValueError):
            pass  # authoritative cache validation occurs in the loader
    extraction_input_bytes = _input_reserve(setup, field)
    input_bytes = extraction_input_bytes
    if field is not None and not isinstance(field, np.ndarray):
        try:
            # load_coefficients owns and releases file mappings before entering
            # the contraction engine. Their pages need room during extraction,
            # but must not shrink the later RAM window after unmapping.
            os.fsdecode(field)
            input_bytes = 0
        except TypeError:
            pass
    if geometry_only:
        coef_bytes = input_bytes = extraction_input_bytes = 0
    # These run concurrently with pools. TLS bin arrays remain inside the C budget.
    thread_fft = 0 if geometry_only else nth * maxM * maxM * (16 if fmt == "f64" else 8)
    maxnl = 0 if setup is None else int(np.diff(setup.levstart).max(initial=0))
    nlm = 1 if setup is None else setup.nlm
    thread_scratch = nth * maxnl * (128 + 16 * nlm)
    dense_bins = 0 if setup is None else setup.nk * setup.nmu * setup.nt
    output_bytes = dense_bins * (24 * nlm + 48)
    overhead = int(64e6)  # allocator, Python metadata, FFTW plans, progress callbacks
    reserve = baseline + coef_bytes + input_bytes + thread_fft + thread_scratch + output_bytes + overhead
    workspace = cap - reserve
    if workspace <= 0:
        raise MemoryError(f"RAM cap {cap / 1e9:.3f} GB cannot cover estimated non-pool residency "
                          f"{reserve / 1e9:.3f} GB; use a mapped float32 input or raise ram_budget_gb")
    active_bins = 0 if setup is None else setup.nactive_bins
    tls = nth * active_bins * (16 * nlm + 40)
    # Match C's cold-run TLS selection; retain it inside the workspace budget.
    if pool_cap is not None:
        with_tls = pool_cap + tls
        candidate = with_tls if tls <= min(8e9, .30 * with_tls) else pool_cap
        workspace = min(workspace, candidate)
    use_tls = tls <= min(8e9, .30 * workspace)
    if pool_cap is not None and not use_tls:
        # A tighter total cap can disable TLS after the candidate was chosen.
        # Keep the requested pool cap even across that strategy transition.
        workspace = min(workspace, pool_cap)
        use_tls = tls <= min(8e9, .30 * workspace)
    pool_bytes = workspace - (tls if use_tls else 0)
    if pool_bytes <= 0:
        raise MemoryError("RAM cap cannot cover engine bin accumulators")
    disk_bytes = 0
    for row in levels:
        if geometry_only:
            row.update(strategy="geometry_only", plane_block_size=0,
                       working_pool_bytes=0, scratch_bytes=0)
        elif row["full_pool_bytes"] <= pool_bytes:
            row.update(strategy="full_ram", plane_block_size=setup.pmax + 1,
                       working_pool_bytes=row["full_pool_bytes"], scratch_bytes=0)
        else:
            if row["minimum_window_bytes"] > pool_bytes:
                raise MemoryError(f"M={row['M']} requires at least {row['minimum_window_bytes'] / 1e9:.3f} GB "
                                  "for three plane slots; increase RAM/pool cap or reduce rings/k_max")
            block = max(1, int(pool_bytes // max(1, row["minimum_window_bytes"])))
            scratch = row["full_pool_bytes"] if eff_mode == "low_ram_disk" else 0
            row.update(strategy="disk_stage" if scratch else "ram_window", plane_block_size=block,
                       working_pool_bytes=block * row["minimum_window_bytes"], scratch_bytes=scratch)
            disk_bytes = max(disk_bytes, scratch)
    # Extract full retained plane slab if it fits; small staging repeats LOS FFTs.
    csz = 16 if precision == "f64" else 8
    plane = 0 if setup is None or geometry_only else int(setup.N[0]) * int(setup.N[1]) * csz
    full_slab = 0 if setup is None or geometry_only else plane * (setup.pmax + 1)
    fft_workers = 0 if setup is None or geometry_only else nth * int(setup.N[1]) * (int(setup.N[2]) * (csz // 2) + (int(setup.N[2]) // 2 + 1) * csz)
    staging_room = cap - (baseline + coef_bytes + extraction_input_bytes + fft_workers + output_bytes + overhead)
    staging_limit = .256e9 if eff_mode == "ultra_compact" else staging_room
    staging = min(full_slab, max(plane, int(staging_limit))) if plane else int(256e6)
    if plane and staging_room < plane:
        raise MemoryError("RAM cap cannot hold even one Fourier plane plus extraction buffers")
    staging = (staging // plane) * plane if plane else staging
    scratch_dir = None
    if eff_mode == "low_ram_disk":
        scratch_dir = os.path.abspath(os.fsdecode(cache_dir)) if cache_dir else os.path.join(os.getcwd(), ".beam-cache")
        parent = _existing_directory(scratch_dir)
        free = shutil.disk_usage(parent).free
        disk_margin = max(16e6, .02 * disk_bytes)
        if disk_bytes and disk_bytes + disk_margin > free:
            raise OSError(f"Disk staging requires {disk_bytes / 1e9:.3f} GB plus headroom; "
                          f"{free / 1e9:.3f} GB available in {parent}")
        os.makedirs(scratch_dir, exist_ok=True)
    wisdom = os.path.abspath(os.fsdecode(cache_dir)) if cache_dir and eff_mode != "ultra_compact" else scratch_dir
    plan = dict(mode=eff_mode, precision=fmt, lossy_compression=fmt == "bfp16", nthreads=nth,
                geometry_only=bool(geometry_only),
                requested_total_ram_gb=None if requested is None else requested / 1e9,
                process_budget_gb=cap / 1e9, baseline_rss_gb=baseline / 1e9,
                nonpool_reserve_gb=reserve / 1e9, coefficients_gb=coef_bytes / 1e9,
                input_reserve_gb=input_bytes / 1e9,
                extraction_input_reserve_gb=extraction_input_bytes / 1e9,
                thread_fft_gb=thread_fft / 1e9,
                thread_scratch_gb=thread_scratch / 1e9, output_reserve_gb=output_bytes / 1e9,
                engine_workspace_gb=workspace / 1e9, tls_bins_gb=(tls if use_tls else 0) / 1e9,
                effective_pool_gb=pool_bytes / 1e9, extraction_staging_gb=staging / 1e9,
                extraction_batches=0 if not staging or not full_slab else math.ceil(full_slab / staging),
                peak_scratch_gb=disk_bytes / 1e9, scratch_dir=scratch_dir, levels=levels)
    return dict(mode=eff_mode, profile=prof, ram_budget_bytes=float(workspace), ram_budget_gb=cap / 1e9,
                process_budget_gb=cap / 1e9, req_fmt=req_fmt, allow_bfp16=0,
                coef_is_f32=0 if precision == "f64" else 1, max_plane_bytes=int(staging),
                scratch_dir_bytes=os.fsencode(scratch_dir) if scratch_dir else b"",
                wisdom_dir=wisdom, resource_plan=plan)


def plan_execution(setup, **kwargs):
    """Return a JSON-serializable resource plan, without field transforms."""
    return resolve_execution_policy(setup=setup, **kwargs)["resource_plan"]
