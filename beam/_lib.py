"""ctypes bindings to the compiled C/SIMD core (beam/src/beam_core.c)."""
import ctypes as C
import glob
import os

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))


def _find():
    cands = [os.environ.get("BEAM_LIB", "")]
    cands += sorted(glob.glob(os.path.join(_here, "libbeam*.so")))
    cands += sorted(glob.glob(os.path.join(_here, "libbeam*.dylib")))
    cands += sorted(glob.glob(os.path.join(_here, "_core*.so")))
    cands += sorted(glob.glob(os.path.join(_here, "_core*.pyd")))
    for c in cands:
        if c and os.path.exists(c):
            return c
    raise ImportError(
        "beam: compiled C core not found. Build it with `make` in the beam directory "
        "(or `pip install .`), or set BEAM_LIB=/path/to/libbeam.so."
    )


lib = C.CDLL(_find())

i32p = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
i64p = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
f64p = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
c128p = np.ctypeslib.ndpointer(np.complex128, flags="C_CONTIGUOUS")
PROGRESS = C.CFUNCTYPE(C.c_int, C.c_double)

lib.blm_version.restype = C.c_int
lib.blm_max_threads.restype = C.c_int
lib.blm_has_avx2.restype = C.c_int

lib.blm_import_wisdom.restype = C.c_int
lib.blm_import_wisdom.argtypes = [C.c_char_p, C.c_char_p]

lib.blm_export_wisdom.restype = C.c_int
lib.blm_export_wisdom.argtypes = [C.c_char_p, C.c_char_p]

lib.blm_fft_planes.restype = C.c_int
lib.blm_fft_planes.argtypes = [
    C.c_void_p, C.c_int, C.c_int64, C.c_int64, C.c_int64,
    C.c_int, C.c_int, c128p, C.c_int,
]

lib.blm_extract_coefs.restype = C.c_int
lib.blm_extract_coefs.argtypes = [
    C.c_void_p, C.c_int, C.c_int64, C.c_int64, C.c_int64,
    C.c_int, C.c_int64, i32p, i32p, C.c_int, C.c_void_p,
    C.c_int64, C.c_int,
]

lib.blm_power_accum.restype = C.c_int
lib.blm_power_accum.argtypes = [
    c128p, C.c_int64, C.c_int64, C.c_int64, C.c_int, C.c_int,
    C.c_double, C.c_double, C.c_double, C.c_int, f64p, f64p,
    f64p, f64p, C.c_void_p, C.c_int,
]

lib.blm_ylm.restype = None
lib.blm_ylm.argtypes = [C.c_int, C.c_int64, f64p, f64p, f64p, f64p]

lib.blm_orbit_weight.restype = C.c_int
lib.blm_orbit_weight.argtypes = [C.c_int] * 6

lib.blm_config.restype = C.c_int
lib.blm_config.argtypes = (
    [C.c_double] * 3 + [C.c_int] * 3 + [C.c_double] * 2
    + [C.c_int, f64p, C.c_int, f64p, C.c_int, f64p, C.c_int, i64p, f64p, f64p, f64p]
)

lib.blm_setup_triplets.restype = C.c_int
lib.blm_setup_triplets.argtypes = [
    C.c_int, C.c_int, i64p, i32p, i32p, f64p,
    C.c_int64, i32p, C.c_int, f64p, f64p,
]

lib.blm_triple_sums.restype = C.c_int
lib.blm_triple_sums.argtypes = [
    C.c_int, C.c_int, i64p, i32p, i32p, c128p, c128p, c128p,
    C.c_int, C.c_int, C.c_int, C.c_int64, i32p, C.c_int,
    C.c_int, f64p, f64p,
]

lib.blm_run.restype = C.c_int
lib.blm_run.argtypes = [
    i64p, f64p, i64p, i32p, i32p, f64p,
    C.c_void_p, C.c_void_p,
    i32p, f64p, f64p, i32p, i64p,
    i32p, i32p, i32p, i32p,
    f64p, f64p, f64p, f64p, f64p,
    C.c_void_p, C.c_void_p,
    C.c_char_p,
    C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
    f64p, C.c_void_p,
]


def max_threads():
    return int(lib.blm_max_threads())


def has_avx2():
    return bool(lib.blm_has_avx2())


def resolve_threads(nthreads):
    if nthreads is None or nthreads < 1:
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else max_threads()
        return min(max_threads(), available)
    return int(nthreads)
