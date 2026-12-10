"""Field & coefficient binary I/O.

100% binary-compatible with BARBIE2 ``BRBFIELD`` files (so the same ``.brb``
real-space field files work identically in ``barbie`` and ``beam``), plus
compact Fourier ring-coefficient persistence (``.blmcoef``).
"""
import hashlib
import json
import os
import struct

import numpy as np

MAGIC = b"BRBFIELD"
COEF_MAGIC = b"BLMCOEF1"
VERSION = 1


def _normalise_shape(N):
    vals = (N,) * 3 if np.isscalar(N) else tuple(N)
    if len(vals) != 3:
        raise ValueError("N must be an int or (N1, N2, N3)")
    if any(isinstance(x, (bool, np.bool_)) or not np.isfinite(x) or
           int(x) != x or x <= 0 or x > np.iinfo(np.int32).max for x in vals):
        raise ValueError("grid dimensions must be positive integers within FFTW's int range")
    return tuple(int(x) for x in vals)


def _normalise_box(Lbox):
    vals = (Lbox,) * 3 if np.isscalar(Lbox) else tuple(Lbox)
    if len(vals) != 3 or not np.all(np.isfinite(vals)) or np.any(np.asarray(vals) <= 0):
        raise ValueError("Lbox must contain three finite positive lengths")
    return tuple(float(x) for x in vals)


def coefficient_signature(setup):
    """Bind coefficients to the ordered modes, plane range, grid, and physical box."""
    h = hashlib.sha256()
    for a, dt in ((setup.N, "<i8"), (setup.L, "<f8"),
                  ([setup.pmax], "<i8"), (setup.ux, "<i4"), (setup.uy, "<i4")):
        h.update(np.asarray(a, dtype=dt).tobytes())
    return h.hexdigest()


def validate_coefficient_header(hdr, setup):
    if tuple(hdr.get(k) for k in ("N1", "N2", "N3")) != tuple(setup.N):
        raise ValueError("coefficient cache grid does not match the setup")
    for k, expected in zip(("L1", "L2", "L3"), setup.L):
        actual = hdr.get(k, np.nan)
        if not np.isfinite(actual) or abs(actual - expected) > 1e-9 * expected:
            raise ValueError("coefficient cache box does not match the setup")
    signature = hdr.get("coefficient_signature")
    if signature is None:
        raise ValueError("legacy coefficient cache has no mode signature; regenerate it from the field")
    if signature != coefficient_signature(setup):
        raise ValueError("coefficient cache ordered ring modes or plane range do not match the setup")


def write_field(path, data, Lbox, **meta):
    """Write a real-space field with its 64-byte aligned JSON header."""
    data = np.asarray(data)
    if np.iscomplexobj(data):
        raise ValueError("field must be real-valued")
    if data.ndim != 3:
        raise ValueError("field must be 3-dimensional")
    if data.dtype not in (np.float32, np.float64):
        data = data.astype(np.float64)
    L = _normalise_box(Lbox)
    hdr = dict(meta)
    hdr.update(
        N1=int(data.shape[0]), N2=int(data.shape[1]), N3=int(data.shape[2]),
        L1=L[0], L2=L[1], L3=L[2],
        dtype="f4" if data.dtype == np.float32 else "f8",
        space="real", order="C", los_axis=2,
    )
    js = json.dumps(hdr, sort_keys=True).encode("utf-8")
    pad = (-(16 + len(js))) % 64
    js += b" " * pad
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", VERSION, len(js)))
        f.write(js)
        data.astype("<" + hdr["dtype"], copy=False).tofile(f)
    return hdr


def read_header(path):
    """Return (header dict, byte offset of the raw data block)."""
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError(f"{path}: not a BRBFIELD field file")
        ver, hl = struct.unpack("<II", f.read(8))
        if ver != VERSION:
            raise ValueError(f"{path}: unsupported format version {ver}")
        hdr = json.loads(f.read(hl).decode("utf-8"))
    shape = _normalise_shape(tuple(hdr[k] for k in ("N1", "N2", "N3")))
    box = _normalise_box(tuple(hdr[k] for k in ("L1", "L2", "L3")))
    if hdr.get("dtype") not in ("f4", "f8"):
        raise ValueError("BRBFIELD dtype must be f4 or f8")
    if hdr.get("space", "real") != "real" or hdr.get("order", "C") != "C" or hdr.get("los_axis", 2) != 2:
        raise ValueError("BRBFIELD requires a real C-order field with z line of sight")
    hdr.update(zip(("N1", "N2", "N3"), shape))
    hdr.update(zip(("L1", "L2", "L3"), box))
    return hdr, 16 + hl


def read_field(path, mmap=True):
    """Return (data, header). With mmap=True, nothing is paged in upfront."""
    hdr, off = read_header(path)
    shape = (hdr["N1"], hdr["N2"], hdr["N3"])
    dt = np.dtype("<" + hdr["dtype"])
    if mmap:
        data = np.memmap(path, dtype=dt, mode="r", offset=off, shape=shape)
    else:
        data = np.fromfile(path, dtype=dt, offset=off).reshape(shape)
    return data, hdr


def load_any(field, Lbox=None):
    """Accept a BRBFIELD path, a .npy path, or an in-memory 3D ndarray."""
    if isinstance(field, (str, bytes)) or hasattr(field, "__fspath__"):
        p = os.fsdecode(field)
        if p.endswith(".npy"):
            arr = np.load(p, mmap_mode="r")
            hdr = {}
        else:
            return read_field(p)
    else:
        arr = np.asarray(field)
        hdr = {}
    if arr.ndim != 3:
        raise ValueError("field must be 3-dimensional")
    if np.iscomplexobj(arr):
        raise ValueError("field must be real-valued")
    _normalise_shape(arr.shape)
    if Lbox is None:
        raise ValueError("Lbox is required when the field has no BRBFIELD header")
    L = _normalise_box(Lbox)
    hdr.update(N1=arr.shape[0], N2=arr.shape[1], N3=arr.shape[2], L1=L[0], L2=L[1], L3=L[2])
    return arr, hdr


def as_c_field(arr):
    """Return (contiguous array, is_f32) without copying when already C-contiguous."""
    if np.iscomplexobj(arr):
        raise ValueError("field must be real-valued")
    if arr.dtype == np.float32 or arr.dtype == np.dtype("<f4"):
        is32 = 1
    elif arr.dtype == np.float64 or arr.dtype == np.dtype("<f8"):
        is32 = 0
    else:
        arr = np.asarray(arr, dtype=np.float64)
        is32 = 0
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    return arr, is32


def save_ring_coefficients(path, coef, hdr, setup=None):
    """Save extracted Fourier ring coefficients [pmax+1, nmode] (125 MB at N=512 f32)."""
    coef = np.ascontiguousarray(coef)
    if coef.ndim != 2 or min(coef.shape) < 1:
        raise ValueError("coefficients must have shape (pmax+1, nmode)")
    hdr = dict(hdr)
    if setup is not None:
        hdr["coefficient_signature"] = coefficient_signature(setup)
        if coef.shape != (setup.pmax + 1, setup.nmode):
            raise ValueError("coefficient shape does not match the setup")
    if "coefficient_signature" not in hdr:
        raise ValueError("pass setup= when saving coefficients without a mode signature")
    if coef.dtype not in (np.complex64, np.complex128):
        coef = coef.astype(np.complex128)
    meta = dict(
        header=hdr,
        shape=[int(coef.shape[0]), int(coef.shape[1])],
        dtype="c8" if coef.dtype == np.complex64 else "c16",
    )
    js = json.dumps(meta, sort_keys=True).encode("utf-8")
    pad = (-(16 + len(js))) % 64
    js += b" " * pad
    with open(path, "wb") as f:
        f.write(COEF_MAGIC)
        f.write(struct.pack("<II", VERSION, len(js)))
        f.write(js)
        coef.astype("<" + meta["dtype"], copy=False).tofile(f)


def load_ring_coefficients(path, mmap=False):
    """Load extracted Fourier ring coefficients saved by ``save_ring_coefficients``."""
    with open(path, "rb") as f:
        if f.read(8) != COEF_MAGIC:
            raise ValueError(f"{path}: not a beam ring-coefficient file")
        ver, hl = struct.unpack("<II", f.read(8))
        if ver != VERSION:
            raise ValueError(f"{path}: unsupported coefficient version {ver}")
        meta = json.loads(f.read(hl).decode("utf-8"))
    off = 16 + hl
    shape = tuple(meta["shape"])
    if len(shape) != 2 or any(not isinstance(x, int) or x < 1 for x in shape):
        raise ValueError("invalid coefficient dimensions")
    if meta["dtype"] not in ("c8", "c16"):
        raise ValueError("invalid coefficient dtype")
    dt = np.dtype("<" + meta["dtype"])
    expected_bytes = off + int(shape[0]) * int(shape[1]) * dt.itemsize
    if os.path.getsize(path) != expected_bytes:
        raise ValueError("coefficient file size does not match its header")
    if mmap:
        coef = np.memmap(path, dtype=dt, mode="r", offset=off, shape=shape)
    else:
        coef = np.fromfile(path, dtype=dt, offset=off).reshape(shape)
    return coef, meta["header"]
