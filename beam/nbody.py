"""From an N-body / galaxy catalogue to a redshift-space density field for beam.

Simulation boxes (two modes, each following that suite's own file structure):

    import beam, beam.nbody as nb
    snap = nb.read_snapshot("Quijote/fiducial/0/snapdir_002", sim="quijote")
    snap = nb.read_snapshot("AbacusSummit_base_c000_ph000/halos/z0.200", sim="abacus",
                            tracer="halos", min_mass=1e12)     # or tracer="particles"
    print(snap)                          # box, redshift, cosmology read from the headers
    delta = snap.density(N=512, rsd=True)                      # redshift space along z, TSC, interlaced
    res = beam.bispectrum_multipoles(delta, setup, Lbox=snap.box)

Any other catalogue:

    pos, vel, box, z = nb.read_gadget_hdf5("snap_010.hdf5")           # or your own reader
    s = nb.to_redshift_space(pos, vel, box, z, omega_m=0.31)           # shift along z
    delta = nb.paint(s, box, N=512, scheme="tsc", interlace=True)      # delta = n / nbar - 1
    beam.write_field("field_rsd.brb", delta, box, nbar=nb.number_density(len(s), box))

Conventions
-----------
* Positions in the same length unit as the box (e.g. Mpc/h), inside [0, L).
* Velocities are PECULIAR velocities in km/s. (Gadget/AREPO HDF5 snapshots store
  sqrt(a) * v_pec; `read_gadget_hdf5` converts.)
* The line of sight is the third axis (z), as beam assumes (plane-parallel).
* With lengths in Mpc/h, the redshift-space shift is  v_z (1 + z) / (100 E(z)) Mpc/h.

Mass assignment (NGP, CIC, TSC, PCS) works in chunks, so catalogues larger than
memory-friendly arrays are fine. The window W(k) of the scheme is divided out in
Fourier space (`compensate=True`). `interlace=True` paints a second grid shifted by
half a cell and averages the two in Fourier space, which removes the leading
aliasing contribution (Sefusatti et al. 2016). Both matter for the bispectrum close
to N/3.

Shot noise is NOT subtracted by beam. For a Poisson sample with number density
nbar the bispectrum gains  [P(k1) + P(k2) + P(k3)] / nbar + 1 / nbar^2  (see
docs/NBODY.md and `shot_noise_monopole_constant`).
"""
import glob
import os

import numpy as np

__all__ = ["Snapshot", "read_snapshot", "read_quijote", "read_abacus", "read_abacus_header",
           "read_gadget_hdf5", "hubble_E", "to_redshift_space", "paint", "number_density",
           "shot_noise_monopole_constant", "window"]

_ORDER = {"ngp": 1, "cic": 2, "tsc": 3, "pcs": 4}


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def read_gadget_hdf5(path, part_type=1, files=None, velocities_are_peculiar=False):
    """Read positions, peculiar velocities, box size and redshift from a
    Gadget-4 / AREPO-style HDF5 snapshot (one file, or `files` = list of chunks).

    Gadget stores u = v_pec / sqrt(a); this returns v_pec = u * sqrt(a) in km/s.
    Set velocities_are_peculiar=True for codes that store v_pec directly (e.g. SWIFT).
    Positions are in the snapshot's length unit (often kpc/h: convert, or pass
    length_unit_mpc_h=1e-3 to to_redshift_space). Requires h5py; Blosc-compressed
    snapshots (e.g. Quijote) also need `pip install hdf5plugin`.
    Returns (pos [n, 3], vel [n, 3], box, redshift).
    """
    try:
        import hdf5plugin  # noqa: F401  (registers Blosc/LZ4/... HDF5 filters)
    except ImportError:
        pass
    import h5py
    paths = files if files is not None else [path]
    pos, vel = [], []
    for p in paths:
        with h5py.File(p, "r") as f:
            h = f["Header"].attrs
            box = float(np.atleast_1d(h["BoxSize"])[0])
            z = float(np.atleast_1d(h["Redshift"])[0])
            g = f[f"PartType{part_type}"]
            pos.append(np.asarray(g["Coordinates"], dtype=np.float64))
            v = np.asarray(g["Velocities"], dtype=np.float64)
            vel.append(v if velocities_are_peculiar else v * np.sqrt(1.0 / (1.0 + z)))
    return np.concatenate(pos), np.concatenate(vel), box, z


# ---------------------------------------------------------------------------
# Simulation suites: one Snapshot object, one reader per file structure
# ---------------------------------------------------------------------------
class Snapshot:
    """Tracers of one periodic simulation box, with what is needed to build a field.

    pos       : [n, 3] float32 positions in Mpc/h, inside [0, box)
    vel       : [n, 3] float32 peculiar velocities in km/s (None if not read)
    mass      : [n] halo masses in Msun/h, or None (particles: see `particle_mass`)
    box       : box side in Mpc/h
    redshift  : snapshot redshift
    cosmology : dict read from the simulation header (keys the suite does not store are
                absent): Omega_m, Omega_L, h, Omega_b, n_s, w0, wa, f_growth, ...
    velocity_factor : redshift-space shift per km/s in Mpc/h, (1 + z) / H(z)
                (AbacusSummit: the simulation's own BoxSize / VelZSpace_to_kms)
    header    : the raw header
    """

    def __init__(self, pos, vel, box, redshift, cosmology, header, sim, tracer,
                 velocity_factor, mass=None, source=None, particle_mass=None):
        self.pos, self.vel, self.mass = pos, vel, mass
        self.box, self.redshift = float(box), float(redshift)
        self.cosmology, self.header = dict(cosmology), dict(header)
        self.sim, self.tracer, self.source = sim, tracer, source
        self.velocity_factor = float(velocity_factor)
        self.particle_mass = particle_mass

    def __len__(self):
        return len(self.pos)

    @property
    def nbar(self):
        """Mean number density in (h/Mpc)^3."""
        return number_density(len(self.pos), self.box)

    def redshift_space(self, los=2):
        """Positions moved to redshift space along axis `los` (periodic); a new array."""
        if self.vel is None:
            raise ValueError("velocities were not read (read with velocities=True)")
        return to_redshift_space(self.pos, self.vel, self.box, self.redshift,
                                 los=los, velocity_factor=self.velocity_factor).astype(np.float32)

    def density(self, N, rsd=True, los=2, scheme="tsc", interlace=True, compensate=True,
                weights=None, dtype=np.float32):
        """Density contrast on an N^3 grid, in redshift space along `los` if rsd."""
        p = self.redshift_space(los) if rsd else self.pos
        return paint(p, self.box, N, scheme=scheme, weights=weights, interlace=interlace,
                     compensate=compensate, dtype=dtype)

    def __repr__(self):
        c = ", ".join(f"{k}={v:.6g}" for k, v in self.cosmology.items() if isinstance(v, (int, float)))
        return (f"Snapshot({self.sim}, {self.tracer}: {len(self.pos):,} objects, box {self.box:g} Mpc/h, "
                f"z = {self.redshift:.4g}, nbar = {self.nbar:.4e} (h/Mpc)^3, "
                f"RSD shift {self.velocity_factor:.6g} Mpc/h per km/s; {c})")


def read_snapshot(path, sim, **kwargs):
    """Read a simulation box. sim = 'quijote', 'abacus' (AbacusSummit) or 'gadget'
    (any Gadget/AREPO HDF5 snapshot; give omega_m=... for the redshift-space factor and
    length_unit_mpc_h=1e-3 if positions are in kpc/h).
    Keyword arguments go to read_quijote / read_abacus / read_gadget_hdf5."""
    s = sim.lower().replace("summit", "")
    if s == "quijote":
        return read_quijote(path, **kwargs)
    if s == "abacus":
        return read_abacus(path, **kwargs)
    if s == "gadget":
        omega_m = kwargs.pop("omega_m")
        omega_l = kwargs.pop("omega_l", None)
        unit = kwargs.pop("length_unit_mpc_h", 1.0)
        pos, vel, box, z = read_gadget_hdf5(path, **kwargs)
        pos = np.mod(pos * unit, box * unit).astype(np.float32)
        fac = (1.0 + z) / (100.0 * hubble_E(z, omega_m, omega_l))
        return Snapshot(pos, vel.astype(np.float32), box * unit, z, dict(Omega_m=omega_m), {},
                        "gadget", "particles", fac, source=path)
    raise ValueError(f"unknown sim {sim!r}: use 'quijote', 'abacus' or 'gadget'")


def _wrap(pos, box):
    """Periodic wrap into [0, box) in place (float32-safe at the upper edge)."""
    np.mod(pos, np.float32(box), out=pos)
    pos[pos >= np.float32(box)] = 0.0
    return pos


# ---- Quijote ---------------------------------------------------------------
def _quijote_files(path):
    if os.path.isfile(path):
        stem = os.path.basename(path).split(".")[0]
        files = glob.glob(os.path.join(os.path.dirname(path), stem + ".*.hdf5")) or [path]
    else:
        files = glob.glob(os.path.join(path, "snap_*.hdf5"))
        if not files:
            files = glob.glob(os.path.join(path, "snapdir_*", "snap_*.hdf5"))
    if not files:
        raise FileNotFoundError(f"no Quijote snap_*.hdf5 files under {path}")

    def chunk(f):
        parts = os.path.basename(f).split(".")
        return int(parts[1]) if len(parts) == 3 and parts[1].isdigit() else -1
    return sorted(files, key=chunk)


def read_quijote(path, part_type=1, velocities=True):
    """Quijote snapshot (Gadget HDF5 in chunks snap_XXX.N.hdf5, Blosc-compressed).

    path : the snapdir_XXX directory (or its parent, or one chunk file). All chunks are read.
    Positions kpc/h -> Mpc/h; Gadget velocities u = v_pec / sqrt(a) -> v_pec in km/s.
    Cosmology from the header: Omega_m (Omega0), Omega_L, h (HubbleParam); particle mass from
    MassTable (1e10 Msun/h). Quijote headers do not store Omega_b, n_s or sigma_8
    (fiducial cosmology: 0.049, 0.9624, 0.834).
    Needs h5py and hdf5plugin (pip install h5py hdf5plugin).
    """
    try:
        import hdf5plugin  # noqa: F401  (registers the Blosc filter used by Quijote)
    except ImportError:
        pass
    import h5py
    files = _quijote_files(path)
    pos, vel, hdr = [], [], None
    for fn in files:
        with h5py.File(fn, "r") as f:
            if hdr is None:
                hdr = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in f["Header"].attrs.items()}
            g = f.get(f"PartType{part_type}")
            if g is None or g["Coordinates"].shape[0] == 0:
                continue
            pos.append(np.asarray(g["Coordinates"], dtype=np.float32) * np.float32(1e-3))
            if velocities:
                vel.append(np.asarray(g["Velocities"], dtype=np.float32))
    z = float(hdr["Redshift"])
    box = float(np.atleast_1d(hdr["BoxSize"])[0]) * 1e-3
    pos = _wrap(np.concatenate(pos), box)
    v = np.concatenate(vel) * np.float32(np.sqrt(1.0 / (1.0 + z))) if velocities else None
    nexp = int(np.atleast_1d(hdr["NumPart_Total"])[part_type]) \
        + (int(np.atleast_1d(hdr.get("NumPart_Total_HighWord", [0] * 6))[part_type]) << 32)
    if nexp and nexp != len(pos):
        raise IOError(f"read {len(pos)} particles, header says {nexp}: missing chunk files?")
    om, ol = float(hdr["Omega0"]), float(hdr["OmegaLambda"])
    cosmo = dict(Omega_m=om, Omega_L=ol, h=float(hdr["HubbleParam"]))
    mp = float(np.atleast_1d(hdr["MassTable"])[part_type]) * 1e10
    fac = (1.0 + z) / (100.0 * hubble_E(z, om, ol))
    return Snapshot(pos, v, box, z, cosmo, hdr, "quijote", "particles", fac,
                    source=os.path.dirname(files[0]), particle_mass=mp)


# ---- AbacusSummit -----------------------------------------------------------
def _parse_header_text(path):
    h = {}
    with open(path) as f:
        for line in f:
            if "=" not in line:
                continue
            k, v = (s.strip() for s in line.split("=", 1))
            v = v.strip('"')
            try:
                x = [float(t) for t in v.split()]
                h[k] = x[0] if len(x) == 1 else x
            except ValueError:
                h[k] = v
    return h


def _abacus_dir(path, redshift=None):
    """Accept .../SimName/halos/zX.XXX, a file inside it, or .../SimName with redshift=."""
    p = os.path.abspath(path)
    if os.path.isfile(p) or p.endswith(".asdf") or os.path.basename(p) == "header":
        p = os.path.dirname(p)
        if not os.path.basename(p).startswith("z"):
            p = os.path.dirname(p)
    if os.path.basename(p).startswith("z") and os.path.basename(os.path.dirname(p)) == "halos":
        return p
    if redshift is None:
        raise ValueError("give the .../halos/zX.XXX directory, or the simulation directory and redshift=")
    return os.path.join(p, "halos", f"z{redshift:.3f}")


def read_abacus_header(path, redshift=None):
    """AbacusSummit header of a snapshot directory (plain-text `header`, else the ASDF header)."""
    d = _abacus_dir(path, redshift)
    txt = os.path.join(d, "header")
    if os.path.exists(txt):
        return _parse_header_text(txt)
    import asdf
    for fn in sorted(glob.glob(os.path.join(d, "*", "*.asdf"))):
        with asdf.open(fn, lazy_load=True) as af:
            if "header" in af.tree:
                return dict(af.tree["header"])
    raise FileNotFoundError(f"no AbacusSummit header in {d}")


def _abacus_cosmology(h):
    hh = float(h["H0"]) / 100.0
    c = dict(Omega_m=float(h["Omega_M"]), Omega_L=float(h["Omega_DE"]), h=hh)
    for k_in, k_out in (("omega_b", "Omega_b"), ("omega_cdm", "Omega_cdm"), ("omega_ncdm", "Omega_ncdm")):
        if k_in in h:
            c[k_out] = float(h[k_in]) / hh ** 2
    for k_in, k_out in (("n_s", "n_s"), ("w0", "w0"), ("wa", "wa"), ("f_growth", "f_growth"),
                        ("Growth", "growth_D")):
        if k_in in h:
            c[k_out] = float(h[k_in])
    return c


def read_abacus(path, tracer="halos", redshift=None, subsamples=("A",), cleaned=True,
                min_mass=None, min_N=None, velocities=True):
    """AbacusSummit snapshot (ASDF files, as distributed by NERSC / abacusnbody.org).

    path    : .../AbacusSummit_<sim>/halos/z0.200 (or the simulation directory and redshift=)
    tracer  : 'halos'     CompaSO halo catalogue (cleaned by default: the cleaning/ directory is
                          found automatically), positions and velocities of the halo L2 cores
                          (x_L2com, v_L2com); mass = N x particle mass; select with min_mass
                          (Msun/h) or min_N (particles)
              'particles' particle subsamples ('A' = 3%, 'B' = 7% of all particles), halo_rv_* and
                          field_rv_* files together: the full random subsample, independent of cleaning
    Positions are shifted from [-L/2, L/2) to [0, L). The cosmology (Omega_m, h, Omega_b, n_s, w0,
    wa, growth rate f, ...) comes from the header; the redshift-space factor is the simulation's own
    BoxSize / VelZSpace_to_kms. Needs abacusutils (pip install abacusutils).
    """
    d = _abacus_dir(path, redshift)
    h = read_abacus_header(d)
    box = float(h.get("BoxSizeHMpc", h.get("BoxSize")))
    z = float(h["Redshift"])
    cosmo = _abacus_cosmology(h)
    fac = box / float(h["VelZSpace_to_kms"]) if "VelZSpace_to_kms" in h else \
        (1.0 + z) / (100.0 * hubble_E(z, cosmo["Omega_m"], cosmo["Omega_L"]))
    mp = float(h["ParticleMassHMsun"])
    try:
        import abacusnbody  # noqa: F401
    except ImportError as e:
        raise ImportError("reading AbacusSummit needs abacusutils: pip install abacusutils") from e

    mass = None
    if tracer == "halos":
        from abacusnbody.data.compaso_halo_catalog import CompaSOHaloCatalog
        nmin = min_N if min_N is not None else (int(np.ceil(min_mass / mp)) if min_mass else None)
        fields = ["x_L2com", "N"] + (["v_L2com"] if velocities else [])
        kw = dict(fields=fields, cleaned=cleaned)
        if nmin:
            kw["filter_func"] = lambda t: t["N"] >= nmin
        t = CompaSOHaloCatalog(d, **kw).halos
        keep = np.asarray(t["N"]) > 0                       # cleaned: halos merged away have N = 0
        pos = np.array(t["x_L2com"], dtype=np.float32)[keep]
        vel = np.array(t["v_L2com"], dtype=np.float32)[keep] if velocities else None
        mass = np.asarray(t["N"], dtype=np.float64)[keep] * mp
    elif tracer == "particles":
        from abacusnbody.data.read_abacus import read_asdf
        files, missing = [], []
        for s in subsamples:
            for kind in ("halo", "field"):
                f = sorted(glob.glob(os.path.join(d, f"{kind}_rv_{s}", f"{kind}_rv_{s}_*.asdf")))
                files += f
                if not f:
                    missing.append(f"{kind}_rv_{s}")
        if not files:
            raise FileNotFoundError(f"no halo_rv/field_rv files for subsamples {subsamples} in {d}")
        if missing:
            import warnings
            warnings.warn(f"AbacusSummit: {missing} not found, so the particle sample is incomplete")
        pos, vel = [], []
        load = ["pos", "vel"] if velocities else ["pos"]
        for fn in files:
            t = read_asdf(fn, load=load, verbose=False)
            pos.append(np.asarray(t["pos"], dtype=np.float32))
            if velocities:
                vel.append(np.asarray(t["vel"], dtype=np.float32))
        pos = np.concatenate(pos)
        vel = np.concatenate(vel) if velocities else None
    else:
        raise ValueError("tracer must be 'halos' or 'particles'")
    pos += np.float32(box / 2)
    _wrap(pos, box)
    return Snapshot(pos, vel, box, z, cosmo, h, "abacus", tracer, fac, mass=mass, source=d,
                    particle_mass=mp)


# ---------------------------------------------------------------------------
# Redshift space
# ---------------------------------------------------------------------------
def hubble_E(z, omega_m, omega_l=None, omega_k=0.0):
    """E(z) = H(z) / H0 for a LCDM background (flat unless omega_l / omega_k given)."""
    if omega_l is None:
        omega_l = 1.0 - omega_m - omega_k
    zp = 1.0 + z
    return np.sqrt(omega_m * zp ** 3 + omega_k * zp ** 2 + omega_l)


def to_redshift_space(pos, vel, box, redshift, omega_m=0.31, omega_l=None, los=2,
                      length_unit_mpc_h=1.0, velocity_factor=None):
    """Move particles to redshift space along axis `los` (default z), periodic.

    shift = v_los * (1 + z) / (100 E(z))   [Mpc/h], divided by `length_unit_mpc_h`
    (e.g. 1e-3 if positions are in kpc/h). Pass `velocity_factor` to use your own
    conversion (shift = velocity_factor * v_los, in position units).
    Returns a new position array; the input is not modified.
    """
    pos = np.array(pos, dtype=np.float64, copy=True)
    vel = np.asarray(vel, dtype=np.float64)
    if velocity_factor is None:
        velocity_factor = (1.0 + redshift) / (100.0 * hubble_E(redshift, omega_m, omega_l)) / length_unit_mpc_h
    pos[:, los] += velocity_factor * vel[:, los]
    np.mod(pos[:, los], box, out=pos[:, los])
    return pos


# ---------------------------------------------------------------------------
# Mass assignment
# ---------------------------------------------------------------------------
def _weights_1d(x, order):
    """Grid indices and weights of a B-spline of the given order (1 = NGP ... 4 = PCS).
    x is the position in grid units. Returns (idx [n, order], w [n, order])."""
    if order == 1:
        i = np.floor(x + 0.5).astype(np.int64)
        return i[:, None], np.ones((len(x), 1))
    if order == 2:
        i = np.floor(x).astype(np.int64)
        d = x - i
        return np.stack([i, i + 1], 1), np.stack([1 - d, d], 1)
    if order == 3:
        i = np.floor(x + 0.5).astype(np.int64)
        d = x - i
        return (np.stack([i - 1, i, i + 1], 1),
                np.stack([0.5 * (0.5 - d) ** 2, 0.75 - d * d, 0.5 * (0.5 + d) ** 2], 1))
    i = np.floor(x).astype(np.int64)
    d = x - i
    w0 = (1 - d) ** 3 / 6
    w1 = (4 - 6 * d * d + 3 * d ** 3) / 6
    w2 = (4 - 6 * (1 - d) ** 2 + 3 * (1 - d) ** 3) / 6
    w3 = d ** 3 / 6
    return np.stack([i - 1, i, i + 1, i + 2], 1), np.stack([w0, w1, w2, w3], 1)


def _assign(pos, box, N, order, weights, shift, chunk):
    n1, n2, n3 = N
    grid = np.zeros(n1 * n2 * n3, dtype=np.float64)
    cell = np.array([box[0] / n1, box[1] / n2, box[2] / n3])
    step = max(1, chunk // order ** 3)          # contributions held in memory per pass
    for a in range(0, len(pos), step):
        p = pos[a:a + step] / cell + shift
        ix, wx = _weights_1d(p[:, 0], order)
        iy, wy = _weights_1d(p[:, 1], order)
        iz, wz = _weights_1d(p[:, 2], order)
        idx = (((ix % n1)[:, :, None, None] * n2 + (iy % n2)[:, None, :, None]) * n3
               + (iz % n3)[:, None, None, :])
        w = wx[:, :, None, None] * wy[:, None, :, None] * wz[:, None, None, :]
        if weights is not None:
            w = w * np.asarray(weights[a:a + step], dtype=np.float64)[:, None, None, None]
        grid += np.bincount(idx.ravel(), weights=w.ravel(), minlength=grid.size)
    return grid.reshape(N)


def window(N, box, order):
    """Fourier window of the assignment scheme on the rfft grid: prod_i sinc^order."""
    n1, n2, n3 = N
    kx = np.fft.fftfreq(n1)[:, None, None]
    ky = np.fft.fftfreq(n2)[None, :, None]
    kz = np.fft.rfftfreq(n3)[None, None, :]
    return (np.sinc(kx) * np.sinc(ky) * np.sinc(kz)) ** order


def paint(pos, box, N, scheme="tsc", weights=None, interlace=True, compensate=True,
          dtype=np.float32, chunk=20_000_000):
    """Density contrast delta = n / nbar - 1 on an N^3 (or N1 x N2 x N3) grid.

    pos       : [n, 3] positions in [0, box) (box: scalar or 3 lengths)
    scheme    : 'ngp', 'cic', 'tsc' (default) or 'pcs'
    weights   : optional per-particle weights (e.g. masses)
    interlace : average with a half-cell-shifted grid in Fourier space (less aliasing)
    compensate: divide by the assignment window W(k)
    """
    order = _ORDER[scheme.lower()]
    N = (int(N),) * 3 if np.ndim(N) == 0 else tuple(int(x) for x in N)
    box = (float(box),) * 3 if np.ndim(box) == 0 else tuple(float(x) for x in box)
    pos = np.asarray(pos, dtype=np.float64)
    tot = float(len(pos)) if weights is None else float(np.sum(weights))
    mean = tot / (N[0] * N[1] * N[2])
    g = _assign(pos, box, N, order, weights, 0.0, chunk)
    if not (interlace or compensate):
        return (g / mean - 1.0).astype(dtype)
    F = np.fft.rfftn(g)
    if interlace:
        g2 = _assign(pos, box, N, order, weights, 0.5, chunk)
        F2 = np.fft.rfftn(g2)
        kx = 2 * np.pi * np.fft.fftfreq(N[0])[:, None, None]
        ky = 2 * np.pi * np.fft.fftfreq(N[1])[None, :, None]
        kz = 2 * np.pi * np.fft.rfftfreq(N[2])[None, None, :]
        F = 0.5 * (F + F2 * np.exp(0.5j * (kx + ky + kz)))
        del F2, g2
    if compensate:
        F /= window(N, box, order)
    F[0, 0, 0] = 0.0
    d = np.fft.irfftn(F, s=N) / mean
    return d.astype(dtype)


# ---------------------------------------------------------------------------
# Shot noise
# ---------------------------------------------------------------------------
def number_density(n_particles, box):
    """Mean number density n_particles / V."""
    V = np.prod(box) if np.ndim(box) else float(box) ** 3
    return n_particles / V


def shot_noise_monopole_constant(nbar):
    """The constant Poisson term 1/nbar^2 of the bispectrum. Being isotropic, it adds
    exactly 1/nbar^2 to B_0^0 and nothing to l > 0 (also for the discrete binned
    estimator). Subtract it from result.get(0, 0). The other Poisson term,
    [P(k1)+P(k2)+P(k3)]/nbar, depends on the triangle; see docs/NBODY.md."""
    return 1.0 / nbar ** 2
