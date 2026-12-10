"""beam: fast estimator of the angular multipoles B_l^m(k1, mu, t) of the
redshift-space bispectrum (Gill & Bharadwaj, Phys. Rev. D 111, 043507, 2025).

    import beam
    st  = beam.Setup(N=256, Lbox=300., rings=beam.rings_doubling(256/3),
                      k_max=256/3, nk=20, nmu=10, nt=10, lmax=6)
    res = beam.bispectrum_multipoles("field.brb", st)      # or a 3-D numpy array + Lbox
    B20 = res.get(2, 0)                                      # array [nk, nmu, nt]

Submodules: beam.direct (independent triangle-search estimator), beam.weights
(analytic binning weights), beam.nbody (particles -> redshift-space field),
beam.paper (reproduction of the paper's validation; needs matplotlib).
"""
from ._lib import has_avx2, max_threads
from .bispectrum import (
    BlmResult,
    bispectrum_multipoles,
    estimate_work,
    load_coefficients,
    theory_multipoles,
)
from .field import generate_field
from .geometry import Setup, rings_doubling, rings_hybrid, rings_linear, rings_log
from .io import (
    load_ring_coefficients,
    read_field,
    read_header,
    save_ring_coefficients,
    write_field,
)
from .power import PowerResult, ng_power_correction, power_spectrum
from .system import MODE_DESCRIPTIONS, VALID_MODES, SystemProfile, audit_system, plan_execution, select_mode
from . import direct, nbody, plotting, weights

__version__ = "1.0.0"
__all__ = [
    "Setup", "BlmResult", "PowerResult", "SystemProfile",
    "bispectrum_multipoles", "theory_multipoles", "load_coefficients",
    "save_ring_coefficients", "load_ring_coefficients",
    "estimate_work", "generate_field", "power_spectrum", "ng_power_correction",
    "rings_linear", "rings_log", "rings_doubling", "rings_hybrid",
    "read_field", "read_header", "write_field",
    "audit_system", "plan_execution", "select_mode", "VALID_MODES", "MODE_DESCRIPTIONS",
    "max_threads", "has_avx2", "plotting", "direct", "weights", "nbody",
]
