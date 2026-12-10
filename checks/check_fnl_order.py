"""Usage: python3 check_fnl_order.py <scratch_dir>   (N = 384, 12 fields, ~10 min on 4 threads)

Is the ~4.5 % excess of the measured B_lm over the theory the O(f_NL^3) term of the field?
Same Gaussian seeds, f_NL = +-0.5 and +-0.25:  T(f) = [B(f) - B(-f)] / 2f = B_tree + noise_1 + c f^2.
"""
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import beam.paper as pp
blm = pp.blm
D = sys.argv[1]; os.makedirs(D, exist_ok=True)
P = pp.prepare(dict(pp.default_params(), DATA_DIR=D, RESULTS_DIR=os.path.join(D, "results")))
st = pp.make_setups(dict(P, BINS={0: 11, 2: 11, 4: 11, 6: 11}))[11]
w = pp.weights({11: st}, P)[11]
T = {}
for seed in (1, 2, 3):
    B = {}
    for f in (0.5, -0.5, 0.25, -0.25):
        path = os.path.join(D, f"f{f}_s{seed}.brb")
        if not os.path.exists(path):
            blm.generate_field(path, N=P["N"], Lbox=P["L"], n=P["PK_INDEX"], fnl=f, beta=P["BETA"], seed=seed, nthreads=4)
        B[f] = blm.bispectrum_multipoles(path, st, nthreads=4).blm[0]
        os.remove(path)
    for f in (0.5, 0.25):
        T.setdefault(f, []).append((B[f] - B[-f]) / (2 * f))
T5, T25 = np.mean(T[0.5], 0), np.mean(T[0.25], 0)
c = (T5 - T25) / (0.25 - 0.0625)
T0 = T25 - 0.0625 * c                                 # leading order, extrapolated
ex = w["B_exact"][0]                                  # theory with f_NL = 1
for l, m in ((0, 0), (2, 0), (2, 2), (4, 0)):
    j = pp._idx(l, m)
    ok = np.isfinite(ex[..., j]) & (np.abs(ex[..., j]) > 0.05 * np.nanmax(np.abs(ex[..., j])))
    r5 = np.median((T5[..., j] / ex[..., j])[ok]); r0 = np.median((T0[..., j] / ex[..., j])[ok])
    rc = np.median((0.25 * c[..., j] / ex[..., j])[ok])
    print(f"({l},{m})  T(0.5)/[B]_exact = {r5:.4f}   cubic term at f=0.5: {rc:+.4f}   "
          f"leading order extrapolated / [B]_exact = {r0:.4f}")
