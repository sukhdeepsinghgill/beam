"""Batch version of paper_validation.ipynb: fills the beam_data/ and beam_results/ caches
(fields, B_lm per realisation, binning weights) so the notebook runs quickly.
    nice -n 15 python3 run_paper.py
"""
import time
import matplotlib
matplotlib.use("Agg")
import beam.paper as pp

P = pp.prepare(pp.default_params())
t0 = time.time()
setups = pp.make_setups(P)
w = pp.weights(setups, P)                                  # analytic, once
print(f"weights done ({time.time() - t0:.0f} s)", flush=True)
for i in range(P["N_REAL"]):                               # generate + measure one at a time
    Pi = dict(P, N_REAL=i + 1)
    paths = pp.generate_fields(Pi)
    pp.measure_all(paths[i:], setups, P)
    print(f"done realisation {i + 1} ({time.time() - t0:.0f} s)", flush=True)
rt = pp.runtime_scaling(P)
print("ALL DONE", flush=True)
