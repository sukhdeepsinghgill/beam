# Examples

| file | what it does | time |
|---|---|---|
| `paper_validation.ipynb` | reproduces the validation of Gill & Bharadwaj (2025): fields, B_lm, theory, paper figures, binning weights, f_NL-order test | a few minutes with the shipped results; about 45 min + 11 GB of fields from scratch (4 threads) |
| `run_paper.py` | batch version of the notebook (fills `beam_data/` and `beam_results/`) | as above |
| `nbody_example.py` | the N-body workflow on a particle mock: redshift space, painting, real vs redshift-space B_lm, shot-noise constant | about 30 s |

`beam_results/` holds the B_lm of the 50 paper-size realisations and the cached binning weights.
Delete it to recompute everything.
