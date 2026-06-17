# TE_R01

Bayesian inference of GOH constitutive parameters from biaxial tissue tests using NumPyro / JAX.

## Input

`inputs/Raw_data_AB.csv` — long-format biaxial data (one row per frame). Required columns: `specimen_id`, `test`, `frame`, `lambda1`, `lambda2`, `sigma1`, `sigma2`, `Vol`, `T_exp`.

## Install

```bash
python3 -m pip install -r requirements.txt
```

## Run

```bash
python3 run_local.py
```

Fits all 8 day × volume groups (4 chains each), then generates the figures. Typical runtime: 4–10 hours on a laptop.

To run a single group (~30–90 min):

```bash
python3 run_local.py --groups 6
```

## Outputs

- `posteriors_local/` — MCMC archives, one per group
- `figures_local/` — posterior atlas + per-specimen fits-vs-data
- `figures_atlas_kde_local/` — σ_fib KDE atlas
- `figures_corner_local/` — corner plots

## License

MIT
