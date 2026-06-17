# TE_R01

Bayesian inference of GOH constitutive parameters from biaxial tissue tests using NumPyro / JAX.

## Input

`inputs/Raw_data_AB.csv` — long-format biaxial data (one row per frame). Required columns: `specimen_id`, `test`, `frame`, `lambda1`, `lambda2`, `sigma1`, `sigma2`, `Vol`, `T_exp`.

## Install

```bash
python3 -m pip install -r requirements.txt
```

## Run

Open `Bayesian_GOH.ipynb` in Jupyter or VS Code. Set `T_exp` and `Vol` near the top to pick the day × volume group to fit, then run cells top to bottom. The notebook produces:

- `post_<T_exp>days_<Vol>mL.npz` — saved posterior
- Posterior histograms per parameter, per specimen + a pooled row
- Fits vs data per specimen with ±1σ predictive band

Typical runtime per group on a laptop: ~30–90 min for MCMC plus a few minutes for plotting.

## License

MIT
