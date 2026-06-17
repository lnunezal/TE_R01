"""
fit_one_group.py — Path D: same TWO-fiber GOH (9 params) as Path C, with
FURTHER-TIGHTENED Uniform priors on mu, k1 and k1_2.

Change vs. Path C:
    Path C  mu    ~ Uniform(1e-5, 0.05)
    Path D  mu    ~ Uniform(1e-5, 0.04)             ← bound moved in from 0.05
                                                       (Path C posterior was
                                                       comfortably inside this)

    Path C  k1, k1_2 ~ Uniform(1e-5, 2.0)
    Path D  k1, k1_2 ~ Uniform(1e-5, 1.0)           ← upper half of [0, 2] was
                                                       empty in Path C; tighter
                                                       bound is more honest
                                                       without clipping any
                                                       posterior mass

Change vs. Path B (cumulative, for reference):
    Path B  k1, k1_2 ~ Uniform(1e-5, 99 / 100)      ← too wide; implicit bias
                                                       toward implausibly large
                                                       k1

All other priors, the likelihood, the sampler settings (NUTS, 4 chains, 3000
warmup, 2000 samples, target accept 0.95), and the chain-quality filter are
unchanged from Path C so the comparison stays clean.

Parameters: mu (matrix), k1, k2, kappa, alpha, k1_2, k2_2, kappa2, alpha2
Each specimen is fit independently (Uniform on physical bounds, alpha ~ Normal).
"""
import argparse, contextlib, io, os, sys, time, warnings
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--group', type=str, default=None)
parser.add_argument('--T', type=int, default=None)
parser.add_argument('--V', type=int, default=None)
parser.add_argument('--group_index', type=int, default=None)
parser.add_argument('--csv', type=str, default='inputs/curves_long_advisor.csv')
parser.add_argument('--out_dir', type=str, default='posteriors_local')
parser.add_argument('--num_warmup', type=int, default=3000)
parser.add_argument('--num_samples', type=int, default=2000)
parser.add_argument('--num_chains', type=int, default=4)
parser.add_argument('--target_accept', type=float, default=0.95)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--include_equi', action='store_true',
                    help='Include Equi tests. Default: OFF (matches original notebook).')
args = parser.parse_args()

GROUPS = [
    ('3days_60mL',  3, 60), ('3days_90mL',  3, 90),
    ('7days_30mL',  7, 30), ('7days_60mL',  7, 60), ('7days_90mL',  7, 90),
    ('14days_30mL', 14, 30),('14days_60mL', 14, 60),('14days_90mL', 14, 90),
]
if args.group_index is not None:
    label, T, V = GROUPS[args.group_index]
elif args.group:
    label = args.group
    _, T, V = next(g for g in GROUPS if g[0] == label)
elif args.T and args.V:
    T, V = args.T, args.V; label = f'{T}days_{V}mL'
else:
    raise ValueError('Provide --group, --T --V, or --group_index')

os.environ.setdefault('XLA_FLAGS', f'--xla_force_host_platform_device_count={args.num_chains}')
import jax, jax.numpy as jnp
from jax import random, vmap
import numpyro
from numpyro.infer import MCMC, NUTS, Predictive
import numpyro.distributions as dist
numpyro.set_host_device_count(args.num_chains)

PARAM_NAMES = ['mu', 'k1', 'k2', 'kappa', 'alpha', 'k1_2', 'k2_2', 'kappa2', 'alpha2']
N_PARAMS    = 9
BOUNDS = {
    'mu':     (1e-5,    0.04),   # Path D: narrowed from 0.05 (was Path C)
    'k1':     (1e-5,    1.0),    # Path D: narrowed from 2.0  (was Path C)
    'k2':     (1e-5, 1000.0),
    'kappa':  (1e-5,    0.33),
    'k1_2':   (1e-5,    1.0),    # Path D: narrowed from 2.0  (was Path C)
    'k2_2':   (1e-5, 1000.0),
    'kappa2': (1e-5,    0.33),
}


def GOH_two(params, lmx, lmy, lmz):
    mu, k1, k2, kappa, alpha, k1_2, k2_2, kappa2, alpha2 = params
    a1 = jnp.array([jnp.cos(alpha),  jnp.sin(alpha),  0.0])
    a2 = jnp.array([jnp.cos(alpha2), jnp.sin(alpha2), 0.0])
    M1, M2 = jnp.outer(a1, a1), jnp.outer(a2, a2)
    F  = jnp.array([[lmx, 0, 0], [0, lmy, 0], [0, 0, lmz]])
    C  = F.T @ F
    invC = jnp.linalg.inv(C)
    I  = jnp.eye(3)
    I1 = C[0, 0] + C[1, 1] + C[2, 2]
    I4   = jnp.tensordot(C, M1)
    I4_2 = jnp.tensordot(C, M2)
    E1 = kappa  * I1 + (1 - 3 * kappa)  * I4   - 1.0
    E2 = kappa2 * I1 + (1 - 3 * kappa2) * I4_2 - 1.0
    S2 = (mu * I
          + 2 * k1   * jnp.exp(k2   * E1**2) * E1 * (kappa  * I + (1 - 3 * kappa ) * M1)
          + 2 * k1_2 * jnp.exp(k2_2 * E2**2) * E2 * (kappa2 * I + (1 - 3 * kappa2) * M2))
    p  = S2[2, 2] / invC[2, 2]
    S  = -p * invC + S2
    sgm = F @ S @ F.T
    return sgm[0, 0], sgm[1, 1]


GOH_vmap = vmap(GOH_two, in_axes=(0, 0, 0, 0), out_axes=(0, 0))


def build_group_inputs(df, T, V, include_equi=False):
    g = df[(df['T_exp'] == T) & (df['Vol'] == V)].copy()
    if not include_equi:
        g = g[g['test'].isin(['OffX', 'OffY'])]   # original notebook excluded Equi
    if g.empty:
        return None, None
    specimens = sorted(g['specimen_id'].unique())
    g['spec_id'] = g['specimen_id'].map({s: i for i, s in enumerate(specimens)})
    # 3-way flag like Bayesian_GOH_1.ipynb: 0=OffX, 1=OffY, 2=Equi
    g['test_flag'] = g['test'].map({'OffX': 0, 'OffY': 1, 'Equi': 2})
    data = np.vstack([g['spec_id'].to_numpy(), g['lambda1'].to_numpy(), g['lambda2'].to_numpy(),
                      g['sigma1'].to_numpy(), g['sigma2'].to_numpy(), g['test_flag'].to_numpy()])
    keep = ~np.isnan(data[1:5]).any(axis=0)
    data = data[:, keep]
    sub = g.drop_duplicates('specimen_id').set_index('specimen_id')
    meta = {
        'T_exp': int(T), 'Vol': int(V),
        'specimens': specimens, 'n_samples': len(specimens),
        'theta_area':    sub.loc[specimens, 'theta_area'].to_dict(),
        'theta_growth':  sub.loc[specimens, 'theta_growth'].to_dict()  if 'theta_growth'  in sub.columns else {},
        'theta_elastic': sub.loc[specimens, 'theta_elastic'].to_dict() if 'theta_elastic' in sub.columns else {},
        'location':      sub.loc[specimens, 'location'].to_dict(),
    }
    return data, meta


def make_model(n_samples):
    def model(i_sample, lmx, lmy, sgmx_gt=None, sgmy_gt=None):
        with numpyro.plate('plate_i', n_samples):
            mu     = numpyro.sample('mu',     dist.Uniform(*BOUNDS['mu']))
            k1     = numpyro.sample('k1',     dist.Uniform(*BOUNDS['k1']))
            k2     = numpyro.sample('k2',     dist.Uniform(*BOUNDS['k2']))
            kappa  = numpyro.sample('kappa',  dist.Uniform(*BOUNDS['kappa']))
            alpha  = numpyro.sample('alpha',  dist.Normal(0.0, 1.0))
            k1_2   = numpyro.sample('k1_2',   dist.Uniform(*BOUNDS['k1_2']))
            k2_2   = numpyro.sample('k2_2',   dist.Uniform(*BOUNDS['k2_2']))
            kappa2 = numpyro.sample('kappa2', dist.Uniform(*BOUNDS['kappa2']))
            alpha2 = numpyro.sample('alpha2', dist.Normal(0.0, 1.0))
        params_i = jnp.stack([mu, k1, k2, kappa, alpha, k1_2, k2_2, kappa2, alpha2], axis=-1)
        lmz = 1.0 / (lmx * lmy)
        sgmx_pr, sgmy_pr = GOH_vmap(params_i[i_sample], lmx, lmy, lmz)
        sgm_noise = numpyro.sample('sgm_noise', dist.HalfNormal(0.005))
        with numpyro.plate('data', len(lmx)):
            numpyro.sample('obs_sgmx', dist.Normal(sgmx_pr, sgm_noise), obs=sgmx_gt)
            numpyro.sample('obs_sgmy', dist.Normal(sgmy_pr, sgm_noise), obs=sgmy_gt)
    return model


def main():
    os.makedirs(args.out_dir, exist_ok=True)
    out_npz = os.path.join(args.out_dir, f'post_{label}.npz')
    if not os.path.exists(args.csv):
        sys.exit(f'CSV not found at {args.csv}. Cwd={os.getcwd()}')

    df = pd.read_csv(args.csv)
    data, meta = build_group_inputs(df, T, V, include_equi=args.include_equi)
    if data is None:
        sys.exit(f'No specimens for {label}.')
    n_samples = meta['n_samples']
    print(f'[path B | {label}]  n_specs={n_samples}  n_frames={data.shape[1]}  '
          f'include_equi={args.include_equi}  jax devices={jax.devices()}', flush=True)

    t0 = time.time()
    kernel = NUTS(make_model(n_samples), target_accept_prob=args.target_accept)
    mcmc = MCMC(kernel, num_warmup=args.num_warmup, num_samples=args.num_samples,
                num_chains=args.num_chains, chain_method='parallel', progress_bar=False)
    mcmc.run(random.PRNGKey(args.seed),
             data[0, :].astype(int), data[1, :], data[2, :], data[3, :], data[4, :])
    posterior = mcmc.get_samples()
    by_chain  = mcmc.get_samples(group_by_chain=True)

    # === Stuck-chain filter (apply BEFORE Predictive so saved bands are clean) ===
    # Detect "stuck" chains via per-chain, per-specimen std of mu.
    # A healthy chain has std ≥ ~0.001 across [0, 0.05]; a stuck chain has std ~ 1e-6.
    STUCK_MU_STD = 0.001
    mu_bc = np.asarray(by_chain['mu'])           # (n_chains, n_per_chain, n_specs)
    chain_stds = mu_bc.std(axis=1)                # (n_chains, n_specs)
    mask_cs = chain_stds > STUCK_MU_STD           # True = chain mixed for that specimen
    # Keep chains good for at least half of specimens (= "globally good")
    keep_chains = mask_cs.sum(axis=1) >= max(1, n_samples // 2)
    n_kept = int(keep_chains.sum())
    n_total_chains = int(keep_chains.size)
    print(f'[stuck-chain filter] kept {n_kept}/{n_total_chains} chains '
          f'(mu_std threshold={STUCK_MU_STD})', flush=True)

    # Build a filtered posterior dict by concatenating draws from kept chains
    def _flatten_kept(arr_bc):
        kept = arr_bc[keep_chains]
        return kept.reshape(-1, *kept.shape[2:]) if kept.ndim > 2 else kept.ravel()
    filtered_posterior = {k: _flatten_kept(np.asarray(v)) for k, v in by_chain.items()}

    n_post_filtered = filtered_posterior['mu'].shape[0]
    print(f'[stuck-chain filter] filtered posterior draws = {n_post_filtered}'
          f' (full = {posterior["mu"].shape[0]})', flush=True)

    sub_idx = np.random.RandomState(0).choice(n_post_filtered,
                                              size=min(500, n_post_filtered), replace=False)
    sub_posterior = {k: v[sub_idx] for k, v in filtered_posterior.items()}
    predictive = Predictive(make_model(n_samples), sub_posterior)
    pred = predictive(random.PRNGKey(1),
                      data[0, :].astype(int), data[1, :], data[2, :], None, None)
    sgmx_pred = np.asarray(pred['obs_sgmx'])
    sgmy_pred = np.asarray(pred['obs_sgmy'])

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mcmc.print_summary(exclude_deterministic=True)
    summary_text = buf.getvalue()

    np.savez(out_npz,
             group_label=label, T_exp=T, Vol=V,
             n_specimens=n_samples, n_chains=args.num_chains,
             num_warmup=args.num_warmup, num_samples=args.num_samples,
             include_equi=bool(args.include_equi),
             stuck_mu_threshold=STUCK_MU_STD,
             chains_kept=np.array(keep_chains),       # (n_chains,) bool
             chains_mask_per_spec=np.array(mask_cs),  # (n_chains, n_specs) bool
             n_chains_kept=n_kept,
             specimens=np.array(meta['specimens']),
             theta_area=np.array([meta['theta_area'].get(s, np.nan)    for s in meta['specimens']]),
             theta_growth=np.array([meta['theta_growth'].get(s, np.nan)   for s in meta['specimens']]),
             theta_elastic=np.array([meta['theta_elastic'].get(s, np.nan) for s in meta['specimens']]),
             location=np.array([str(meta['location'].get(s, '')) for s in meta['specimens']]),
             **{p: np.asarray(posterior[p]) for p in PARAM_NAMES},
             sgm_noise=np.asarray(posterior['sgm_noise']),
             **{f'{p}_by_chain': np.asarray(by_chain[p]) for p in PARAM_NAMES},
             data_spec_id=data[0, :].astype(int),
             data_lambda1=data[1, :], data_lambda2=data[2, :],
             data_sigma1 =data[3, :], data_sigma2 =data[4, :],
             data_flag=data[5, :].astype(int),    # 0=OffX, 1=OffY, 2=Equi
             pred_sgmx=sgmx_pred, pred_sgmy=sgmy_pred,
             summary_text=summary_text)
    print(f'[path B | {label}] saved {out_npz}  ({(time.time()-t0)/60:.1f} min)', flush=True)
    print('\n----- mcmc.print_summary -----\n' + summary_text, flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore', category=UserWarning)
    main()
