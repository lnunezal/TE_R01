"""
CM_corner_plot.py — Corner plots for Path D posteriors (per-chain-per-spec
filter, Path-D-tightened axis bounds).

Same idea as corner_plot.py at the repo root, but:
  - ATLAS_BOUNDS updated to Path D priors (mu ≤ 0.04, k1/k1_2 ≤ 1.0).
  - Per-(chain, spec) chain-mixing filter applied before pooling — matches
    make_plots.py's policy. Stuck chains don't pollute the 2D scatter panels.
  - Default --post_dir is posteriors_v3_d.
  - Only handles the cluster (flat physical) NPZ format; the legacy local
    tanh-squashed format was removed.

Outputs in --fig_dir (default 'figures_corner'):
  corner_<group>.png   — one corner plot per day×volume group
  corner_ALL.png       — combined corner plot pooled across groups

Usage:
    python CM_corner_plot.py
    python CM_corner_plot.py --post_dir posteriors_v3_d --fig_dir figures_corner \\
                             --max_draws 4000
"""
import argparse, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rc('font', family='Arial', size=9)

PARAM_NAMES   = ['mu', 'k1', 'k2', 'kappa', 'alpha', 'k1_2', 'k2_2', 'kappa2', 'alpha2']
ATLAS_BOUNDS  = {'mu':(0,0.04),'k1':(0,1.0),'k2':(0,1000.0),'kappa':(0,0.33),
                 'alpha':(-3.2,3.2),'k1_2':(0,1.0),'k2_2':(0,1000.0),
                 'kappa2':(0,0.33),'alpha2':(-3.2,3.2)}

STUCK_MU_STD_THRESHOLD = 0.001          # matches make_plots.py / CM_atlas_with_derived.py

parser = argparse.ArgumentParser()
parser.add_argument('--post_dir',  type=str, default='posteriors_local',
                    help='Directory containing post_*.npz files.')
parser.add_argument('--fig_dir',   type=str, default='figures_corner_local')
parser.add_argument('--max_draws', type=int, default=4000,
                    help='Subsample posterior to this many draws per group (faster plots).')
args = parser.parse_args()


# ---------------------------------------------------------------------------
# Per-(chain, spec) chain-mixing filter — identical to make_plots.py policy
# ---------------------------------------------------------------------------
def per_chain_spec_mask(d):
    """Return (n_chains, n_specs) bool mask: True = chain c mixed for spec s.
    None if by-chain data missing."""
    if 'mu_by_chain' not in d.files:
        return None
    mu_bc = np.asarray(d['mu_by_chain'])     # (n_chains, n_per_chain, n_specs)
    chain_stds = mu_bc.std(axis=1)            # (n_chains, n_specs)
    return chain_stds > STUCK_MU_STD_THRESHOLD


def load_one(npz_path):
    """Return an (N, 9) array of physical-parameter draws for ONE group, taking
    only (chain, spec) combinations that passed the mixing test. Specimens with
    no good chain fall back to all chains for that specimen (rare).
    Falls back to flat unfiltered draws if no by-chain arrays are stored.
    """
    d = np.load(npz_path, allow_pickle=True)
    keys = set(d.files)
    if not all(p in keys for p in PARAM_NAMES):
        raise ValueError(f'Missing physical params in {npz_path.name}; keys={sorted(keys)}')

    # Prefer per-chain arrays if present (they carry the (chain, spec) info)
    if all(f'{p}_by_chain' in keys for p in PARAM_NAMES):
        mask_cs = per_chain_spec_mask(d)              # (n_chains, n_specs)
        bc_stack = [np.asarray(d[f'{p}_by_chain']) for p in PARAM_NAMES]
        # All share shape (n_chains, n_per_chain, n_specs)
        n_chains, n_per_chain, n_specs = bc_stack[0].shape
        out_rows = []
        for s in range(n_specs):
            kept_c = np.where(mask_cs[:, s])[0] if mask_cs is not None else np.arange(n_chains)
            if kept_c.size == 0:
                kept_c = np.arange(n_chains)          # fallback
            # Pull each parameter's kept draws for this spec, stack on last axis
            cols = [bc[kept_c, :, s].ravel() for bc in bc_stack]   # 9 arrays of equal length
            out_rows.append(np.stack(cols, axis=-1))   # (n_draws_for_spec_s, 9)
        return np.concatenate(out_rows, axis=0)

    # Fallback: NPZ doesn't have by-chain — use the flat physical arrays
    arr = np.stack([np.asarray(d[p]) for p in PARAM_NAMES], axis=-1)
    if arr.ndim == 3:
        arr = arr.reshape(-1, 9)
    return arr


def parse_group_label(npz_path):
    """Extract '14days_60mL' style label from filename."""
    stem = npz_path.stem
    if stem.startswith('post_'):
        stem = stem[len('post_'):]
    return stem


def make_corner(samples, title, out_path, max_draws=4000):
    """Lower-triangle corner plot.
    Diagonal = marginal histogram with median + 95% interval ticks.
    Lower triangle = 2D hexbin density.
    """
    rng = np.random.default_rng(0)
    if samples.shape[0] > max_draws:
        idx = rng.choice(samples.shape[0], size=max_draws, replace=False)
        samples = samples[idx]
    n = samples.shape[1]
    assert n == 9, f'Expected 9 params, got {n}'
    fig, axes = plt.subplots(n, n, figsize=(1.6 * n, 1.6 * n), sharex=False, sharey=False)
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False); continue
            xi = samples[:, j]
            lo_x, hi_x = ATLAS_BOUNDS[PARAM_NAMES[j]]
            if i == j:
                ax.hist(xi, bins=40, range=(lo_x, hi_x), color='teal', alpha=0.7,
                        density=True, edgecolor='none')
                med  = np.median(xi)
                q025 = np.quantile(xi, 0.025); q975 = np.quantile(xi, 0.975)
                ax.axvline(med,  color='black', ls='--', lw=0.8)
                ax.axvline(q025, color='teal',  ls=':',  lw=0.6)
                ax.axvline(q975, color='teal',  ls=':',  lw=0.6)
                ax.set_xlim(lo_x, hi_x); ax.set_yticks([])
            else:
                yi = samples[:, i]
                lo_y, hi_y = ATLAS_BOUNDS[PARAM_NAMES[i]]
                ax.hexbin(xi, yi, gridsize=30, cmap='Blues', mincnt=1,
                          extent=(lo_x, hi_x, lo_y, hi_y))
                ax.set_xlim(lo_x, hi_x); ax.set_ylim(lo_y, hi_y)
            if i < n - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(PARAM_NAMES[j], fontsize=10); ax.tick_params(axis='x', labelsize=7)
            if j > 0:
                ax.set_yticklabels([])
            else:
                if i > 0:
                    ax.set_ylabel(PARAM_NAMES[i], fontsize=10); ax.tick_params(axis='y', labelsize=7)
            ax.tick_params(direction='in', length=2)
    fig.suptitle(title, fontsize=14, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close()
    print(f'  -> {out_path}')


if __name__ == '__main__':
    post_dir = Path(args.post_dir)
    if not post_dir.exists():
        raise SystemExit(f'Posterior directory not found: {post_dir}')
    npz_files = sorted(post_dir.glob('post_*.npz'))
    if not npz_files:
        raise SystemExit(f'No post_*.npz in {post_dir}')

    fig_dir = Path(args.fig_dir); fig_dir.mkdir(exist_ok=True)
    print(f'Reading posteriors from: {post_dir}')
    print(f'Writing corner plots to: {fig_dir}')
    print(f'Stuck-chain threshold:  std(μ_{{c,s}}) > {STUCK_MU_STD_THRESHOLD}')

    all_samples = []
    for npz in npz_files:
        label = parse_group_label(npz)
        try:
            s = load_one(npz)
            print(f'  {label}: {s.shape[0]:,} filtered posterior draws')
            make_corner(s, f'Corner plot — {label}  (Path D, per-(chain, spec) filtered)',
                        fig_dir / f'corner_{label}.png',
                        max_draws=args.max_draws)
            all_samples.append(s)
        except Exception as e:
            print(f'  {label}: FAILED {type(e).__name__}: {e}')

    if all_samples:
        combined = np.concatenate(all_samples, axis=0)
        print(f'\nCombined (all groups): {combined.shape[0]:,} filtered draws')
        make_corner(combined,
                    'Corner plot — all groups combined  (Path D, per-(chain, spec) filtered)',
                    fig_dir / 'corner_ALL.png',
                    max_draws=args.max_draws * 2)

    print('\nDone.')
