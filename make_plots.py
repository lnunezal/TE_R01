"""
make_plots.py — Path D (two-fiber, Uniform per-spec; tighter mu/k1/k1_2 priors)
post-processing.

Reads posteriors_v3_d/post_<group>.npz and produces:
  figures_v3_d/posterior_atlas_4xP.png       (rows: 3d/7d/14d/All, cols: params)
  figures_v3_d/fits_<group>.png              (per-specimen fits-vs-data panel)
  figures_v3_d/diag_chains_<param>_<group>.png   (per-chain histograms)
  figures_v3_d/mechanics_vs_growth.png
  posteriors_v3_d/posterior_summary_4rows.csv
  posteriors_v3_d/posterior_medians_per_specimen.csv
"""
import argparse, os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rc('font', family='DejaVu Sans', size=10)

PARAM_NAMES   = ['mu', 'k1', 'k2', 'kappa', 'alpha', 'k1_2', 'k2_2', 'kappa2', 'alpha2']  # 9 params — two fibers
ATLAS_BOUNDS  = {'mu':(0,0.04),'k1':(0,1.0),'k2':(0,1000.0),'k1_2':(0,1.0),'k2_2':(0,1000.0),'kappa2':(0,0.33),'alpha2':(-3.2,3.2),
                 'kappa':(0,0.33),'alpha':(-3.2,3.2)}

parser = argparse.ArgumentParser()
parser.add_argument('--post_dir', type=str, default='posteriors_local')
parser.add_argument('--fig_dir',  type=str, default='figures_local')
args = parser.parse_args()
POST_DIR, FIG_DIR = args.post_dir, args.fig_dir
os.makedirs(FIG_DIR, exist_ok=True)

GROUP_LABELS = [f'{T}days_{V}mL' for T in [3, 7, 14] for V in [30, 60, 90]]
GROUPS_FIT   = [g for g in GROUP_LABELS if os.path.exists(os.path.join(POST_DIR, f'post_{g}.npz'))]
print(f'POST_DIR={POST_DIR}, found: {GROUPS_FIT}')


def load(label):
    return np.load(os.path.join(POST_DIR, f'post_{label}.npz'), allow_pickle=True)


# === Stuck-chain filter ===
# A chain is "stuck" when it landed in a single mode and never moved. We detect
# this by checking the per-chain std of mu (a parameter that should always be
# uncertain to ≥ a few percent of its bound). Chains with mu-std below the
# threshold are dropped from every parameter plot for that specimen.
STUCK_MU_STD_THRESHOLD = 0.001     # 2% of mu's [0, 0.05] range
DIAGNOSE_PARAM = 'mu'              # parameter used to flag stuck chains


def good_chain_mask(d):
    """Return a (n_chains, n_specs) boolean mask: True = chain mixed for that
    specimen; False = chain stuck. Uses per-chain mu std as the criterion.
    Falls back to "all chains good" if by-chain data isn't saved.
    """
    key = f'{DIAGNOSE_PARAM}_by_chain'
    if key not in d.files:
        # Old NPZ without by-chain info — keep everything
        any_param = next(p for p in PARAM_NAMES if p in d.files)
        n_total = np.asarray(d[any_param]).shape[0]
        n_specs = np.asarray(d[any_param]).shape[1]
        return np.ones((1, n_specs), dtype=bool), n_total
    arr = np.asarray(d[key])              # (n_chains, n_samples_per_chain, n_specs)
    n_chains, n_per_chain, n_specs = arr.shape
    # Per-chain, per-specimen std of mu (in physical units)
    chain_stds = arr.std(axis=1)          # (n_chains, n_specs)
    mask = chain_stds > STUCK_MU_STD_THRESHOLD
    return mask, n_per_chain


def filtered_param_for_group(g, p):
    """Return mu/k1/etc samples for one group, dropping stuck chains per specimen."""
    d = load(g)
    arr_full = np.asarray(d[p])           # (n_total_samples, n_specs)
    key_bc = f'{p}_by_chain'
    if key_bc in d.files:
        # We have by-chain data — apply mask per (chain, spec)
        bc = np.asarray(d[key_bc])        # (n_chains, n_per_chain, n_specs)
        mask_cs, _ = good_chain_mask(d)   # (n_chains, n_specs)
        out = []
        for s in range(bc.shape[2]):
            for c in range(bc.shape[0]):
                if mask_cs[c, s]:
                    out.append(bc[c, :, s])
        if not out:
            return arr_full.ravel()        # fallback if everything got filtered
        return np.concatenate(out)
    else:
        return arr_full.ravel()           # no by-chain info — return all


def stack_param(group_labels, p):
    """Stack a parameter across groups, with stuck-chain filtering applied."""
    return np.concatenate([filtered_param_for_group(g, p) for g in group_labels])


def atlas():
    """4 rows × 9 cols posterior atlas.
    Rows = final expansion volumes (30 mL, 60 mL, 90 mL, All Volume).
    Each cell overlays the 3 day groups (3, 7, 14 days) in their colors.
    Layout mirrors slide 6 of FigureDrafts_Tina.pptx but for GOH parameters.
    """
    # Helper: groups grouped by both volume and day
    def groups_for(vol=None, day=None):
        out = []
        for g in GROUPS_FIT:
            if day is not None and not g.startswith(f'{day}days'):
                continue
            if vol is not None and not g.endswith(f'{vol}mL'):
                continue
            out.append(g)
        return out

    vol_rows = [
        ('30 mL',      [30],          groups_for(vol=30)),
        ('60 mL',      [60],          groups_for(vol=60)),
        ('90 mL',      [90],          groups_for(vol=90)),
        ('All Volume', [30, 60, 90],  GROUPS_FIT),
    ]
    DAY_COLORS = {3: '#4C9BE8', 7: '#9B8DE5', 14: '#6BCF9B'}
    n_cols = len(PARAM_NAMES)
    fig, axes = plt.subplots(len(vol_rows), n_cols, figsize=(2.6*n_cols, 1.9*len(vol_rows)))
    for r, (rlabel, vols_in_row, _) in enumerate(vol_rows):
        for c, p in enumerate(PARAM_NAMES):
            ax = axes[r, c]
            lo, hi = ATLAS_BOUNDS[p]
            for day in [3, 7, 14]:
                # All groups for this (day, vols_in_row) combination
                sub_gs = [g for g in GROUPS_FIT
                          if g.startswith(f'{day}days')
                          and any(g.endswith(f'{v}mL') for v in vols_in_row)]
                if not sub_gs: continue
                s = stack_param(sub_gs, p)
                ax.hist(s, bins=50, range=(lo, hi), density=True,
                        color=DAY_COLORS[day], alpha=0.55,
                        label=(f'{day} days' if r == 0 and c == 0 else None))
            ax.set_xlim(lo, hi); ax.set_yticks([])
            if r == 0: ax.set_title(p, fontsize=11)
            if c == 0: ax.set_ylabel(rlabel, fontsize=11)
            ax.tick_params(axis='x', labelsize=7); ax.grid(True, alpha=.25, linestyle=':')
    handles = [plt.Rectangle((0, 0), 1, 1, color=DAY_COLORS[d], alpha=0.55) for d in [3, 7, 14]]
    fig.legend(handles, ['3 days', '7 days', '14 days'],
               loc='lower center', ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(rect=[0, 0.02, 1, 1])
    out = os.path.join(FIG_DIR, f'posterior_atlas_volumes_x_params.png')
    plt.savefig(out, dpi=200, bbox_inches='tight'); plt.close()
    print('Saved:', out)
    # Return a (label, groups) summary so summary_csv can run unchanged
    return [(lbl, gs) for (lbl, _, gs) in vol_rows]


def summary_csv(rows_def):
    rs = []
    for rlabel, gs in rows_def:
        if not gs: continue
        for p in PARAM_NAMES:
            s = stack_param(gs, p)
            rs.append({'row':rlabel,'param':p,'median':np.median(s),'mean':s.mean(),
                       'q025':np.quantile(s,0.025),'q975':np.quantile(s,0.975)})
    pd.DataFrame(rs).to_csv(os.path.join(POST_DIR, 'posterior_summary_4rows.csv'), index=False)
    print('Saved posterior_summary_4rows.csv')


def _GOH_two_numpy(params, lmx, lmy):
    """Numpy GOH stress (two fibers) for a single specimen, single frame.
    params (physical units): [mu, k1, k2, kappa, alpha, k1_2, k2_2, kappa2, alpha2]
    Returns (sigma_xx, sigma_yy).
    """
    mu, k1, k2, kappa, alpha, k1_2, k2_2, kappa2, alpha2 = params
    lmz = 1.0 / (lmx * lmy)
    a1 = np.array([np.cos(alpha),  np.sin(alpha),  0.0])
    a2 = np.array([np.cos(alpha2), np.sin(alpha2), 0.0])
    M1 = np.outer(a1, a1); M2 = np.outer(a2, a2)
    F  = np.diag([lmx, lmy, lmz])
    C  = F.T @ F
    invC = np.linalg.inv(C)
    I  = np.eye(3)
    I1 = C.trace()
    I4   = np.tensordot(C, M1)
    I4_2 = np.tensordot(C, M2)
    E1 = kappa  * I1 + (1 - 3 * kappa)  * I4   - 1.0
    E2 = kappa2 * I1 + (1 - 3 * kappa2) * I4_2 - 1.0
    S2 = (mu * I
          + 2 * k1   * np.exp(k2   * E1**2) * E1 * (kappa  * I + (1 - 3 * kappa ) * M1)
          + 2 * k1_2 * np.exp(k2_2 * E2**2) * E2 * (kappa2 * I + (1 - 3 * kappa2) * M2))
    p  = S2[2, 2] / invC[2, 2]
    S  = -p * invC + S2
    sgm = F @ S @ F.T
    return float(sgm[0, 0]), float(sgm[1, 1])


def _global_good_chains(d, min_specs_fraction=0.5):
    """A chain is kept if it mixed for at least half the specimens.
    Returns (keep_chains,) bool array of shape (n_chains,).
    """
    mask_cs, _ = good_chain_mask(d)
    n_specs = mask_cs.shape[1]
    return mask_cs.sum(axis=1) >= max(1, int(min_specs_fraction * n_specs))


def _gather_filtered_phys_samples(d, n_draws_target=300):
    """Return (n_draws, n_specs, 9) array of physical posterior draws, taking
    only globally-good chains. Capped at n_draws_target to keep plotting fast."""
    keep = _global_good_chains(d)
    n_chains_total = keep.size
    n_kept = int(keep.sum())
    if n_kept == 0:
        # Fall back to all chains rather than crashing
        keep = np.ones(n_chains_total, dtype=bool)
        n_kept = n_chains_total
    # by_chain arrays are (n_chains, n_per_chain, n_specs)
    stacks = []
    for p in PARAM_NAMES:
        bc = np.asarray(d[f'{p}_by_chain'])
        stacks.append(bc[keep])               # (n_kept, n_per_chain, n_specs)
    arr = np.stack(stacks, axis=-1)           # (n_kept, n_per_chain, n_specs, 9)
    # Flatten chains × samples → one draw axis
    n_per_chain = arr.shape[1]; n_specs = arr.shape[2]
    arr = arr.reshape(n_kept * n_per_chain, n_specs, 9)
    # Subsample
    rng = np.random.RandomState(0)
    sub = rng.choice(arr.shape[0], size=min(n_draws_target, arr.shape[0]), replace=False)
    return arr[sub], n_kept, n_chains_total


def fits_vs_data_panel(label):
    """Per-specimen fits-vs-data panel using **stuck-chain-filtered** predictive
    bands. Re-computes the GOH model directly from physical-parameter samples
    (only globally-good chains) so the bands never include saturated-mode garbage.
    """
    d = load(label)
    n_spec = int(d['n_specimens'])
    spec_id = np.asarray(d['data_spec_id'])
    l1 = np.asarray(d['data_lambda1']); l2 = np.asarray(d['data_lambda2'])
    sg1 = np.asarray(d['data_sigma1']);  sg2 = np.asarray(d['data_sigma2'])
    flag_col = 'data_flag' if 'data_flag' in d.files else 'data_offy_flag'
    flag = np.asarray(d[flag_col])
    specs = list(d['specimens'])
    # Filtered physical-param posterior draws
    phys, n_kept, n_total = _gather_filtered_phys_samples(d)   # (n_draws, n_spec, 9)
    print(f'  {label}: kept {n_kept}/{n_total} chains for predictive bands')
    # Compute predictive sigma_xx / sigma_yy for each (draw, frame) per specimen
    sgmx_pred = np.zeros((phys.shape[0], len(l1)))
    sgmy_pred = np.zeros((phys.shape[0], len(l1)))
    for s in range(n_spec):
        idx = np.where(spec_id == s)[0]
        if len(idx) == 0: continue
        # Loop over draws (small enough); each draw uses the same params per spec
        for di in range(phys.shape[0]):
            params = phys[di, s, :]
            for k in idx:
                sx, sy = _GOH_two_numpy(params, l1[k], l2[k])
                sgmx_pred[di, k] = sx
                sgmy_pred[di, k] = sy
    # Loading-branch helper
    def load_slice(lam):
        if len(lam) < 3: return slice(0, len(lam))
        peak = int(np.argmax(lam))
        return slice(0, peak + 1)

    present = sorted(np.unique(flag).astype(int).tolist())
    name_for = {0: 'OffX', 1: 'OffY', 2: 'Equi'}
    test_cols = [(f, name_for.get(f, f'flag={f}')) for f in present]
    n_cols = len(test_cols)
    fig, axes = plt.subplots(n_spec, n_cols, figsize=(5*n_cols, 3*n_spec), squeeze=False)
    for i in range(n_spec):
        for j, (fval, tlab) in enumerate(test_cols):
            ax = axes[i, j]
            mask = (spec_id == i) & (flag == fval)
            if mask.sum() == 0: ax.set_visible(False); continue
            x1 = l1[mask]; sg1g = sg1[mask]; pr1 = sgmx_pred[:, mask]
            x2 = l2[mask]; sg2g = sg2[mask]; pr2 = sgmy_pred[:, mask]
            lsl = load_slice(x1 + x2)
            # Keep experimental order (do NOT sort by stretch). For off-axis
            # tests the held axis (lambda1 in OffY / lambda2 in OffX) wobbles
            # slightly due to control feedback — sorting by that wobbling axis
            # jumbled the frames out of time order and produced artificial
            # vertical zigzag spikes in the prediction curve. Using the raw
            # frame index = experimental time order traces the actual
            # trajectory through (stretch, stress) space.
            o1 = np.arange(len(x1[lsl]))
            o2 = np.arange(len(x2[lsl]))
            ax.plot(x1, sg1g, '.', color='0', ms=4)
            ax.plot(x2, sg2g, '.', color='0', ms=4)
            x1l = x1[lsl][o1]; m1 = pr1.mean(0)[lsl][o1]; s1 = pr1.std(0)[lsl][o1]
            x2l = x2[lsl][o2]; m2 = pr2.mean(0)[lsl][o2]; s2 = pr2.std(0)[lsl][o2]
            ax.plot(x1l, m1, color='0.3', lw=1)
            ax.fill_between(x1l, m1 - s1, m1 + s1, alpha=0.5, color='indianred')
            ax.plot(x2l, m2, color='0.3', lw=1)
            ax.fill_between(x2l, m2 - s2, m2 + s2, alpha=0.5, color='cornflowerblue')
            ax.set_xlabel('Stretch', size=12)
            if j == 0: ax.set_ylabel(f'{specs[i]}\nStress [MPa]', size=10)
            if i == 0: ax.set_title(tlab, fontsize=12)
            ax.grid(True, alpha=.3, linestyle=':')
    fig.suptitle(f'{label}  ({n_kept}/{n_total} chains kept)', fontsize=18)
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    out = os.path.join(FIG_DIR, f'fits_{label}.png')
    plt.savefig(out, dpi=160); plt.close()
    print('Saved:', out)


def diag_chains(label, param='mu'):
    d = load(label)
    key = f'{param}_by_chain'
    if key not in d.files:
        return
    arr = np.asarray(d[key])      # (n_chains, n_samples, n_specs)
    n_chains, _, n_spec = arr.shape
    lo, hi = ATLAS_BOUNDS[param]
    # Per-spec stuck-chain mask (from this script's good_chain_mask)
    mask_cs, _ = good_chain_mask(d)         # (n_chains, n_specs) True=mixed
    # Global chains-kept-for-Predictive mask (saved by fit_one_group.py)
    chains_kept = (np.asarray(d['chains_kept']) if 'chains_kept' in d.files
                   else mask_cs.sum(axis=1) >= max(1, n_spec // 2))
    n_cols = min(5, n_spec); n_rows = (n_spec + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 2.4*n_rows), sharex=True)
    axes = np.atleast_2d(axes).ravel()
    cc = (['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#8c564b','#e377c2','#7f7f7f',
           '#bcbd22','#17becf','#aec7e8','#ffbb78','#98df8a','#ff9896','#c5b0d5','#c49c94'])
    for i in range(n_spec):
        ax = axes[i]
        n_good_here = 0
        for c in range(n_chains):
            mixed_for_spec = bool(mask_cs[c, i]) if c < mask_cs.shape[0] else True
            kept_globally  = bool(chains_kept[c])
            n_good_here += int(mixed_for_spec)
            if mixed_for_spec and kept_globally:
                ax.hist(arr[c, :, i], bins=30, range=(lo, hi),
                        color=cc[c % len(cc)], alpha=0.55,
                        label=(f'chain {c}' if i == 0 else None))
            else:
                ax.hist(arr[c, :, i], bins=30, range=(lo, hi),
                        color=cc[c % len(cc)], alpha=0.25,
                        histtype='step', linewidth=0.6,
                        label=(f'chain {c} (dropped)' if i == 0 else None))
        ax.set_title(f'spec {i}: {d["specimens"][i]}  ({n_good_here}/{n_chains} mixed)', fontsize=8)
        ax.set_xlim(lo, hi); ax.set_yticks([])
        if i == 0: ax.legend(fontsize=5, ncol=2, loc='upper right')
    for j in range(n_spec, len(axes)): axes[j].set_visible(False)
    n_kept_glob = int(chains_kept.sum())
    fig.suptitle(f'{param} per specimen, by chain — {label}  '
                 f'(globally kept for Predictive: {n_kept_glob}/{n_chains})',
                 y=1.02, fontsize=11)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, f'diag_chains_{param}_{label}.png')
    plt.savefig(out, dpi=140, bbox_inches='tight'); plt.close()
    print('Saved:', out)


def medians_csv():
    rows = []
    for label in GROUPS_FIT:
        d = load(label)
        T, V = int(d['T_exp']), int(d['Vol'])
        specs = list(d['specimens'])
        for i, s in enumerate(specs):
            row = {'group':label, 'specimen':s, 'T_exp':T, 'Vol':V,
                   'theta_area':    float(d['theta_area'][i])    if not np.isnan(d['theta_area'][i])    else np.nan,
                   'theta_growth':  float(d['theta_growth'][i])  if not np.isnan(d['theta_growth'][i])  else np.nan,
                   'theta_elastic': float(d['theta_elastic'][i]) if not np.isnan(d['theta_elastic'][i]) else np.nan,
                   'location':      str(d['location'][i])}
            for p in PARAM_NAMES:
                row[p + '_med'] = float(np.median(np.asarray(d[p])[:, i]))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(POST_DIR, 'posterior_medians_per_specimen.csv'), index=False)
    print('Saved posterior_medians_per_specimen.csv')
    return df


def mechanics_vs_growth(df):
    DAY_COLORS  = {3:'#4C9BE8', 7:'#9B8DE5', 14:'#6BCF9B'}
    VOL_MARKERS = {30:'o', 60:'s', 90:'^'}
    plot_params = ['mu', 'k1', 'k2', 'kappa']
    sub = df.dropna(subset=['theta_area']).copy()
    if sub.empty:
        print('Skipping mechanics-vs-growth (no theta_area).'); return
    fig, axes = plt.subplots(1, len(plot_params), figsize=(3.4*len(plot_params), 3.4), squeeze=False)
    for c, p in enumerate(plot_params):
        ax = axes[0, c]
        for (T, V), gdf in sub.groupby(['T_exp', 'Vol']):
            ax.scatter(gdf['theta_area'], gdf[p + '_med'],
                       color=DAY_COLORS[T], marker=VOL_MARKERS[V],
                       s=50, alpha=0.85, edgecolor='black', linewidth=0.4, label=f'{T}d/{V}mL')
        ax.set_xlabel(r'$\theta_{area}$ (apex)'); ax.set_ylabel(f'{p} (median)')
        ax.grid(True, alpha=.3, linestyle=':')
        if c == len(plot_params)-1:
            ax.legend(fontsize=6, ncol=2, bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    out = os.path.join(FIG_DIR, 'mechanics_vs_growth.png')
    plt.savefig(out, dpi=200, bbox_inches='tight'); plt.close()
    print('Saved:', out)


if __name__ == '__main__':
    rows_def = atlas()
    summary_csv(rows_def)
    df_med = medians_csv()
    mechanics_vs_growth(df_med)
    for label in GROUPS_FIT:
        fits_vs_data_panel(label)
        diag_chains(label, param='mu')
    print('Done.')
