"""
CM_atlas_with_derived.py — Refined version of atlas_with_derived.py.

Same inputs and same group/parameter layout as the original, but with two
deliberate changes to the way the fiber-stress (σ_fib) histograms are
built, addressing both the (k1,k2)-ridge tail problem AND the comb-effect
that comes from histogramming only one median per specimen.

CHANGE 1 — main atlas uses KDE on per-specimen medians for σ_fib columns
   For the two σ_fib columns (fiber1_stress, fiber2_stress) we still take ONE
   value per specimen (the per-specimen posterior median of σ_fib), exactly as
   the original script did — that's the right robust statistic. But instead of
   binning those 5–15 values into 50 bins (which produces single-spike bars), we
   draw a kernel-density estimate. Rug ticks at the bottom of each cell mark the
   actual specimen medians so the underlying data stays visible. The raw GOH
   columns, |α|, and the splay angle are left as histograms — they're well-
   populated and well-behaved already.

CHANGE 2 — separate detail figure uses TRIMMED-POOL σ_fib draws
   For a focused σ_fib figure, we go down to the draw level but trim each
   specimen's σ_fib distribution to its central 80% (10th–90th percentile)
   BEFORE pooling across specimens. The per-specimen trim removes that
   specimen's own ridge tails; the pooling preserves specimen-to-specimen
   variability. This gives thousands of values per cell — a smooth histogram —
   without the zero pile-up that the unfiltered draw-level approach produced.
   We do this at three strain levels (default 0.02, 0.05, 0.10) so the
   identifiability of σ_fib at each strain is visible.

Outputs in --fig_dir (default 'figures_atlas_kde'):
   posterior_atlas_kde_derived.png     — main atlas (raw + KDE for σ_fib)
   sigma_fib_trimmed_pool.png          — focused σ_fib detail at 3 strains
   posterior_summary_kde.csv           — summary numbers (same shape as before)

Usage:
   python CM_atlas_with_derived.py
   python CM_atlas_with_derived.py --post_dir posteriors_v3_d \\
                                   --fig_dir  figures_atlas_kde \\
                                   --E_eval   0.10 \\
                                   --E_strains 0.02 0.05 0.10 \\
                                   --trim_q   0.10
"""
import argparse, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
matplotlib.rc('font', family='Arial', size=9)

# ---- CLI ----
parser = argparse.ArgumentParser()
parser.add_argument('--post_dir', type=str, default='posteriors_local')
parser.add_argument('--fig_dir',  type=str, default='figures_atlas_kde_local',
                    help='Output dir for the new figures. Kept separate from '
                         'the original figures_atlas_derived/ folder.')
parser.add_argument('--E_eval',   type=float, default=0.10,
                    help='Fiber strain at which to evaluate σ_fib for the main '
                         'atlas. Default 0.10.')
parser.add_argument('--E_strains', type=float, nargs='+',
                    default=[0.02, 0.05, 0.10],
                    help='Strains for the trimmed-pool detail figure.')
parser.add_argument('--trim_q', type=float, default=0.10,
                    help='Per-specimen trimming fraction for the detail figure: '
                         'each specimen keeps draws in [trim_q, 1-trim_q]. '
                         'Default 0.10 → middle 80%% kept.')
args = parser.parse_args()

POST_DIR  = Path(args.post_dir)
FIG_DIR   = Path(args.fig_dir); FIG_DIR.mkdir(exist_ok=True)
E_eval    = args.E_eval
E_STRAINS = list(args.E_strains)
TRIM_Q    = float(args.trim_q)

# ---- Constants ----
RAW_PARAMS = ['mu', 'k1', 'k2', 'kappa', 'alpha', 'k1_2', 'k2_2', 'kappa2', 'alpha2']
RAW_BOUNDS = {'mu':(0,0.04),'k1':(0,1.0),'k2':(0,1000.0),'kappa':(0,0.33),
              'alpha':(-3.2,3.2),'k1_2':(0,1.0),'k2_2':(0,1000.0),
              'kappa2':(0,0.33),'alpha2':(-3.2,3.2)}

DERIVED_LABELS = [f'σ_fib1(E={E_eval})',
                  f'σ_fib2(E={E_eval})',
                  '|α|',
                  '|α−α₂|/2']
DERIVED_KEYS   = ['fiber1_stress', 'fiber2_stress', 'abs_alpha', 'splay_half']
DERIVED_BOUNDS = {
    'fiber1_stress': (0, None),   # data-driven upper bound filled below
    'fiber2_stress': (0, None),
    'abs_alpha':     (0, np.pi),
    'splay_half':    (0, np.pi/2),
}

ALL_COLS    = RAW_PARAMS + DERIVED_KEYS
ALL_LABELS  = list(RAW_PARAMS) + DERIVED_LABELS
DAY_COLORS  = {3: '#4C9BE8', 7: '#9B8DE5', 14: '#6BCF9B'}

# ---- Find groups ----
npz_files = sorted(POST_DIR.glob('post_*.npz'))
if not npz_files:
    raise SystemExit(f'No post_*.npz in {POST_DIR}')
GROUPS_FIT = [f.stem.replace('post_', '') for f in npz_files]
print(f'Found groups: {GROUPS_FIT}')


# ---------------------------------------------------------------------------
# Per-(chain, specimen) chain-mixing filter — MATCHES make_plots.py EXACTLY.
# A chain c is kept for specimen s iff its within-chain std of μ exceeds the
# threshold for that specific specimen. (Same threshold = 0.001, same logic.)
# ---------------------------------------------------------------------------
STUCK_MU_STD_THRESHOLD = 0.001        # matches make_plots.py


def _per_chain_spec_mask(d):
    """Return (n_chains, n_specs) bool mask.
    mask[c, s] = True if chain c mixed for specimen s.
    None if by-chain data unavailable in the NPZ."""
    key = 'mu_by_chain'
    if key not in d.files:
        return None
    arr = np.asarray(d[key])               # (n_chains, n_per_chain, n_specs)
    chain_stds = arr.std(axis=1)           # (n_chains, n_specs)
    return chain_stds > STUCK_MU_STD_THRESHOLD


def _stacked_good_chain_specs(d, key):
    """Flat samples for one parameter, taking only (chain, spec) combinations
    that passed the per-(chain, spec) mask. Identical structure to
    make_plots.py's `filtered_param_for_group`: loop specs × chains, keep
    bc[c, :, s] if mask_cs[c, s]; fall back to the unfiltered flat array if
    NOTHING passes (very rare)."""
    mask_cs = _per_chain_spec_mask(d)
    bc_key = f'{key}_by_chain'
    if mask_cs is None or bc_key not in d.files:
        return np.asarray(d[key]).ravel()
    bc = np.asarray(d[bc_key])             # (n_chains, n_per_chain, n_specs)
    out = []
    for s in range(bc.shape[2]):
        for c in range(bc.shape[0]):
            if mask_cs[c, s]:
                out.append(bc[c, :, s])
    if not out:
        return np.asarray(d[key]).ravel()
    return np.concatenate(out)


def _per_spec_median(d, key, mask_cs):
    """One value per specimen: median over the draws of chains that mixed for
    that specimen. `mask_cs` has shape (n_chains, n_specs).
    If no chains mixed for a specimen, fall back to the median over all chains
    for that specimen (rare, but avoids NaN propagation)."""
    bc_key = f'{key}_by_chain'
    if mask_cs is None or bc_key not in d.files:
        arr = np.asarray(d[key])
        if arr.ndim == 2:
            return np.median(arr, axis=0)
        return np.array([np.median(arr.ravel())])
    bc = np.asarray(d[bc_key])             # (n_chains, n_per_chain, n_specs)
    n_specs = bc.shape[2]
    medians = np.empty(n_specs)
    for s in range(n_specs):
        kept_c = np.where(mask_cs[:, s])[0]
        if kept_c.size == 0:
            medians[s] = float(np.median(bc[:, :, s].ravel()))
        else:
            medians[s] = float(np.median(bc[kept_c, :, s].ravel()))
    return medians


# ---------------------------------------------------------------------------
# NEW: per-specimen trimmed-pool σ_fib draws
# ---------------------------------------------------------------------------
def _per_spec_trimmed_sigma_fib(d, k1_key, k2_key, mask_cs, E, trim_q=0.10):
    """For each specimen i:
       1. Take only the chains that mixed for specimen i (per-(chain, spec) mask).
       2. Compute σ_fib(E) = 2·k1·exp(k2·E²)·E for every kept draw.
       3. Trim that specimen's distribution to its [trim_q, 1-trim_q] quantile.
    Then pool the trimmed samples across all specimens.
    """
    k1_bc_key, k2_bc_key = f'{k1_key}_by_chain', f'{k2_key}_by_chain'
    if mask_cs is None or k1_bc_key not in d.files or k2_bc_key not in d.files:
        # Fallback: use flat arrays with shape (n_total, n_specs) if available
        k1 = np.asarray(d[k1_key]); k2 = np.asarray(d[k2_key])
        sig = 2.0 * k1 * np.exp(k2 * E**2) * E
        if sig.ndim == 2:
            out = []
            for s in range(sig.shape[1]):
                col = sig[:, s]
                lo, hi = np.quantile(col, trim_q), np.quantile(col, 1.0 - trim_q)
                out.append(col[(col >= lo) & (col <= hi)])
            return np.concatenate(out) if out else np.array([])
        col = sig.ravel()
        lo, hi = np.quantile(col, trim_q), np.quantile(col, 1.0 - trim_q)
        return col[(col >= lo) & (col <= hi)]

    k1_bc = np.asarray(d[k1_bc_key])          # (n_chains, n_per_chain, n_specs)
    k2_bc = np.asarray(d[k2_bc_key])
    n_chains = k1_bc.shape[0]; n_specs = k1_bc.shape[2]
    out = []
    for s in range(n_specs):
        kept_c = np.where(mask_cs[:, s])[0]
        if kept_c.size == 0:
            kept_c = np.arange(n_chains)         # fallback
        k1_s = k1_bc[kept_c, :, s].ravel()
        k2_s = k2_bc[kept_c, :, s].ravel()
        sig  = 2.0 * k1_s * np.exp(k2_s * E**2) * E
        if sig.size == 0:
            continue
        lo, hi = np.quantile(sig, trim_q), np.quantile(sig, 1.0 - trim_q)
        out.append(sig[(sig >= lo) & (sig <= hi)])
    return np.concatenate(out) if out else np.array([])


# ---------------------------------------------------------------------------
# Load every group once: medians (for atlas) + raw GOH (for histograms)
# ---------------------------------------------------------------------------
def load_group(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    mask_cs = _per_chain_spec_mask(d)
    out = {'_npz': d, '_mask_cs': mask_cs}

    # Raw GOH parameters: per-(chain, spec) filtered flat draws — identical
    # policy and result to make_plots.py's `filtered_param_for_group`.
    for p in RAW_PARAMS:
        out[p] = _stacked_good_chain_specs(d, p)

    # Per-specimen medians of σ_fib at the atlas E_eval
    k1_med   = _per_spec_median(d, 'k1',   mask_cs)
    k2_med   = _per_spec_median(d, 'k2',   mask_cs)
    k1_2_med = _per_spec_median(d, 'k1_2', mask_cs)
    k2_2_med = _per_spec_median(d, 'k2_2', mask_cs)
    out['fiber1_stress'] = 2.0 * k1_med   * np.exp(k2_med   * E_eval**2) * E_eval
    out['fiber2_stress'] = 2.0 * k1_2_med * np.exp(k2_2_med * E_eval**2) * E_eval

    a, a2 = out['alpha'], out['alpha2']
    out['abs_alpha']  = np.mod(np.abs(a), np.pi)
    diff = np.mod(np.abs(a - a2), np.pi)
    out['splay_half'] = np.minimum(diff, np.pi - diff) / 2.0
    return out


group_data = {g: load_group(POST_DIR / f'post_{g}.npz') for g in GROUPS_FIT}

# Upper bound for σ_fib axes (atlas only): same logic as before — 95th
# percentile of per-specimen medians, capped at 5 MPa.
for k in ['fiber1_stress', 'fiber2_stress']:
    pooled = np.concatenate([gd[k] for gd in group_data.values()])
    q95 = float(np.percentile(pooled, 95))
    hi  = min(q95, 5.0)
    DERIVED_BOUNDS[k] = (0.0, hi)
    print(f'Atlas bound for {k}: [0, {hi:.4g}]   (raw 95th pct of medians = {q95:.4g})')


# ---------------------------------------------------------------------------
# FIGURE 1 — main atlas (histograms for raw cols; KDE for σ_fib cols)
# ---------------------------------------------------------------------------
def groups_for(vol=None, day=None):
    out = []
    for g in GROUPS_FIT:
        if day is not None and not g.startswith(f'{day}days'):
            continue
        if vol is not None and not g.endswith(f'{vol}mL'):
            continue
        out.append(g)
    return out

vol_rows = [('30 mL', [30]), ('60 mL', [60]), ('90 mL', [90]),
            ('All Volume', [30, 60, 90])]
n_cols = len(ALL_COLS)
fig, axes = plt.subplots(len(vol_rows), n_cols,
                         figsize=(1.8*n_cols, 2.0*len(vol_rows)))

KDE_KEYS = {'fiber1_stress', 'fiber2_stress'}

for r, (rlabel, vols_in_row) in enumerate(vol_rows):
    for c, key in enumerate(ALL_COLS):
        ax = axes[r, c]
        lo, hi = (RAW_BOUNDS[key] if key in RAW_BOUNDS else DERIVED_BOUNDS[key])
        for day in [3, 7, 14]:
            sub_gs = [g for g in GROUPS_FIT
                      if g.startswith(f'{day}days')
                      and any(g.endswith(f'{v}mL') for v in vols_in_row)]
            if not sub_gs:
                continue
            s = np.concatenate([group_data[g][key] for g in sub_gs])

            if key in KDE_KEYS:
                # KDE on per-specimen medians + rug ticks.
                # KDE needs at least 2 distinct values with nonzero variance.
                vals = s[(s >= lo) & (s <= hi)]
                if vals.size >= 2 and np.std(vals) > 1e-9:
                    bw = 'scott' if vals.size >= 5 else 0.25
                    try:
                        kde = gaussian_kde(vals, bw_method=bw)
                        x = np.linspace(lo, hi, 200)
                        ax.plot(x, kde(x), color=DAY_COLORS[day], lw=1.8,
                                alpha=0.85,
                                label=(f'{day} days' if r == 0 and c == 0 else None))
                        ax.fill_between(x, kde(x), color=DAY_COLORS[day],
                                        alpha=0.18)
                    except Exception as e:
                        # Fall back to a tiny histogram if KDE chokes
                        ax.hist(vals, bins=10, range=(lo, hi), density=True,
                                color=DAY_COLORS[day], alpha=0.45)
                # Rug ticks at each specimen value, drawn on the x-axis
                if vals.size:
                    y0 = 0
                    ax.plot(vals, np.full_like(vals, y0), '|',
                            color=DAY_COLORS[day], ms=8, mew=1.4, alpha=0.7,
                            clip_on=False)
            else:
                # Same histogram as the original atlas
                ax.hist(s, bins=50, range=(lo, hi), density=True,
                        color=DAY_COLORS[day], alpha=0.55,
                        label=(f'{day} days' if r == 0 and c == 0 else None))
        ax.set_xlim(lo, hi); ax.set_yticks([])
        if r == 0: ax.set_title(ALL_LABELS[c], fontsize=10)
        if c == 0: ax.set_ylabel(rlabel, fontsize=11)
        ax.tick_params(axis='x', labelsize=7)
        ax.grid(True, alpha=.25, linestyle=':')
        if c == len(RAW_PARAMS) - 1:
            ax.spines['right'].set_color('darkred')
            ax.spines['right'].set_linewidth(2.0)

handles = [plt.Rectangle((0,0),1,1, color=DAY_COLORS[d], alpha=0.55) for d in [3, 7, 14]]
fig.legend(handles, ['3 days', '7 days', '14 days'],
           loc='lower center', ncol=3, frameon=False, fontsize=10,
           bbox_to_anchor=(0.5, -0.01))
fig.suptitle(f'Posterior atlas — raw GOH params (hist) + derived metrics '
             f'(KDE on per-specimen medians for σ_fib; E={E_eval})',
             y=0.995, fontsize=12)
plt.tight_layout(rect=[0, 0.02, 1, 0.99])
out_path = FIG_DIR / 'posterior_atlas_kde_derived.png'
plt.savefig(out_path, dpi=200, bbox_inches='tight'); plt.close()
print(f'Saved: {out_path}')


# ---------------------------------------------------------------------------
# FIGURE 2 — focused σ_fib detail with trimmed-pool draws at 3 strains
# ---------------------------------------------------------------------------
# Layout: rows = volumes (30 / 60 / 90 / All); cols = 2 fiber families × N strains
fiber_specs = [('k1', 'k2', 'σ_fib1'), ('k1_2', 'k2_2', 'σ_fib2')]
n_strain    = len(E_STRAINS)
n_det_cols  = len(fiber_specs) * n_strain

fig2, ax2 = plt.subplots(len(vol_rows), n_det_cols,
                         figsize=(2.2*n_det_cols, 2.0*len(vol_rows)),
                         squeeze=False)

# First pass: compute per-(fiber, strain) global x-bound from pooled trimmed
# draws so each column shares a sensible axis.
column_bounds = {}
for fi, (k1k, k2k, fname) in enumerate(fiber_specs):
    for si, E in enumerate(E_STRAINS):
        col_idx = fi * n_strain + si
        all_vals = []
        for g in GROUPS_FIT:
            d = group_data[g]['_npz']; mask_cs = group_data[g]['_mask_cs']
            vals = _per_spec_trimmed_sigma_fib(d, k1k, k2k, mask_cs, E,
                                                trim_q=TRIM_Q)
            if vals.size:
                all_vals.append(vals)
        if all_vals:
            pooled = np.concatenate(all_vals)
            hi = float(min(np.percentile(pooled, 99), 8.0))
            column_bounds[col_idx] = (0.0, hi)
        else:
            column_bounds[col_idx] = (0.0, 1.0)

for r, (rlabel, vols_in_row) in enumerate(vol_rows):
    for fi, (k1k, k2k, fname) in enumerate(fiber_specs):
        for si, E in enumerate(E_STRAINS):
            col_idx = fi * n_strain + si
            ax = ax2[r, col_idx]
            lo, hi = column_bounds[col_idx]
            for day in [3, 7, 14]:
                sub_gs = [g for g in GROUPS_FIT
                          if g.startswith(f'{day}days')
                          and any(g.endswith(f'{v}mL') for v in vols_in_row)]
                if not sub_gs:
                    continue
                pieces = []
                for g in sub_gs:
                    d = group_data[g]['_npz']; mask_cs = group_data[g]['_mask_cs']
                    vals = _per_spec_trimmed_sigma_fib(d, k1k, k2k, mask_cs, E,
                                                       trim_q=TRIM_Q)
                    if vals.size:
                        pieces.append(vals)
                if not pieces:
                    continue
                pooled = np.concatenate(pieces)
                ax.hist(pooled, bins=60, range=(lo, hi), density=True,
                        color=DAY_COLORS[day], alpha=0.55,
                        label=(f'{day} days' if r == 0 and col_idx == 0 else None))
            ax.set_xlim(lo, hi); ax.set_yticks([])
            if r == 0:
                ax.set_title(f'{fname}(E={E})', fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(rlabel, fontsize=11)
            ax.tick_params(axis='x', labelsize=7)
            ax.grid(True, alpha=.25, linestyle=':')

handles = [plt.Rectangle((0,0),1,1, color=DAY_COLORS[d], alpha=0.55) for d in [3, 7, 14]]
fig2.legend(handles, ['3 days', '7 days', '14 days'],
            loc='lower center', ncol=3, frameon=False, fontsize=10,
            bbox_to_anchor=(0.5, -0.01))
fig2.suptitle(f'σ_fib detail — per-specimen trimmed (middle '
              f'{int(100*(1-2*TRIM_Q))}%) pooled posterior draws',
              y=0.995, fontsize=12)
plt.tight_layout(rect=[0, 0.02, 1, 0.99])
out_path2 = FIG_DIR / 'sigma_fib_trimmed_pool.png'
plt.savefig(out_path2, dpi=200, bbox_inches='tight'); plt.close()
print(f'Saved: {out_path2}')


# ---------------------------------------------------------------------------
# Summary CSV (same as before, but in the new fig_dir)
# ---------------------------------------------------------------------------
rows = []
for vol_lbl, vols_in_row in [('30',[30]),('60',[60]),('90',[90]),('All',[30,60,90])]:
    for day in [3, 7, 14]:
        sub_gs = [g for g in GROUPS_FIT
                  if g.startswith(f'{day}days')
                  and any(g.endswith(f'{v}mL') for v in vols_in_row)]
        if not sub_gs: continue
        for key in ALL_COLS:
            s = np.concatenate([group_data[g][key] for g in sub_gs])
            rows.append({'volume': vol_lbl, 'day': day, 'param': key,
                         'median': float(np.median(s)),
                         'q025': float(np.quantile(s, 0.025)),
                         'q975': float(np.quantile(s, 0.975))})
df = pd.DataFrame(rows)
csv_out = FIG_DIR / 'posterior_summary_kde.csv'
df.to_csv(csv_out, index=False)
print(f'Saved: {csv_out}')
print('\nDone.')
