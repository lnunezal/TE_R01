"""
run_local.py — Local driver for Path D (no SLURM, runs on a laptop).

Loops over the 8 day×volume groups, running each through fit_one_group.py
sequentially. Then chains the same post-processing scripts the cluster runs
(make_plots.py, CM_atlas_with_derived.py, CM_corner_plot.py).

The SCIENCE is identical to the cluster run:
  - Same Path D priors (mu, k1, k1_2 narrowed; everything else Path B)
  - Same NUTS sampler settings (3000 warmup, 2000 samples, target accept 0.95)
  - Same per-(chain, spec) stuck-chain filter
  - Same input file (inputs/curves_long_advisor.csv)

What's different from the cluster:
  - 4 chains per group instead of 16 (a typical laptop has 4–8 cores).
    Posterior shapes will match the cluster within a few percent; histograms
    will look slightly noisier in the tails because there are 4x fewer total
    samples.
  - Groups run sequentially (one after another) instead of in parallel SLURM
    array tasks. Expect ~30–90 min per group on a modern laptop.
  - No queueing; just `python run_local.py` and wait.

Examples:
  python run_local.py                          # all 8 groups, full pipeline
  python run_local.py --groups 6               # only 14days_60mL (group index 6)
  python run_local.py --groups 0 6 7           # 3days_60mL + 14days_60mL + 14days_90mL
  python run_local.py --skip_fits              # skip MCMC, just regenerate figures
                                               # (useful if you already ran the fits)
  python run_local.py --num_chains 8           # use 8 chains if your laptop has 8 cores
"""
import argparse, os, subprocess, sys, time

GROUPS = [
    ('3days_60mL',  3, 60), ('3days_90mL',  3, 90),
    ('7days_30mL',  7, 30), ('7days_60mL',  7, 60), ('7days_90mL',  7, 90),
    ('14days_30mL', 14, 30),('14days_60mL', 14, 60),('14days_90mL', 14, 90),
]

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--groups', nargs='+', type=int,
                    default=list(range(len(GROUPS))),
                    help='Group indices (0..7) to run. Default: all 8.')
parser.add_argument('--num_chains',  type=int, default=4,
                    help='Number of MCMC chains per group. Default 4 (laptop-friendly).')
parser.add_argument('--num_warmup',  type=int, default=3000)
parser.add_argument('--num_samples', type=int, default=2000)
parser.add_argument('--target_accept', type=float, default=0.95)
parser.add_argument('--csv', type=str, default='inputs/curves_long_advisor.csv')
parser.add_argument('--post_dir', type=str, default='posteriors_local')
parser.add_argument('--fig_dir',  type=str, default='figures_local',
                    help='Output dir for the basic posterior atlas + per-spec fits.')
parser.add_argument('--skip_fits',  action='store_true',
                    help='Skip the MCMC fits — only regenerate figures from existing NPZs.')
parser.add_argument('--skip_plots', action='store_true',
                    help='Skip the post-processing — only run MCMC fits.')
args = parser.parse_args()

# Validate group indices
for i in args.groups:
    if i < 0 or i >= len(GROUPS):
        sys.exit(f'Invalid group index {i}. Valid range: 0..{len(GROUPS)-1}.')

os.makedirs(args.post_dir, exist_ok=True)
os.makedirs(args.fig_dir,  exist_ok=True)

# ---------------------------------------------------------------------------
# Step 1 — MCMC fits, one group at a time
# ---------------------------------------------------------------------------
if not args.skip_fits:
    print(f'\n{"="*70}\nRunning MCMC for {len(args.groups)} group(s): '
          f'{[GROUPS[i][0] for i in args.groups]}\n'
          f'  num_chains    = {args.num_chains}\n'
          f'  num_warmup    = {args.num_warmup}\n'
          f'  num_samples   = {args.num_samples}\n'
          f'  target_accept = {args.target_accept}\n'
          f'  csv           = {args.csv}\n'
          f'  out_dir       = {args.post_dir}\n'
          f'{"="*70}', flush=True)

    t_total = time.time()
    for i in args.groups:
        label, T, V = GROUPS[i]
        print(f'\n--- [{label}] starting MCMC fit ---', flush=True)
        t0 = time.time()
        result = subprocess.run([
            sys.executable, 'fit_one_group.py',
            '--group_index',   str(i),
            '--csv',           args.csv,
            '--out_dir',       args.post_dir,
            '--num_warmup',    str(args.num_warmup),
            '--num_samples',   str(args.num_samples),
            '--num_chains',    str(args.num_chains),
            '--target_accept', str(args.target_accept),
            '--seed',          str(i),
        ])
        elapsed = (time.time() - t0) / 60
        if result.returncode != 0:
            print(f'[{label}] FAILED after {elapsed:.1f} min '
                  f'(returncode {result.returncode}). Stopping.', flush=True)
            sys.exit(result.returncode)
        print(f'[{label}] done in {elapsed:.1f} min', flush=True)
    print(f'\nAll MCMC fits done in {(time.time()-t_total)/60:.1f} min.', flush=True)
else:
    print('Skipping MCMC fits (per --skip_fits).')

# ---------------------------------------------------------------------------
# Step 2 — Figures from the NPZs
# ---------------------------------------------------------------------------
if args.skip_plots:
    print('Skipping figures (per --skip_plots). Done.')
    sys.exit(0)

print(f'\n{"="*70}\nGenerating figures from {args.post_dir}/\n{"="*70}', flush=True)

def _run(args_list, label):
    print(f'\n--- {label} ---', flush=True)
    t0 = time.time()
    r = subprocess.run(args_list)
    if r.returncode != 0:
        print(f'{label}: FAILED (returncode {r.returncode}).', flush=True)
    else:
        print(f'{label}: done in {(time.time()-t0):.1f} s', flush=True)

# Basic posterior atlas + per-specimen fits-vs-data + diagnostic chains
_run([sys.executable, 'make_plots.py',
      '--post_dir', args.post_dir,
      '--fig_dir',  args.fig_dir],
     'make_plots.py (posterior atlas + fits + diagnostics)')

# σ_fib KDE atlas + trimmed-pool detail
_run([sys.executable, 'CM_atlas_with_derived.py',
      '--post_dir', args.post_dir,
      '--fig_dir',  'figures_atlas_kde_local'],
     'CM_atlas_with_derived.py (σ_fib KDE atlas)')

# Corner plots
_run([sys.executable, 'CM_corner_plot.py',
      '--post_dir', args.post_dir,
      '--fig_dir',  'figures_corner_local'],
     'CM_corner_plot.py (corner plots)')

print(f'\n{"="*70}\nAll done.\n'
      f'  Posteriors:        {args.post_dir}/\n'
      f'  Basic atlas:       {args.fig_dir}/\n'
      f'  σ_fib KDE atlas:   figures_atlas_kde_local/\n'
      f'  Corner plots:      figures_corner_local/\n'
      f'{"="*70}')
