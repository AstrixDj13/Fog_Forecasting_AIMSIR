"""
lead_summary.py
===============
Collects the results of a lead-time sweep (one lead_<L>h/ folder per lead time,
each with the seed runs, seed summaries and reference forecasts) into one table
and a skill-versus-lead-time figure.

Usage:
  python lead_summary.py --sweep_dir base_case_output/Run_<timestamp>
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SCORES = ['HSS', 'PSS', 'POD', 'FAR']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep_dir", required=True)
    args = parser.parse_args()

    rows = []
    for lead_dir in glob.glob(os.path.join(args.sweep_dir, "lead_*h")):
        lead = int(re.search(r"lead_(\d+)h", lead_dir).group(1))
        per_run = os.path.join(lead_dir, "seed_summary_per_run.csv")
        if os.path.exists(per_run):
            d = pd.read_csv(per_run)
            for split, g in d.groupby('split'):
                rows.append({'lead': lead, 'method': 'FogNet', 'split': split, 'station': 'all', 'runs': len(g),
                             **{f"{s}_mean": g[s].mean() for s in SCORES}, **{f"{s}_std": g[s].std() for s in SCORES}})
        stations = os.path.join(lead_dir, "seed_summary_stations.csv")
        if os.path.exists(stations):
            st = pd.read_csv(stations, header=[0, 1], index_col=[0, 1])
            for (split, station), r in st.iterrows():
                rows.append({'lead': lead, 'method': 'FogNet', 'split': split, 'station': station,
                             **{f"{s}_mean": r[(s, 'mean')] for s in SCORES}, **{f"{s}_std": r[(s, 'std')] for s in SCORES}})
        ref = os.path.join(lead_dir, "reference_baselines.csv")
        if os.path.exists(ref):
            for _, r in pd.read_csv(ref).iterrows():
                rows.append({'lead': lead, 'method': r['method'], 'split': r['split'], 'station': r['station'],
                             **{f"{s}_mean": r[s] for s in SCORES}})
    if not rows:
        raise SystemExit(f"No lead_*h results found in {args.sweep_dir}")

    df = pd.DataFrame(rows).sort_values(['station', 'split', 'method', 'lead'])
    out_csv = os.path.join(args.sweep_dir, "lead_summary.csv")
    df.to_csv(out_csv, index=False)

    pooled = df[df.station == 'all']
    print("\nHSS by lead time (pooled over stations; FogNet mean +/- std over seeds)\n")
    methods = ['FogNet', 'Logistic regression', 'Persistence', 'Climatology']
    leads = sorted(pooled['lead'].unique())
    for split in ['validation', 'testing']:
        print(f"{split.capitalize()}:")
        print(f"  {'Method':<21}" + "".join(f"{f'{l} h':>18}" for l in leads))
        for m in methods:
            cells = []
            for l in leads:
                r = pooled[(pooled.method == m) & (pooled.split == split) & (pooled.lead == l)]
                if r.empty:
                    cells.append("-")
                elif m == 'FogNet':
                    cells.append(f"{r.HSS_mean.iloc[0]:.3f} +/- {r.HSS_std.iloc[0]:.3f}")
                else:
                    cells.append(f"{r.HSS_mean.iloc[0]:.3f}")
            print(f"  {m:<21}" + "".join(f"{c:>18}" for c in cells))
        print()

    # Figure: HSS against lead time, validation and test
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    style = {'FogNet': ('#2a6fb0', 'o', '-'), 'Logistic regression': ('#e08a2c', 's', '--'),
             'Persistence': ('#3c9a5f', '^', ':')}
    for ax, split, title in [(axes[0], 'validation', 'Validation'), (axes[1], 'testing', 'Test')]:
        for m, (c, mk, ls) in style.items():
            r = pooled[(pooled.method == m) & (pooled.split == split)].sort_values('lead')
            if r.empty:
                continue
            if m == 'FogNet':
                ax.errorbar(r['lead'], r['HSS_mean'], yerr=r['HSS_std'], color=c, marker=mk, ls=ls, capsize=3, label=m)
            else:
                ax.plot(r['lead'], r['HSS_mean'], color=c, marker=mk, ls=ls, label=m)
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xticks(leads)
        ax.set_xlabel("Lead time (h)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Heidke skill score")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out_png = os.path.join(args.sweep_dir, "hss_vs_lead.png")
    fig.savefig(out_png, dpi=200)
    print(f"Saved {out_csv} and {out_png}")


if __name__ == "__main__":
    main()
