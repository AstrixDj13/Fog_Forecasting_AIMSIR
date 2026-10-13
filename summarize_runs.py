"""
summarize_runs.py
=================
Aggregates the skill reports of several FogNet runs (e.g. one per random seed)
into mean, standard deviation, minimum and maximum per split and score.

Usage:
  python summarize_runs.py --runs base_case_output/Run_<timestamp>/seed_* --out base_case_output/Run_<timestamp>/seed_summary.csv

Without arguments it summarises the seed runs of the newest Run_* folder.
"""
import argparse
import glob
import os

import pandas as pd

SPLITS = ['training', 'validation', 'testing']
SCORES = ['HSS', 'PSS', 'POD', 'FAR', 'CSI', 'Hit', 'Miss', 'FA']


def read_report(path):
    """Parse a '<Label>: <value>' report written by cnn_evaluate.write_metrics_report."""
    values = {}
    with open(path) as fh:
        for line in fh:
            label, _, value = line.partition(':')
            value = value.split('(')[0].strip()
            try:
                values[label.strip()] = float(value)
            except ValueError:
                pass
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    latest = (sorted(glob.glob("base_case_output/Run_*")) or ["base_case_output"])[-1]
    parser.add_argument("--runs", nargs="+", default=sorted(glob.glob(os.path.join(latest, "seed_*"))),
                        help="Run folders containing *_<split>_report.txt files [default: seeds of the newest Run_* folder]")
    parser.add_argument("--name", default="BaseCase_S3", help="Model name used in the report file names")
    parser.add_argument("--out", default=os.path.join(latest, "seed_summary.csv"))
    args = parser.parse_args()

    rows = []
    for run in args.runs:
        for split in SPLITS:
            path = os.path.join(run, f"{args.name}_{split}_report.txt")
            if not os.path.exists(path):
                print(f"Skipping {run}: {os.path.basename(path)} not found")
                break
            rows.append({'run': os.path.basename(os.path.normpath(run)), 'split': split, **read_report(path)})
    if not rows:
        raise SystemExit("No reports found.")

    df = pd.DataFrame(rows)
    n_runs = df['run'].nunique()
    stats = df.groupby('split')[['Threshold'] + SCORES].agg(['mean', 'std', 'min', 'max']).reindex(SPLITS)

    print(f"\nFogNet skill over {n_runs} runs ({', '.join(sorted(df['run'].unique()))})")
    print(f"Threshold per run (chosen on training data): "
          f"{', '.join(f'{t:.3f}' for t in df[df.split == 'training']['Threshold'])}\n")
    print(f"{'':<11}" + "".join(f"{s:>20}" for s in ['HSS', 'PSS', 'POD', 'FAR']))
    for split in SPLITS:
        cells = [f"{stats.loc[split, (s, 'mean')]:.3f} +/- {stats.loc[split, (s, 'std')]:.3f}"
                 for s in ['HSS', 'PSS', 'POD', 'FAR']]
        print(f"{split.capitalize():<11}" + "".join(f"{c:>20}" for c in cells))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out.replace('.csv', '_per_run.csv'), index=False)
    stats.to_csv(args.out)
    print(f"\nSaved {args.out} and {args.out.replace('.csv', '_per_run.csv')}")

    # Pooled and per-station scores under both threshold rules (train.py's station_scores.csv), over runs
    frames = [pd.read_csv(os.path.join(run, "station_scores.csv")).assign(run=os.path.basename(os.path.normpath(run)))
              for run in args.runs if os.path.exists(os.path.join(run, "station_scores.csv"))]
    if frames:
        st = pd.concat(frames, ignore_index=True)
        if 'thresholds' not in st:                       # runs from before per-station thresholds
            st['thresholds'] = 'global'
        cols = [c for c in ['HSS', 'PSS', 'POD', 'FAR', 'CSI', 'fog', 'samples'] if c in st]
        agg = st.groupby(['thresholds', 'split', 'station'])[cols].agg(['mean', 'std'])
        agg.columns = [f"{c}_{a}" for c, a in agg.columns]
        agg['runs'] = st.groupby(['thresholds', 'split', 'station'])['run'].nunique()
        agg = agg.reset_index()
        print(f"\nPooled ('all') and per station over {st['run'].nunique()} runs (HSS mean +/- std)")
        for mode in ['global', 'per_station']:
            for split in ['validation', 'testing']:
                sub = agg[(agg.thresholds == mode) & (agg.split == split)]
                if sub.empty:
                    continue
                cells = [f"{r.station} {r.HSS_mean:.3f} +/- {r.HSS_std:.3f} ({int(r.fog_mean)} fog)" for r in sub.itertuples()]
                print(f"  {mode:<12}{split.capitalize():<11}" + "   ".join(cells))
        out = args.out.replace('.csv', '_stations.csv')
        agg.to_csv(out, index=False)
        print(f"Saved {out}")

if __name__ == "__main__":
    main()
