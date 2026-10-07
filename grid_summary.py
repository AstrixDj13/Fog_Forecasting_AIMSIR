"""
grid_summary.py
===============
Ranks the runs of a hyperparameter grid search by their best validation loss,
the selection criterion of Kamangir et al. (2021), Section 2.4.6, and writes the
winning setting to a file for the second stage.

Usage:
  python grid_summary.py --runs base_case_output/Grid_<timestamp>/stage1/* \
                         --out base_case_output/Grid_<timestamp>/grid_summary.csv \
                         --best_out base_case_output/Grid_<timestamp>/best_config.txt
"""
import argparse
import json
import os

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="Run folders containing run_summary.json")
    parser.add_argument("--out", required=True, help="CSV with one row per setting")
    parser.add_argument("--best_out", required=True,
                        help="Text file receiving '<weight_penalty> <dropout> <learning_rate>' of the best setting")
    args = parser.parse_args()

    rows = []
    for run in args.runs:
        path = os.path.join(run, "run_summary.json")
        if not os.path.exists(path):
            print(f"Skipping {run}: no run_summary.json (run failed or unfinished)")
            continue
        with open(path) as fh:
            r = json.load(fh)
        rows.append({
            'run': os.path.basename(os.path.normpath(run)),
            'weight_penalty': r['weight_penalty'], 'dropout': r['dropout'], 'learning_rate': r['learning_rate'],
            'best_val_loss': r['best_val_loss'], 'best_epoch': r['best_epoch'], 'epochs_run': r['epochs_run'],
            **{f"{split}_HSS": r['scores'][split]['HSS'] for split in ('training', 'validation', 'testing')},
        })
    if not rows:
        raise SystemExit("No finished runs found.")

    df = pd.DataFrame(rows).sort_values('best_val_loss').reset_index(drop=True)
    print("\nGrid search, ranked by best validation loss (paper Section 2.4.6)\n")
    print(f"{'L2':>9}{'dropout':>9}{'lr':>9}{'val loss':>10}{'epoch':>7}{'HSS train':>11}{'HSS val':>9}{'HSS test':>10}")
    for _, r in df.iterrows():
        print(f"{r.weight_penalty:>9g}{r.dropout:>9g}{r.learning_rate:>9g}{r.best_val_loss:>10.4f}"
              f"{int(r.best_epoch):>4}/{int(r.epochs_run):<2}{r.training_HSS:>11.3f}{r.validation_HSS:>9.3f}{r.testing_HSS:>10.3f}")

    best = df.iloc[0]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    with open(args.best_out, 'w') as fh:
        fh.write(f"{best.weight_penalty:g} {best.dropout:g} {best.learning_rate:g}\n")
    print(f"\nBest setting: L2 {best.weight_penalty:g}, dropout {best.dropout:g}, learning rate {best.learning_rate:g} "
          f"(validation loss {best.best_val_loss:.4f})")
    print(f"Saved {args.out} and {args.best_out}")


if __name__ == "__main__":
    main()
