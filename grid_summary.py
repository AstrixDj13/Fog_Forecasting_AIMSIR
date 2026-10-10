"""
grid_summary.py
===============
Summarises a hyperparameter grid search. Runs of the same setting (several seeds)
are averaged; settings are ranked by mean best validation loss, the selection
criterion of Kamangir et al. (2021), Section 2.4.6, with validation HSS reported
alongside. Only settings within the paper's Table 2 ranges can be selected; others
(e.g. no regularisation) are reported as diagnostics.

Usage:
  python grid_summary.py --runs base_case_output/Grid_<timestamp>/stage1/* \\
                         --out base_case_output/Grid_<timestamp>/grid_summary.csv \\
                         --best_out base_case_output/Grid_<timestamp>/best_config.txt
"""
import argparse
import json
import os

import pandas as pd

# Paper Table 2 ranges
PAPER_RANGES = {'learning_rate': (0.0009, 0.01), 'dropout': (0.2, 0.6), 'weight_penalty': (0.00001, 0.01)}


def in_paper_ranges(r):
    return all(lo - 1e-12 <= r[k] <= hi + 1e-12 for k, (lo, hi) in PAPER_RANGES.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="Run folders containing run_summary.json")
    parser.add_argument("--out", required=True, help="CSV with one row per setting (and *_per_run.csv)")
    parser.add_argument("--best_out", required=True,
                        help="Text file receiving '<weight_penalty> <dropout> <learning_rate>' of the selected setting")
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
            'run': os.path.basename(os.path.normpath(run)), 'seed': r['seed'],
            'weight_penalty': r['weight_penalty'], 'dropout': r['dropout'], 'learning_rate': r['learning_rate'],
            'best_val_loss': r['best_val_loss'], 'best_epoch': r['best_epoch'], 'epochs_run': r['epochs_run'],
            **{f"{split}_HSS": r['scores'][split]['HSS'] for split in ('training', 'validation', 'testing')},
        })
    if not rows:
        raise SystemExit("No finished runs found.")

    per_run = pd.DataFrame(rows)
    keys = ['weight_penalty', 'dropout', 'learning_rate']
    agg = per_run.groupby(keys).agg(
        seeds=('seed', 'count'),
        val_loss_mean=('best_val_loss', 'mean'), val_loss_std=('best_val_loss', 'std'),
        val_HSS_mean=('validation_HSS', 'mean'), val_HSS_std=('validation_HSS', 'std'),
        train_HSS_mean=('training_HSS', 'mean'), test_HSS_mean=('testing_HSS', 'mean'),
        best_epoch_mean=('best_epoch', 'mean'),
    ).reset_index()
    agg['in_paper_ranges'] = agg.apply(in_paper_ranges, axis=1)
    agg = agg.sort_values('val_loss_mean').reset_index(drop=True)

    print("\nGrid search, ranked by mean best validation loss (paper Section 2.4.6)\n")
    print(f"{'L2':>9}{'dropout':>9}{'seeds':>7}{'val loss':>18}{'HSS val':>17}{'HSS train':>11}{'HSS test':>10}{'epoch':>7}  note")
    for _, r in agg.iterrows():
        note = "" if r.in_paper_ranges else "diagnostic (outside paper ranges)"
        loss = f"{r.val_loss_mean:.4f} +/- {r.val_loss_std:.4f}"
        hss = f"{r.val_HSS_mean:.3f} +/- {r.val_HSS_std:.3f}"
        print(f"{r.weight_penalty:>9g}{r.dropout:>9g}{int(r.seeds):>7}{loss:>18}{hss:>17}"
              f"{r.train_HSS_mean:>11.3f}{r.test_HSS_mean:>10.3f}{r.best_epoch_mean:>7.1f}  {note}")

    selectable = agg[agg.in_paper_ranges]
    if selectable.empty:
        raise SystemExit("No setting within the paper's ranges finished; nothing to select.")
    best = selectable.iloc[0]
    by_hss = selectable.sort_values('val_HSS_mean', ascending=False).iloc[0]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    agg.to_csv(args.out, index=False)
    per_run.to_csv(args.out.replace('.csv', '_per_run.csv'), index=False)
    with open(args.best_out, 'w') as fh:
        fh.write(f"{best.weight_penalty:g} {best.dropout:g} {best.learning_rate:g}\n")
    print(f"\nSelected (lowest mean validation loss within paper ranges): L2 {best.weight_penalty:g}, "
          f"dropout {best.dropout:g}, learning rate {best.learning_rate:g}")
    if (by_hss[keys] != best[keys]).any():
        print(f"Note: the highest mean validation HSS is L2 {by_hss.weight_penalty:g}, dropout {by_hss.dropout:g} "
              f"({by_hss.val_HSS_mean:.3f} vs {best.val_HSS_mean:.3f}); validation loss and HSS disagree.")
    print(f"Saved {args.out}, {args.out.replace('.csv', '_per_run.csv')} and {args.best_out}")


if __name__ == "__main__":
    main()
