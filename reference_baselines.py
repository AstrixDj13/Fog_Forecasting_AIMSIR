"""
reference_baselines.py
======================
Simple reference forecasts for the FogNet benchmark, scored exactly like FogNet:
same years, same samples, probability threshold chosen for maximum HSS on the
training years and applied unchanged to validation and test (paper Section 3.1).

  Climatology          constant probability (the training fog rate): no skill, HSS = 0
  Persistence          fog at the input time t  ->  fog at t + lead (same time of day for 24 h)
  Logistic regression  FogNet's input predictors (all groups and input times) at the
                       grid point nearest Cork, standardised on the training years

If FogNet does not beat these, the limit is the information in the inputs, not the network.

Usage:
  python reference_baselines.py --train_years 2011,...  --val_years 2018,2020 --test_years 2022
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
import cnn_evaluate                                  # noqa: E402
from fognet_data import cube_files, load_cube  # noqa: E402

# 32 x 32 domain grid, as in prepare_base_case_data.get_interpolation_indices
GRID_LATS = np.linspace(53.52, 50.12, 32)
GRID_LONS = np.linspace(-11.29, -5.69, 32)
CORK = (51.8413, -8.4911)


def load_targets(target_dir, years, lead):
    return [pd.read_csv(os.path.join(target_dir, f"target{y}_{lead}.csv"), dtype={'InputDate': str, 'Date': str})
            for y in years]


def as_probs(p_nonfog):
    """(N, 2) array [P(fog), P(non-fog)], the layout used by cnn_evaluate."""
    p_nonfog = np.asarray(p_nonfog, dtype=float)
    return np.c_[1.0 - p_nonfog, p_nonfog]


def point_features(cube_dir, years, lead, row, col):
    """All predictors of every group at one grid point: (samples, features)."""
    per_group = []
    for files in cube_files(cube_dir, years, lead):
        per_group.append(np.concatenate([np.asarray(load_cube(f)[:, row, col, :]) for f in files]))
    return np.concatenate(per_group, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--lead_hours", type=int, default=24)
    parser.add_argument("--train_years", default="2011,2012,2013,2014,2015,2016,2017,2019,2021")
    parser.add_argument("--val_years", default="2018,2020")
    parser.add_argument("--test_years", default="2022")
    parser.add_argument("--out", default="base_case_output/reference_baselines.csv")
    args = parser.parse_args()

    lead = args.lead_hours
    target_dir = os.path.join(args.data_dir, f"{lead}HOURS", "TARGET")
    cube_dir = os.path.join(args.data_dir, f"{lead}HOURS", "INPUT")
    splits = {name: years.split(",") for name, years in
              [('training', args.train_years), ('validation', args.val_years), ('testing', args.test_years)]}

    targets = {s: pd.concat(load_targets(target_dir, y, lead), ignore_index=True) for s, y in splits.items()}
    labels = {s: targets[s]['VIS_Cat'].values.astype(int) for s in splits}

    # Observed fog state at every label time in the archive, for persistence
    observed = {}
    for path in glob.glob(os.path.join(target_dir, f"target*_{lead}.csv")):
        t = pd.read_csv(path, dtype={'Date': str})
        observed.update(zip(t['Date'], t['VIS_Cat'].astype(int)))

    rows = []

    def record(method, scores_by_split, threshold, note=""):
        for split, scores in scores_by_split.items():
            rows.append({'method': method, 'split': split, 'threshold': threshold, 'note': note,
                         **dict(zip(cnn_evaluate.REPORT_LABELS, scores))})

    # Climatology: constant forecast of the training fog rate
    fog_rate = float(np.mean(labels['training'] == 0))
    probs = {s: as_probs(np.full(len(labels[s]), 1.0 - fog_rate)) for s in splits}
    thr, scores = cnn_evaluate.evaluate_with_training_threshold(
        *[(labels[s], probs[s]) for s in ('training', 'validation', 'testing')])
    record('Climatology', dict(zip(splits, scores)), thr, f"constant P(fog) = {fog_rate:.3f}")

    # Persistence: label at input time t (samples without an observation at t are skipped)
    pers_scores = {}
    for s in splits:
        obs_now = targets[s]['InputDate'].map(observed)
        keep = obs_now.notna().values
        pers_scores[s] = cnn_evaluate.test_eval(labels[s][keep], as_probs(obs_now[keep].values), 0.5)
        print(f"Persistence {s}: observation at input time available for {keep.sum()}/{len(keep)} samples")
    record('Persistence', pers_scores, 0.5, "fog at t -> fog at t + lead")

    # Logistic regression on the predictors at the grid point nearest Cork
    row = int(np.argmin(np.abs(GRID_LATS - CORK[0])))
    col = int(np.argmin(np.abs(GRID_LONS - CORK[1])))
    print(f"Logistic regression: grid point ({GRID_LATS[row]:.2f}N, {GRID_LONS[col]:.2f}E) nearest Cork")
    X = {s: point_features(cube_dir, y, lead, row, col) for s, y in splits.items()}
    for s in splits:
        if len(X[s]) != len(labels[s]):
            raise ValueError(f"{s}: {len(X[s])} input samples but {len(labels[s])} labels")
    mean, std = X['training'].mean(axis=0), X['training'].std(axis=0)
    std[std < 1e-12] = 1.0
    model = LogisticRegression(max_iter=5000)
    model.fit((X['training'] - mean) / std, labels['training'])
    # predict_proba columns follow model.classes_ = [0 (fog), 1 (non-fog)]
    probs = {s: model.predict_proba((X[s] - mean) / std) for s in splits}
    thr, scores = cnn_evaluate.evaluate_with_training_threshold(
        *[(labels[s], probs[s]) for s in ('training', 'validation', 'testing')])
    record('Logistic regression', dict(zip(splits, scores)), thr, f"{X['training'].shape[1]} predictors at Cork")

    df = pd.DataFrame(rows)
    print(f"\nReference forecasts ({lead} h lead, threshold chosen on training data)\n")
    print(f"{'Method':<21}{'Split':<12}{'HSS':>8}{'PSS':>8}{'POD':>8}{'FAR':>8}")
    for _, r in df.iterrows():
        print(f"{r['method']:<21}{r['split']:<12}{r['HSS']:>8.3f}{r['PSS']:>8.3f}{r['POD']:>8.3f}{r['FAR']:>8.3f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
