"""
reference_baselines.py
======================
Simple reference forecasts for the FogNet benchmark, scored exactly like FogNet:
same station-years, same samples, probability threshold chosen for maximum HSS on
the training samples and applied unchanged to validation and test (paper Section 3.1).

  Climatology          constant probability (the training fog rate): no skill, HSS = 0
  Persistence          fog observed at the input time t -> fog at t + lead
                       (not defined at lead 0, where it would be the label itself)
  Logistic regression  FogNet's input predictors (all groups and input times) at the
                       grid point at the centre of each station patch, standardised on
                       the training samples

Scores are reported pooled over stations and per station.

Usage:
  python reference_baselines.py --lead_hours 24 --stations EICK,EIKN,EIWF \\
      --train_years 2011,... --val_years 2018,2020 --test_years 2022 --out reference_baselines.csv
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
import cnn_evaluate                                                  # noqa: E402
from fognet_data import load_split, load_cube, sample_keys, target_dir  # noqa: E402

SPLITS = ('training', 'validation', 'testing')


def as_probs(p_nonfog):
    """(N, 2) array [P(fog), P(non-fog)], the layout used by cnn_evaluate."""
    p_nonfog = np.asarray(p_nonfog, dtype=float)
    return np.c_[1.0 - p_nonfog, p_nonfog]


def centre_features(files, rows):
    """All predictors of every group at the patch-centre grid point: (samples, features)."""
    per_group = []
    for group_files in files:
        parts = []
        for path, r in zip(group_files, rows):
            cube = load_cube(path)
            row_c, col_c = cube.shape[1] // 2, cube.shape[2] // 2
            parts.append(np.asarray(cube[r][:, row_c, col_c, :]))
        per_group.append(np.concatenate(parts))
    return np.concatenate(per_group, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--lead_hours", type=int, default=24)
    parser.add_argument("--stations", default="EICK")
    parser.add_argument("--train_years", default="2011,2012,2013,2014,2015,2016,2017,2019,2021")
    parser.add_argument("--val_years", default="2018,2020")
    parser.add_argument("--test_years", default="2022")
    parser.add_argument("--out", default="base_case_output/reference_baselines.csv")
    args = parser.parse_args()

    lead = args.lead_hours
    stations = [s.strip().upper() for s in args.stations.split(",") if s.strip()]
    years = {'training': args.train_years.split(","), 'validation': args.val_years.split(","),
             'testing': args.test_years.split(",")}
    data = {s: load_split(args.data_dir, sample_keys(years[s], stations), lead) for s in SPLITS}
    labels = {s: data[s][2]['VIS_Cat'].to_numpy(dtype=int) for s in SPLITS}
    station_of = {s: data[s][2]['Station'].to_numpy() for s in SPLITS}

    rows = []

    def record(method, threshold, scores_by_split, probs_or_none, note):
        """Pooled scores, plus per-station scores at the same threshold."""
        for s in SPLITS:
            rows.append({'method': method, 'split': s, 'station': 'all', 'threshold': threshold, 'note': note,
                         'samples': len(labels[s]), 'fog': int((labels[s] == 0).sum()),
                         **dict(zip(cnn_evaluate.REPORT_LABELS, scores_by_split[s]))})
            if probs_or_none is None:
                continue
            y, p, mask_all = probs_or_none[s]
            for st in stations:
                sel = (station_of[s] == st) & mask_all
                if sel.sum() == 0:
                    continue
                sc = cnn_evaluate.test_eval(y[sel], p[sel], threshold)
                rows.append({'method': method, 'split': s, 'station': st, 'threshold': threshold, 'note': note,
                             'samples': int(sel.sum()), 'fog': int((y[sel] == 0).sum()),
                             **dict(zip(cnn_evaluate.REPORT_LABELS, sc))})

    # Climatology: constant forecast of the training fog rate
    fog_rate = float(np.mean(labels['training'] == 0))
    probs = {s: as_probs(np.full(len(labels[s]), 1.0 - fog_rate)) for s in SPLITS}
    thr, scores = cnn_evaluate.evaluate_with_training_threshold(*[(labels[s], probs[s]) for s in SPLITS])
    record('Climatology', thr, dict(zip(SPLITS, scores)), None, f"constant P(fog) = {fog_rate:.3f}")

    # Persistence: fog observed at the input time (label time of the lead-0 sample at that time)
    if lead > 0:
        observed = {}
        for path in glob.glob(os.path.join(target_dir(args.data_dir, lead), f"target*_{lead}.csv")):
            t = pd.read_csv(path, dtype={'Date': str, 'Station': str})
            observed.update(zip(zip(t['Station'], t['Date']), t['VIS_Cat'].astype(int)))
        pers, pers_probs = {}, {}
        for s in SPLITS:
            t = data[s][2]
            obs_now = pd.Series([observed.get(k) for k in zip(t['Station'], t['InputDate'])], dtype=float)
            keep = obs_now.notna().to_numpy()
            p = as_probs(np.nan_to_num(obs_now.to_numpy(), nan=1.0))
            pers[s] = cnn_evaluate.test_eval(labels[s][keep], p[keep], 0.5)
            pers_probs[s] = (labels[s], p, keep)
            print(f"Persistence {s}: observation at input time available for {keep.sum()}/{len(keep)} samples")
        record('Persistence', 0.5, pers, pers_probs, "fog at t -> fog at t + lead")
    else:
        print("Persistence: not defined at lead 0 (it would be the label itself); skipped")

    # Logistic regression on the predictors at the patch-centre grid point
    X = {s: centre_features(data[s][0], data[s][1]) for s in SPLITS}
    for s in SPLITS:
        if len(X[s]) != len(labels[s]):
            raise ValueError(f"{s}: {len(X[s])} input samples but {len(labels[s])} labels")
    mean, std = X['training'].mean(axis=0), X['training'].std(axis=0)
    std[std < 1e-12] = 1.0
    model = LogisticRegression(max_iter=5000)
    model.fit((X['training'] - mean) / std, labels['training'])
    # predict_proba columns follow model.classes_ = [0 (fog), 1 (non-fog)]
    probs = {s: model.predict_proba((X[s] - mean) / std) for s in SPLITS}
    thr, scores = cnn_evaluate.evaluate_with_training_threshold(*[(labels[s], probs[s]) for s in SPLITS])
    record('Logistic regression', thr, dict(zip(SPLITS, scores)),
           {s: (labels[s], probs[s], np.ones(len(labels[s]), bool)) for s in SPLITS},
           f"{X['training'].shape[1]} predictors at the patch centre")

    df = pd.DataFrame(rows)
    print(f"\nReference forecasts ({lead} h lead, threshold chosen on training data)\n")
    print(f"{'Method':<21}{'Split':<12}{'Station':<9}{'HSS':>8}{'PSS':>8}{'POD':>8}{'FAR':>8}{'fog':>7}")
    for _, r in df.iterrows():
        print(f"{r['method']:<21}{r['split']:<12}{r['station']:<9}{r['HSS']:>8.3f}{r['PSS']:>8.3f}"
              f"{r['POD']:>8.3f}{r['FAR']:>8.3f}{r['fog']:>7}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
