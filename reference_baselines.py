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

Scores are reported pooled over stations and per station. Logistic regression is scored
with one training threshold for all stations (thresholds = global, as in the paper) and
with one training threshold per station (thresholds = per_station); persistence is a
yes/no forecast and needs no threshold (thresholds = fixed).

Besides the score table (--out), the per-sample predictions and the thresholds are saved
next to it (reference_predictions.csv, reference_thresholds.json) for bootstrap_ci.py.

Usage:
  python reference_baselines.py --lead_hours 24 --stations EICK,EIKN [--label_tag _W3] \\
      --train_years 2011,... --val_years 2018,2020 --test_years 2022 --out reference_baselines.csv
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
import cnn_evaluate                                                  # noqa: E402
from fognet_data import load_split, load_cube, sample_keys, target_dir  # noqa: E402

SPLITS = cnn_evaluate.SPLIT_NAMES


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
    parser.add_argument("--label_tag", default="",
                        help="Label set: '' = fog at the label time, '_W3' = fog within +/-3 h (folder <lead>HOURS<tag>)")
    parser.add_argument("--stations", default="EICK,EIKN")
    parser.add_argument("--train_years", default="2011,2012,2013,2014,2015,2016,2017,2019,2021")
    parser.add_argument("--val_years", default="2018,2020")
    parser.add_argument("--test_years", default="2022")
    parser.add_argument("--out", default="base_case_output/reference_baselines.csv")
    args = parser.parse_args()

    lead, tag = args.lead_hours, args.label_tag
    stations = [s.strip().upper() for s in args.stations.split(",") if s.strip()]
    years = {'training': args.train_years.split(","), 'validation': args.val_years.split(","),
             'testing': args.test_years.split(",")}
    data = {s: load_split(args.data_dir, sample_keys(years[s], stations), lead, tag) for s in SPLITS}
    tables = {s: data[s][2] for s in SPLITS}
    labels = {s: tables[s]['VIS_Cat'].to_numpy(dtype=int) for s in SPLITS}
    station_of = {s: tables[s]['Station'].to_numpy() for s in SPLITS}
    predictions = {s: tables[s][['Station', 'InputDate', 'Date', 'VIS_Cat']].assign(split=s) for s in SPLITS}
    thresholds = {}

    rows = []

    def add_row(method, mode, split, station, threshold, scores, sel, note):
        rows.append({'method': method, 'thresholds': mode, 'split': split, 'station': station, 'threshold': threshold,
                     'note': note, 'samples': int(sel.sum()), 'fog': int((labels[split][sel] == 0).sum()),
                     **dict(zip(cnn_evaluate.REPORT_LABELS, [float(v) for v in scores]))})

    # Climatology: constant forecast of the training fog rate
    fog_rate = float(np.mean(labels['training'] == 0))
    probs = {s: as_probs(np.full(len(labels[s]), 1.0 - fog_rate)) for s in SPLITS}
    thr, scores = cnn_evaluate.evaluate_with_training_threshold(*[(labels[s], probs[s]) for s in SPLITS])
    for s, sc in zip(SPLITS, scores):
        add_row('Climatology', 'global', s, 'all', thr, sc, np.ones(len(labels[s]), bool),
                f"constant P(fog) = {fog_rate:.3f}")
    thresholds['Climatology'] = {'global': float(thr), 'fog_rate': fog_rate}

    # Persistence: fog observed at the input time (label time of a sample at that time).
    # Always the exact-time observation: a windowed label at t would include reports up to
    # t + window, which are not known at the input time.
    if lead > 0:
        observed = {}
        obs_dir = target_dir(args.data_dir, lead, "")
        if tag and not glob.glob(os.path.join(obs_dir, f"target*_{lead}.csv")):
            raise SystemExit(f"Persistence needs the exact-time labels in {obs_dir} "
                             f"(prepare_base_case_data.py --fog_window_hours 0)")
        for path in glob.glob(os.path.join(obs_dir, f"target*_{lead}.csv")):
            t = pd.read_csv(path, dtype={'Date': str, 'Station': str})
            observed.update(zip(zip(t['Station'], t['Date']), t['VIS_Cat'].astype(int)))
        note = "fog at t -> fog at t + lead"
        for s in SPLITS:
            t = tables[s]
            obs_now = pd.Series([observed.get(k) for k in zip(t['Station'], t['InputDate'])], dtype=float).to_numpy()
            keep = ~np.isnan(obs_now)
            predictions[s]['Persistence_P_nonfog'] = obs_now
            p = as_probs(np.nan_to_num(obs_now, nan=1.0))
            add_row('Persistence', 'fixed', s, 'all', 0.5, cnn_evaluate.test_eval(labels[s][keep], p[keep], 0.5), keep, note)
            for st in stations:
                sel = (station_of[s] == st) & keep
                if sel.any():
                    add_row('Persistence', 'fixed', s, st, 0.5, cnn_evaluate.test_eval(labels[s][sel], p[sel], 0.5), sel, note)
            print(f"Persistence {s}: observation at input time available for {keep.sum()}/{len(keep)} samples")
        thresholds['Persistence'] = {'fixed': 0.5}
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
    lr_rows, g_thr, s_thr = cnn_evaluate.station_score_table({s: (labels[s], probs[s], station_of[s]) for s in SPLITS})
    note = f"{X['training'].shape[1]} predictors at the patch centre"
    rows += [{'method': 'Logistic regression', 'note': note, **r} for r in lr_rows]
    for s in SPLITS:
        predictions[s]['LR_P_nonfog'] = probs[s][:, 1]
    thresholds['Logistic regression'] = {'global': float(g_thr), 'per_station': {k: float(v) for k, v in s_thr.items()}}

    df = pd.DataFrame(rows)
    print(f"\nReference forecasts ({lead} h lead{', labels ' + tag if tag else ''}, thresholds chosen on training data)\n")
    print(f"{'Method':<21}{'Thresholds':<13}{'Split':<12}{'Station':<9}{'HSS':>8}{'PSS':>8}{'POD':>8}{'FAR':>8}{'fog':>7}")
    for _, r in df.iterrows():
        print(f"{r['method']:<21}{r['thresholds']:<13}{r['split']:<12}{r['station']:<9}{r['HSS']:>8.3f}{r['PSS']:>8.3f}"
              f"{r['POD']:>8.3f}{r['FAR']:>8.3f}{r['fog']:>7}")
    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(args.out, index=False)
    pred_path = os.path.join(out_dir, "reference_predictions.csv")
    pd.concat([predictions[s] for s in SPLITS], ignore_index=True).to_csv(pred_path, index=False)
    thr_path = os.path.join(out_dir, "reference_thresholds.json")
    with open(thr_path, "w") as fh:
        json.dump({'lead_hours': lead, 'label_tag': tag, 'stations': stations, **thresholds}, fh, indent=2)
    print(f"\nSaved {args.out}, {pred_path} and {thr_path}")


if __name__ == "__main__":
    main()
