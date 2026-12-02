"""
combine_with_observation.py
===========================
Does FogNet add information to the fog observation at the input time? A post-hoc combination of
the saved FogNet ensemble probabilities with the METAR fog state at t; FogNet is not retrained.

For each lead folder given, on the samples where the observation at t exists (the persistence
samples):
  Combination   logistic regression of fog at t + lead on two inputs, logit(FogNet ensemble P(fog))
                and the observed fog state at t (0/1), fitted on the training years; threshold on
                its probability chosen to maximise HSS on the training years (as for every forecast)
  Combination (fitted on validation)
                the same fitted on the validation years (scored on test only), because FogNet's
                training-year probabilities are in-sample and may be over-confident
Scores: HSS of the combination, the FogNet ensemble and persistence on identical samples, and the
paired differences with a 95% day-block bootstrap interval (2000 resamples), pooled over stations
with one threshold.

Usage:
  python combine_with_observation.py --lead_dirs <run>/ensemble_seeds_1-3/lead_3h_w0 <run7re>/lead_6h_w0 ... \
      --ref_dirs <run>/lead_3h_w0 <run7re>/lead_6h_w0 ... --out base_case_output/Combination_obs/combination.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from bootstrap_ci import day_counts, hss, hss_optimal_threshold

EPS = 1e-6


def features(df):
    p = np.clip(df.P_fog.to_numpy(), EPS, 1 - EPS)
    return np.column_stack([np.log(p / (1 - p)), df.obs_t.to_numpy()])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lead_dirs", nargs="+", required=True, help="folders with ensemble_predictions.csv/ensemble_thresholds.json")
    ap.add_argument("--ref_dirs", nargs="+", required=True, help="matching folders with reference_predictions.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    assert len(args.lead_dirs) == len(args.ref_dirs)
    rng = np.random.default_rng(args.seed)
    rows, coefs = [], []
    for lead_dir, ref_dir in zip(args.lead_dirs, args.ref_dirs):
        lead = int(os.path.basename(os.path.normpath(lead_dir)).split("_")[1].rstrip("h"))
        en = pd.read_csv(os.path.join(lead_dir, "ensemble_predictions.csv"), dtype={"Station": str, "Date": str})
        thr_ens = json.load(open(os.path.join(lead_dir, "ensemble_thresholds.json")))["threshold"]
        rf = pd.read_csv(os.path.join(ref_dir, "reference_predictions.csv"), dtype={"Station": str, "Date": str})
        x = en.merge(rf[["split", "Station", "Date", "Persistence_P_nonfog"]], on=["split", "Station", "Date"],
                     how="left", validate="one_to_one")
        x = x[x.Persistence_P_nonfog.notna()].copy()
        x["obs_t"] = (x.Persistence_P_nonfog == 0).astype(int)        # persistence forecasts fog <=> fog observed at t
        x["fog"] = (x.VIS_Cat == 0).astype(int)

        fits = {}
        for fit_split, name in [("training", "Combination"), ("validation", "Combination (fitted on validation)")]:
            f = x[x.split == fit_split]
            m = LogisticRegression(max_iter=5000).fit(features(f), f.fog)
            thr = hss_optimal_threshold(f.VIS_Cat, 1 - m.predict_proba(features(f))[:, 1])   # threshold on P(non-fog)
            fits[name] = (m, thr)
            coefs.append({"lead": lead, "model": name, "coef_logit_fognet": m.coef_[0][0], "coef_obs_t": m.coef_[0][1],
                          "intercept": m.intercept_[0], "threshold_P_nonfog": thr})

        for split in ["validation", "testing"]:
            s = x[x.split == split].reset_index(drop=True)
            obs = s.fog.to_numpy() == 1
            pred = {"FogNet ensemble": s.P_nonfog.to_numpy() <= thr_ens, "Persistence": s.obs_t.to_numpy() == 1}
            for name, (m, thr) in fits.items():
                if name.endswith("validation)") and split == "validation":
                    continue
                pred[name] = (1 - m.predict_proba(features(s))[:, 1]) <= thr
            days = pd.to_datetime(s.Date, format="%Y%m%d%H").dt.normalize()
            codes, day_idx = np.unique(days.to_numpy(), return_inverse=True)
            n_days = len(codes)
            idx = rng.integers(0, n_days, size=(args.n_boot, n_days))
            Wt = np.zeros((args.n_boot, n_days))
            np.add.at(Wt, (np.repeat(np.arange(args.n_boot), n_days), idx.ravel()), 1.0)
            sc = {}
            for name, p in pred.items():
                c = day_counts(day_idx, n_days, obs, p)
                a, mi, fa, d = c.sum(0)
                sc[name] = (float(hss(c.sum(0))), hss(Wt @ c))
                lo, hi = np.nanpercentile(sc[name][1], [2.5, 97.5])
                rows.append({"lead": lead, "split": split, "quantity": name, "HSS": sc[name][0], "ci_low": lo, "ci_high": hi,
                             "hits": int(a), "misses": int(mi), "false_alarms": int(fa), "samples": len(s), "fog": int(obs.sum()),
                             "days": n_days})
            for name in [k for k in pred if k.startswith("Combination")]:
                for other in ["FogNet ensemble", "Persistence"]:
                    dpt, db = sc[name][0] - sc[other][0], sc[name][1] - sc[other][1]
                    lo, hi = np.nanpercentile(db, [2.5, 97.5])
                    rows.append({"lead": lead, "split": split, "quantity": f"{name} - {other}", "HSS": dpt, "ci_low": lo,
                                 "ci_high": hi, "p_not_better": float(np.mean(db[~np.isnan(db)] <= 0)),
                                 "samples": len(s), "fog": int(obs.sum()), "days": n_days})
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False)
    pd.DataFrame(coefs).to_csv(args.out.replace(".csv", "_coefficients.csv"), index=False)
    pd.set_option("display.width", 200)
    print(out[["lead", "split", "quantity", "HSS", "ci_low", "ci_high", "hits", "false_alarms", "fog"]].round(3).to_string(index=False))
    print(pd.DataFrame(coefs).round(3).to_string(index=False))
    print("Saved", args.out)


if __name__ == "__main__":
    main()
