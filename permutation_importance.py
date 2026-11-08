"""
permutation_importance.py
=========================
Which predictor groups (and, optionally, which input times) does a trained FogNet rely on?
For each trained seed model of a run, one predictor group at a time is shuffled across
samples and the drop in HSS is measured; nothing is retrained.

  - Shuffling is done within each station (a station's fields are never replaced by the
    other station's), so the station climatology and geography are kept.
  - The HSS uses the model's own threshold chosen on training data (run_summary.json),
    unchanged; importance = HSS without shuffling - HSS with the group shuffled.
  - Every seed sees the same shuffles, so the seed ensemble (averaged probabilities, its
    threshold from ensemble_thresholds.json written by bootstrap_ci.py) is scored too.
  - Each shuffle is repeated --repeats times; the spread over repeats is reported.
  - --by_time also shuffles each input time (t-12 h, t-6 h, t) across all groups.

Before shuffling, the HSS of each model is recomputed and compared with the score saved by
train.py, as a check that the model and samples are reproduced.

Outputs (in <run_dir>/permutation_importance/):
  importance_raw.csv       every model / split / variable / repeat
  importance_summary.csv   mean and sd over repeats (seed models and ensemble)
  importance_<L>h_w<W>.png drop in HSS per predictor group (and input time)

Usage (on the GPU workbench, from the repository root):
  python permutation_importance.py --run_dir base_case_output/Run_20261013_104853 --leads 12 --windows 0
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from FogNet import FogNet                                                     # noqa: E402
from fognet_data import GROUPS, FogNetDataset, load_norm_stats, load_split, sample_keys  # noqa: E402

GROUP_NAMES = {"PhG1": "G1 wind", "PhG2": "G2 humidity (levels)", "PhG3": "G3 thermodynamic profile",
               "PhG4": "G4 moisture / microphysics", "PhG5": "G5 sea surface"}
TIME_NAMES = ["input time t-12 h", "input time t-6 h", "input time t"]


class Shuffled(Dataset):
    """A FogNet dataset in which some inputs of sample i are taken from sample perm[i]:
    a whole group (group=g) or one input-time block of every group (time_block=b)."""

    def __init__(self, base, perm=None, group=None, time_block=None, n_times=3):
        self.base, self.perm, self.group, self.time_block, self.n_times = base, perm, group, time_block, n_times

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        if self.perm is None:
            return x, y
        xp, _ = self.base[int(self.perm[i])]
        x = list(x)
        if self.group is not None:
            x[self.group] = xp[self.group]
        else:
            for g in range(len(x)):
                d = x[g].shape[1] // self.n_times
                x[g] = x[g].clone()
                x[g][:, self.time_block * d:(self.time_block + 1) * d] = xp[g][:, self.time_block * d:(self.time_block + 1) * d]
        return tuple(x), y


def predict_nonfog(model, dataset, device, batch_size, num_workers):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=(device.type == "cuda"))
    out = []
    with torch.no_grad():
        for inputs, _ in loader:
            inputs = [inp.to(device, non_blocking=True) for inp in inputs]
            out.append(torch.softmax(model(*inputs), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def hss(y, p_nonfog, threshold):
    """HSS of the forecast 'fog if P(non-fog) <= threshold' (label 0 = fog)."""
    obs, pred = np.asarray(y) == 0, np.asarray(p_nonfog) <= threshold
    a, b = np.sum(pred & obs), np.sum(pred & ~obs)
    c, d = np.sum(~pred & obs), np.sum(~pred & ~obs)
    den = (a + c) * (c + d) + (a + b) * (b + d)
    return float(2 * (a * d - b * c) / den) if den > 0 else float("nan")


def within_station_perm(stations, rng):
    """A permutation of sample indices that only exchanges samples of the same station."""
    perm = np.arange(len(stations))
    for st in np.unique(stations):
        idx = np.where(stations == st)[0]
        perm[idx] = rng.permutation(idx)
    return perm


def get_device():
    if torch.cuda.is_available():
        print(f"Using device: cuda ({torch.cuda.get_device_name(0)})")
        return torch.device("cuda")
    print("WARNING: no CUDA device found, using the CPU (slow)")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--leads", default="12")
    parser.add_argument("--windows", default="0", help="label windows, e.g. '0' or '0,3'")
    parser.add_argument("--splits", default="validation,testing")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--by_time", action="store_true", help="also shuffle each input time across all groups")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = get_device()
    out_dir = os.path.join(args.run_dir, "permutation_importance")
    os.makedirs(out_dir, exist_ok=True)
    leads = [int(x) for x in args.leads.split(",")]
    windows = [int(x) for x in args.windows.split(",")]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    variables = [("group", g, GROUP_NAMES[name]) for g, name in enumerate(GROUPS)]
    if args.by_time:
        variables += [("time", b, TIME_NAMES[b]) for b in range(3)]

    rows, t_start, passes_done = [], time.time(), 0
    for lead in leads:
        for w in windows:
            lead_dir = os.path.join(args.run_dir, f"lead_{lead}h_w{w}")
            seed_dirs = sorted(d for d in (os.path.join(lead_dir, n) for n in os.listdir(lead_dir))
                               if os.path.isdir(d) and os.path.basename(d).startswith("seed_"))
            summaries = [json.load(open(os.path.join(d, "run_summary.json"))) for d in seed_dirs]
            run0 = summaries[0]
            tag, stations = run0.get("label_tag", ""), run0["stations"]
            data_dir = run0.get("data_dir", "./data/")
            ens_path = os.path.join(lead_dir, "ensemble_thresholds.json")
            ens_thr = json.load(open(ens_path))["threshold"] if os.path.exists(ens_path) else None
            if ens_thr is None:
                print(f"{lead_dir}: no ensemble_thresholds.json (run bootstrap_ci.py first); ensemble not scored")

            for split in splits:
                years = run0["val_years"] if split == "validation" else run0["test_years"]
                files, rws, table = load_split(data_dir, sample_keys(years, stations), lead, tag)
                y = table["VIS_Cat"].to_numpy()
                st = table["Station"].to_numpy()
                rng = np.random.default_rng([args.seed, lead, w, splits.index(split)])
                perms = {(kind, idx, r): within_station_perm(st, rng)
                         for kind, idx, _ in variables for r in range(args.repeats)}
                probs = {}                                   # (seed, kind, idx, r) -> P(non-fog); r = -1: unshuffled
                n_passes = len(seed_dirs) * (1 + len(variables) * args.repeats)
                for sd, summ in zip(seed_dirs, summaries):
                    seed = os.path.basename(sd)
                    base = FogNetDataset(files, rws, y, load_norm_stats(os.path.join(sd, "norm_stats.npz")))
                    model = FogNet(*base.shapes, filters=summ["filters"], dropout=summ["dropout"], num_classes=2).to(device)
                    model.load_state_dict(torch.load(os.path.join(sd, "best_model.pth"), map_location=device))
                    model.eval()
                    t0 = time.time()
                    probs[(seed, None, None, -1)] = predict_nonfog(model, Shuffled(base), device, args.batch_size, args.num_workers)
                    passes_done += 1
                    h0 = hss(y, probs[(seed, None, None, -1)], summ["threshold"])
                    saved = pd.read_csv(os.path.join(sd, "station_scores.csv"))
                    saved = saved[(saved.split == split) & (saved.station == "all") & (saved.get("thresholds", "global") == "global")]
                    print(f"[{lead} h, w{w}, {split}, {seed}] HSS without shuffling {h0:.3f} (saved by train.py: "
                          f"{saved.HSS.iloc[0]:.3f}); pass took {time.time() - t0:.0f} s; about "
                          f"{(time.time() - t_start) / passes_done * n_passes * len(splits) * len(leads) * len(windows) / 3600:.1f} h "
                          f"in total for this job")
                    for kind, idx, name in variables:
                        for r in range(args.repeats):
                            ds = Shuffled(base, perms[(kind, idx, r)], group=idx if kind == "group" else None,
                                          time_block=idx if kind == "time" else None)
                            probs[(seed, kind, idx, r)] = predict_nonfog(model, ds, device, args.batch_size, args.num_workers)
                            passes_done += 1
                            hp = hss(y, probs[(seed, kind, idx, r)], summ["threshold"])
                            rows.append({"lead": lead, "window": w, "split": split, "model": seed, "variable": name,
                                         "kind": kind, "repeat": r, "HSS_base": h0, "HSS_shuffled": hp, "drop": h0 - hp})
                        print(f"    {name:<28} drop {np.mean([x['drop'] for x in rows[-args.repeats:]]):+.3f}")
                    del model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                if ens_thr is not None:
                    seeds = [os.path.basename(sd) for sd in seed_dirs]
                    e0 = hss(y, np.mean([probs[(s, None, None, -1)] for s in seeds], axis=0), ens_thr)
                    for kind, idx, name in variables:
                        for r in range(args.repeats):
                            hp = hss(y, np.mean([probs[(s, kind, idx, r)] for s in seeds], axis=0), ens_thr)
                            rows.append({"lead": lead, "window": w, "split": split, "model": "ensemble", "variable": name,
                                         "kind": kind, "repeat": r, "HSS_base": e0, "HSS_shuffled": hp, "drop": e0 - hp})
                    print(f"[{lead} h, w{w}, {split}] ensemble HSS without shuffling {e0:.3f}")
                pd.DataFrame(rows).to_csv(os.path.join(out_dir, "importance_raw.csv"), index=False)   # save as we go

    raw = pd.DataFrame(rows)
    summary = (raw.groupby(["lead", "window", "split", "model", "kind", "variable"])
               .agg(HSS_base=("HSS_base", "first"), drop_mean=("drop", "mean"), drop_sd=("drop", "std"),
                    repeats=("drop", "size")).reset_index())
    summary.to_csv(os.path.join(out_dir, "importance_summary.csv"), index=False)

    # Figure per lead and label window: drop in HSS per variable, validation and test
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [v[2] for v in variables]
    for lead in leads:
        for w in windows:
            fig, axes = plt.subplots(1, len(splits), figsize=(4.6 * len(splits), 0.42 * len(order) + 1.2), sharey=True)
            axes = np.atleast_1d(axes)
            for ax, split in zip(axes, splits):
                s = summary[(summary.lead == lead) & (summary.window == w) & (summary.split == split)]
                ens = s[s.model == "ensemble"].set_index("variable").reindex(order)
                ypos = np.arange(len(order))
                if ens.drop_mean.notna().any():
                    ax.barh(ypos, ens.drop_mean, xerr=ens.drop_sd, color="#123a6b", alpha=0.8, capsize=2, label="ensemble")
                for _, g in s[s.model != "ensemble"].groupby("model"):
                    g = g.set_index("variable").reindex(order)
                    ax.plot(g.drop_mean, ypos, "o", color="#e08a2c", ms=4, alpha=0.8)
                ax.axvline(0, color="k", lw=0.6)
                ax.set_yticks(ypos); ax.set_yticklabels(order); ax.invert_yaxis()
                base_e = ens.HSS_base.dropna()
                ax.set_title(f"{split.capitalize()} ({lead} h, {'exact' if w == 0 else '±3 h'} labels"
                             + (f"; ensemble HSS {base_e.iloc[0]:.3f})" if len(base_e) else ")"), fontsize=9)
                ax.set_xlabel("Drop in HSS when shuffled"); ax.grid(alpha=0.3, axis="x")
            axes[0].plot([], [], "o", color="#e08a2c", label="single seed models")
            axes[0].legend(frameon=False, fontsize=8, loc="lower right")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"importance_{lead}h_w{w}.png"), dpi=200)
            plt.close(fig)

    print(f"\nDone in {(time.time() - t_start) / 3600:.2f} h. Results in {out_dir}")
    for (lead, w, split), g in summary[summary.model == "ensemble"].groupby(["lead", "window", "split"]):
        print(f"  {lead} h, w{w}, {split}: " + ", ".join(f"{r.variable} {r.drop_mean:+.3f}" for r in
                                                      g.sort_values("drop_mean", ascending=False).itertuples()))


if __name__ == "__main__":
    main()
