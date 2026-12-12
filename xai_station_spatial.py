"""
xai_station_spatial.py
======================
Three further analyses for the second IGARSS paper (permutation importance of FogNet's
predictor groups). They use the trained seed models of a run; nothing is retrained.

 1. Importance per airport. The shuffles of permutation_importance.py (one predictor group,
    or one input time, shuffled within station; 5 repeats; the model's own threshold from
    training) are scored for Cork and Knock separately, and for both together as a check
    against permutation_importance/importance_summary.csv.
 2. Land / sea split of the sea-surface group G5. Its "SST" is ERA5 skin temperature, i.e.
    the land surface temperature over land. G5 is also shuffled over the sea cells only and
    over the land cells only, with the same within-station permutations.
    The land-sea mask of each patch is taken from the data by default: over the sea the skin
    temperature hardly changes in 12 h, over land it follows the day-night cycle
    (--mask skt; mean |skt(t) - skt(t-12 h)| above --skt_threshold K = land). With
    --mask cartopy it is taken from the Natural Earth coastline instead.
 3. Spatial attribution: where in the 32 x 32 patch the evidence for fog lies.
      occlusion             a square window (--occ_window cells, all groups and input times)
                            is set to the training mean (0 after standardisation); the drop
                            in P(fog) is mapped, averaged over the windows covering each cell.
      integrated gradients  IG of P(fog) along the path from the training-mean input (all
                            zeros) to the sample, summed over the channels of each group and
                            over the channels of each input time.
    Maps are averaged over the observed fog cases of each airport and over the same number of
    randomly drawn non-fog cases, per seed. The ensemble map is the mean of the seed maps
    (both methods are linear in P(fog), and the ensemble P(fog) is the mean over seeds).

Outputs (in <run_dir>/xai_station_spatial/):
  station_importance_raw.csv       every lead / split / model / station / variable / repeat
  station_importance_summary.csv   mean and sd over repeats
  station_importance_<L>h_w<W>.png ensemble drop per variable, Cork vs Knock
  landsea_mask.npz / .png          the mask of each airport's patch (True = land)
  spatial_<L>h_w<W>.npz            composite maps; key "method|station|cases|model|part",
                                   e.g. "ig|EICK|fog|ensemble|PhG1", "occ|EIKN|nonfog|seed_2|all"
  spatial_<L>h_w<W>_occlusion.png, spatial_<L>h_w<W>_ig.png
  spatial_seed_agreement.csv       correlation between the seed maps (do the seeds look at the
                                   same places, as they do not use the same groups?)

Usage (on the GPU workbench, from the repository root):
  python xai_station_spatial.py --run_dir base_case_output/Run_20261013_104853 \
      --leads 0,6,12,24 --windows 0
  # only one part:  --analyses importance   or   --analyses spatial
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from FogNet import FogNet                                                     # noqa: E402
from fognet_data import GROUPS, FogNetDataset, load_cube, load_norm_stats, load_split, sample_keys  # noqa: E402
from permutation_importance import (GROUP_NAMES, TIME_NAMES, get_device, hss,  # noqa: E402
                                    predict_nonfog, within_station_perm)

# Same values as prepare_base_case_data.py (STATIONS and the --patch_span_deg default)
STATIONS = {"EICK": (51.8413, -8.4911, "Cork"), "EIKN": (53.9103, -8.8185, "Knock")}
SPAN_LAT, SPAN_LON = 3.4, 5.6
G5 = GROUPS.index("PhG5")
N_TIMES = 3


# ─── Land-sea mask ───────────────────────────────────────────────────────────
def patch_grid(station, shape=(32, 32)):
    """Latitude and longitude of every patch cell; row 0 is the northern edge."""
    la, lo, _ = STATIONS[station]
    lats = np.linspace(la + SPAN_LAT / 2, la - SPAN_LAT / 2, shape[0])
    lons = np.linspace(lo - SPAN_LON / 2, lo + SPAN_LON / 2, shape[1])
    lon_g, lat_g = np.meshgrid(lons, lats)
    return lat_g, lon_g


def mask_from_skt(g5_files, threshold):
    """Land where the mean 12 h change of skin temperature exceeds threshold (K).
    G5 cube columns: [sst, dpt_sst, tmp_sst] at t-12 h, t-6 h, t (column 0 = sst at t-12 h)."""
    total, count = 0.0, 0
    for path in g5_files:
        cube = load_cube(path)
        d = cube.shape[-1] // N_TIMES
        for start in range(0, cube.shape[0], 512):
            block = np.asarray(cube[start:start + 512], dtype=np.float64)
            total = total + np.abs(block[..., (N_TIMES - 1) * d] - block[..., 0]).sum(axis=0)
            count += block.shape[0]
    amp = total / count
    return amp > threshold, amp


def mask_from_cartopy(station, shape=(32, 32)):
    import cartopy.io.shapereader as shpreader
    from shapely.geometry import Point
    from shapely.ops import unary_union
    from shapely.prepared import prep
    land = prep(unary_union(list(shpreader.Reader(shpreader.natural_earth("10m", "physical", "land")).geometries())))
    lat_g, lon_g = patch_grid(station, shape)
    return np.array([land.contains(Point(x, y)) for x, y in zip(lon_g.ravel(), lat_g.ravel())]).reshape(shape)


def build_masks(args, data_dir, years, stations, out_dir):
    masks, amps = {}, {}
    for s in stations:
        files = [os.path.join(data_dir, "ERA5_INPUT", f"ERA5_CUBE_{k}_PhG5.npy") for k in sample_keys(years, [s])]
        files = [f for f in files if os.path.exists(f)]
        m_skt, amps[s] = mask_from_skt(files, args.skt_threshold)
        m_ne = None
        try:
            m_ne = mask_from_cartopy(s, m_skt.shape)
        except Exception as exc:                       # cartopy or its Natural Earth files not available
            if args.mask == "cartopy":
                raise
            print(f"  (cartopy coastline not available for the comparison: {exc})")
        masks[s] = m_ne if args.mask == "cartopy" else m_skt
        msg = f"  {s}: land {masks[s].mean() * 100:.0f} % of the patch ({args.mask} mask)"
        if m_ne is not None:
            msg += f"; skt and coastline masks agree on {(m_skt == m_ne).mean() * 100:.0f} % of cells"
        print(msg)
    np.savez(os.path.join(out_dir, "landsea_mask.npz"), **{f"{s}_land": masks[s] for s in stations},
             **{f"{s}_skt_12h_change": amps[s] for s in stations})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(stations), figsize=(4.2 * len(stations), 3.2))
    for ax, s in zip(np.atleast_1d(axes), stations):
        im = draw_map(ax, amps[s], s, masks[s], cmap="viridis", vmin=0, vmax=np.percentile(amps[s], 99))
        fig.colorbar(im, ax=ax, shrink=0.8, label="mean |skt(t) - skt(t-12 h)| (K)")
        ax.set_title(f"{STATIONS[s][2]}: black line = land-sea mask", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "landsea_mask.png"), dpi=200)
    plt.close(fig)
    return masks


def draw_map(ax, field, station, mask, **kw):
    la, lo, _ = STATIONS[station]
    lat_g, lon_g = patch_grid(station, field.shape)
    im = ax.imshow(field, origin="upper", extent=[lo - SPAN_LON / 2, lo + SPAN_LON / 2, la - SPAN_LAT / 2,
                                                  la + SPAN_LAT / 2], interpolation="nearest", **kw)
    ax.contour(lon_g, lat_g, mask.astype(float), levels=[0.5], colors="k", linewidths=0.6)
    ax.plot(lo, la, marker="*", ms=8, mfc="white", mec="k", mew=0.6)
    ax.set_aspect(1 / np.cos(np.radians(la)))
    ax.tick_params(labelsize=7)
    return im


# ─── Shuffled inputs ─────────────────────────────────────────────────────────
class Perturbed(Dataset):
    """Inputs of sample i partly taken from sample perm[i] (same station): a whole group
    (group=g), a group over the masked cells only (group=g, cell_masks=...), or one input-time
    block of every group (time_block=b)."""

    def __init__(self, base, perm=None, group=None, time_block=None, cell_masks=None, stations=None):
        self.base, self.perm, self.group, self.time_block = base, perm, group, time_block
        self.cell_masks = None if cell_masks is None else {s: torch.from_numpy(m) for s, m in cell_masks.items()}
        self.stations = stations

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        if self.perm is None:
            return x, y
        xp, _ = self.base[int(self.perm[i])]
        x = list(x)
        if self.group is not None:
            g = self.group
            x[g] = xp[g] if self.cell_masks is None else torch.where(self.cell_masks[self.stations[i]], xp[g], x[g])
        else:
            b = self.time_block
            for g in range(len(x)):
                d = x[g].shape[1] // N_TIMES
                x[g] = x[g].clone()
                x[g][:, b * d:(b + 1) * d] = xp[g][:, b * d:(b + 1) * d]
        return tuple(x), y


def load_model(seed_dir, summ, shapes, device):
    model = FogNet(*shapes, filters=summ["filters"], dropout=summ["dropout"], num_classes=2).to(device)
    model.load_state_dict(torch.load(os.path.join(seed_dir, "best_model.pth"), map_location=device))
    return model.eval()


def station_scores(y, st, p, thr, stations):
    return {"all": hss(y, p, thr), **{s: hss(y[st == s], p[st == s], thr) for s in stations}}


# ─── 1 + 2: per-airport importance, with the land / sea split of G5 ─────────
def run_importance(args, lead, w, lead_dir, seed_dirs, summaries, masks, device, rows, clock):
    run0 = summaries[0]
    stations, data_dir, tag = run0["stations"], run0.get("data_dir", "./data/"), run0.get("label_tag", "")
    ens_path = os.path.join(lead_dir, "ensemble_thresholds.json")
    ens_thr = json.load(open(ens_path))["threshold"] if os.path.exists(ens_path) else None
    if ens_thr is None:
        print(f"{lead_dir}: no ensemble_thresholds.json (run bootstrap_ci.py first); ensemble not scored")
    variables = ([("group", g, GROUP_NAMES[n], None) for g, n in enumerate(GROUPS)]
                 + [("group_sea", G5, "G5 sea surface: sea cells", {s: ~m for s, m in masks.items()}),
                    ("group_land", G5, "G5 sea surface: land cells", masks)]
                 + [("time", b, TIME_NAMES[b], None) for b in range(N_TIMES)])
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    for split in splits:
        years = run0["val_years"] if split == "validation" else run0["test_years"]
        files, rws, table = load_split(data_dir, sample_keys(years, stations), lead, tag)
        y, st = table["VIS_Cat"].to_numpy(), table["Station"].to_numpy()
        n_fog = {s: int(((y == 0) & (st == s)).sum()) for s in stations}
        n_fog["all"] = int((y == 0).sum())
        n = {s: int((st == s).sum()) for s in stations}
        n["all"] = len(y)
        # Same random stream and order as permutation_importance.py (split index in its default
        # 'validation,testing'; groups then input times), so the seed models' 'all' drops reproduce
        # permutation_importance/importance_summary.csv exactly; the G5 land/sea shuffles come after.
        rng = np.random.default_rng([args.seed, lead, w, ["validation", "testing"].index(split)])
        order = ([v for v in variables if v[0] in ("group", "time")]
                 + [v for v in variables if v[0] not in ("group", "time")])
        perms = {(v[0], v[1], r): within_station_perm(st, rng) for v in order for r in range(args.repeats)}
        probs = {}
        for sd, summ in zip(seed_dirs, summaries):
            seed = os.path.basename(sd)
            base = FogNetDataset(files, rws, y, load_norm_stats(os.path.join(sd, "norm_stats.npz")))
            model = load_model(sd, summ, base.shapes, device)
            t0 = time.time()
            probs[(seed, None, -1)] = p0 = predict_nonfog(model, Perturbed(base), device, args.batch_size, args.num_workers)
            clock["done"] += 1
            h0 = station_scores(y, st, p0, summ["threshold"], stations)
            saved = pd.read_csv(os.path.join(sd, "station_scores.csv"))
            saved = saved[(saved.split == split) & (saved.thresholds == "global")].set_index("station").HSS
            print(f"[{lead} h, w{w}, {split}, {seed}] HSS without shuffling: "
                  + ", ".join(f"{k} {v:.3f} (train.py {saved.get(k, np.nan):.3f})" for k, v in h0.items())
                  + f"; pass {time.time() - t0:.0f} s; about "
                  f"{(time.time() - clock['start']) / clock['done'] * clock['total'] / 3600:.1f} h for the importance part")
            for kind, idx, name, cm in variables:
                for r in range(args.repeats):
                    ds = Perturbed(base, perms[(kind, idx, r)], group=idx if kind.startswith("group") else None,
                                   time_block=idx if kind == "time" else None, cell_masks=cm, stations=st)
                    probs[(seed, kind, idx, r)] = p = predict_nonfog(model, ds, device, args.batch_size, args.num_workers)
                    clock["done"] += 1
                    for k, hp in station_scores(y, st, p, summ["threshold"], stations).items():
                        rows.append({"lead": lead, "window": w, "split": split, "model": seed, "station": k,
                                     "kind": kind, "variable": name, "repeat": r, "n": n[k], "n_fog": n_fog[k],
                                     "HSS_base": h0[k], "HSS_shuffled": hp, "drop": h0[k] - hp})
                d = pd.DataFrame(rows[-args.repeats * (len(stations) + 1):]).groupby("station").drop.mean()
                print(f"    {name:<28} drop " + ", ".join(f"{k} {v:+.3f}" for k, v in d.items()))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if ens_thr is not None:
            seeds = [os.path.basename(sd) for sd in seed_dirs]
            e0 = station_scores(y, st, np.mean([probs[(s, None, -1)] for s in seeds], axis=0), ens_thr, stations)
            for kind, idx, name, _ in variables:
                for r in range(args.repeats):
                    pe = np.mean([probs[(s, kind, idx, r)] for s in seeds], axis=0)
                    for k, hp in station_scores(y, st, pe, ens_thr, stations).items():
                        rows.append({"lead": lead, "window": w, "split": split, "model": "ensemble", "station": k,
                                     "kind": kind, "variable": name, "repeat": r, "n": n[k], "n_fog": n_fog[k],
                                     "HSS_base": e0[k], "HSS_shuffled": hp, "drop": e0[k] - hp})
            print(f"[{lead} h, w{w}, {split}] ensemble HSS without shuffling: "
                  + ", ".join(f"{k} {v:.3f} ({n_fog[k]} fog cases)" for k, v in e0.items()))
        pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "station_importance_raw.csv"), index=False)


def plot_importance(summary, out_dir, stations):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"EICK": "#c0392b", "EIKN": "#123a6b", "all": "#888888"}
    for (lead, w), sl in summary[summary.model == "ensemble"].groupby(["lead", "window"]):
        splits = sorted(sl.split.unique(), reverse=True)          # testing, validation
        order = list(dict.fromkeys(sl.variable))
        fig, axes = plt.subplots(1, len(splits), figsize=(4.8 * len(splits), 0.42 * len(order) + 1.3), sharey=True)
        for ax, split in zip(np.atleast_1d(axes), splits):
            ypos = np.arange(len(order))
            for j, k in enumerate(list(stations) + ["all"]):
                s = sl[(sl.split == split) & (sl.station == k)].set_index("variable").reindex(order)
                lab = STATIONS[k][2] if k in STATIONS else "both"
                ax.barh(ypos + (j - 1) * 0.27, s.drop_mean, height=0.27, xerr=s.drop_sd, color=cols.get(k, "k"),
                        alpha=0.85, capsize=1.5,
                        label=f"{lab} (HSS {s.HSS_base.iloc[0]:.2f}, {int(s.n_fog.iloc[0])} fog)")
            ax.axvline(0, color="k", lw=0.6)
            ax.set_yticks(ypos); ax.set_yticklabels(order, fontsize=8); ax.invert_yaxis()
            ax.set_title(f"{split.capitalize()}, {lead} h, ensemble", fontsize=9)
            ax.set_xlabel("Drop in HSS when shuffled"); ax.grid(alpha=0.3, axis="x")
            ax.legend(frameon=False, fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"station_importance_{lead}h_w{w}.png"), dpi=200)
        plt.close(fig)


# ─── 3: spatial attribution ──────────────────────────────────────────────────
def p_fog(model, inputs):
    return torch.softmax(model(*inputs), dim=1)[:, 0]


def occlusion_maps(model, inputs, window, stride):
    """(N, H, W): mean drop in P(fog) over the windows that cover each cell."""
    h, w = inputs[0].shape[-2:]
    with torch.no_grad():
        p0 = p_fog(model, inputs)
        drop = torch.zeros(len(p0), h, w, device=p0.device)
        cover = torch.zeros(h, w, device=p0.device)
        rows = sorted(set(list(range(0, h - window + 1, stride)) + [h - window]))
        cols = sorted(set(list(range(0, w - window + 1, stride)) + [w - window]))
        for r in rows:
            for c in cols:
                occ = []
                for x in inputs:
                    x = x.clone()
                    x[..., r:r + window, c:c + window] = 0.0
                    occ.append(x)
                drop[:, r:r + window, c:c + window] += (p0 - p_fog(model, occ))[:, None, None]
                cover[r:r + window, c:c + window] += 1
    return (drop / cover).cpu().numpy()


def integrated_gradients(model, inputs, steps):
    """IG of P(fog) from the all-zero (training mean) input. Returns per-group maps (N, H, W),
    per-input-time maps (N, H, W) and the completeness error |sum IG - (P(x) - P(0))|."""
    grads = [torch.zeros_like(x) for x in inputs]
    for k in range(steps):
        a = (k + 0.5) / steps
        xs = [(a * x).detach().requires_grad_(True) for x in inputs]
        g = torch.autograd.grad(p_fog(model, xs).sum(), xs)
        for acc, gi in zip(grads, g):
            acc += gi
    attr = [x * acc / steps for x, acc in zip(inputs, grads)]          # each (N, 1, D, H, W)
    groups = {GROUPS[i]: a.sum(dim=(1, 2)).detach().cpu().numpy() for i, a in enumerate(attr)}
    times = {}
    for b in range(N_TIMES):
        times[f"time{b}"] = sum(a[:, :, b * (a.shape[2] // N_TIMES):(b + 1) * (a.shape[2] // N_TIMES)].sum(dim=(1, 2))
                                for a in attr).detach().cpu().numpy()
    with torch.no_grad():
        gap = (p_fog(model, inputs) - p_fog(model, [torch.zeros_like(x) for x in inputs])).cpu().numpy()
    total = sum(m.sum(axis=(1, 2)) for m in groups.values())
    return groups, times, np.abs(total - gap)


def run_spatial(args, lead, w, seed_dirs, summaries, masks, device, agree_rows):
    run0 = summaries[0]
    stations, data_dir, tag = run0["stations"], run0.get("data_dir", "./data/"), run0.get("label_tag", "")
    years = []
    for split in [s.strip() for s in args.spatial_splits.split(",") if s.strip()]:
        years += run0["val_years"] if split == "validation" else run0["test_years"] if split == "testing" else run0["train_years"]
    files, rws, table = load_split(data_dir, sample_keys(years, stations), lead, tag)
    y, st = table["VIS_Cat"].to_numpy(), table["Station"].to_numpy()
    rng = np.random.default_rng([args.seed, lead, w, 99])
    cases = {}
    for s in stations:
        fog = np.where((y == 0) & (st == s))[0]
        if args.max_cases and len(fog) > args.max_cases:
            fog = np.sort(rng.choice(fog, args.max_cases, replace=False))
        non = np.sort(rng.choice(np.where((y == 1) & (st == s))[0], len(fog), replace=False))
        cases[(s, "fog")], cases[(s, "nonfog")] = fog, non
        print(f"[{lead} h, w{w}] spatial attribution, {s}: {len(fog)} fog and {len(non)} non-fog cases ({', '.join(years)})")

    maps, ig_err = {}, []
    for sd, summ in zip(seed_dirs, summaries):
        seed = os.path.basename(sd)
        base = FogNetDataset(files, rws, y, load_norm_stats(os.path.join(sd, "norm_stats.npz")))
        model = load_model(sd, summ, base.shapes, device)
        t0 = time.time()
        for (s, kind), idx in cases.items():
            acc = {}
            loader = DataLoader(Subset(base, idx), batch_size=args.ig_batch, shuffle=False, num_workers=args.num_workers)
            for inputs, _ in loader:
                inputs = [x.to(device) for x in inputs]
                parts = {("occ", "all"): occlusion_maps(model, inputs, args.occ_window, args.occ_stride)}
                groups, times, err = integrated_gradients(model, inputs, args.ig_steps)
                ig_err.append(err)
                parts.update({("ig", k): v for k, v in {**groups, **times}.items()})
                parts[("ig", "total")] = sum(groups.values())
                for key, m in parts.items():
                    acc[key] = acc.get(key, 0) + m.sum(axis=0)
            for (method, part), m in acc.items():
                maps[f"{method}|{s}|{kind}|{seed}|{part}"] = m / len(idx)
        print(f"    {seed}: done in {time.time() - t0:.0f} s; IG completeness error median "
              f"{np.median(np.concatenate(ig_err)):.4f} (in P(fog))")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    seeds = [os.path.basename(sd) for sd in seed_dirs]
    for key in [k for k in list(maps) if k.split("|")[3] == seeds[0]]:
        method, s, kind, _, part = key.split("|")
        seed_maps = [maps[f"{method}|{s}|{kind}|{sd}|{part}"] for sd in seeds]
        maps[f"{method}|{s}|{kind}|ensemble|{part}"] = np.mean(seed_maps, axis=0)
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                agree_rows.append({"lead": lead, "window": w, "method": method, "station": s, "cases": kind,
                                   "part": part, "seed_a": seeds[i], "seed_b": seeds[j],
                                   "r": (float(np.corrcoef(seed_maps[i].ravel(), seed_maps[j].ravel())[0, 1])
                                         if seed_maps[i].std() > 0 and seed_maps[j].std() > 0 else np.nan)})
    np.savez_compressed(os.path.join(args.out_dir, f"spatial_{lead}h_w{w}.npz"), **maps,
                        **{f"mask|{s}": masks[s] for s in stations},
                        **{f"ncases|{s}": len(cases[(s, 'fog')]) for s in stations})
    plot_spatial(maps, masks, stations, lead, w, args.out_dir)


def plot_spatial(maps, masks, stations, lead, w, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Occlusion: fog cases, non-fog cases, difference
    fig, axes = plt.subplots(len(stations), 3, figsize=(10.5, 3.0 * len(stations)), squeeze=False)
    for i, s in enumerate(stations):
        f, nf = maps[f"occ|{s}|fog|ensemble|all"], maps[f"occ|{s}|nonfog|ensemble|all"]
        for j, (m, title) in enumerate([(f, "fog cases"), (nf, "non-fog cases"), (f - nf, "fog - non-fog")]):
            v = np.nanmax(np.abs(m)) or 1
            im = draw_map(axes[i, j], m, s, masks[s], cmap="RdBu_r", vmin=-v, vmax=v)
            fig.colorbar(im, ax=axes[i, j], shrink=0.8)
            axes[i, j].set_title(f"{STATIONS[s][2]}, {title}", fontsize=9)
    fig.suptitle(f"Occlusion, {lead} h: drop in P(fog) when a window around the cell is set to the training mean "
                 f"(ensemble)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"spatial_{lead}h_w{w}_occlusion.png"), dpi=200)
    plt.close(fig)
    # Integrated gradients per group and input time, fog cases
    parts = GROUPS + [f"time{b}" for b in range(N_TIMES)] + ["total"]
    names = [GROUP_NAMES[g] for g in GROUPS] + TIME_NAMES + ["all inputs"]
    fig, axes = plt.subplots(len(stations), len(parts), figsize=(2.6 * len(parts), 2.5 * len(stations)), squeeze=False)
    for i, s in enumerate(stations):
        v = max(np.abs(maps[f"ig|{s}|fog|ensemble|{p}"]).max() for p in GROUPS) or 1
        for j, (p, name) in enumerate(zip(parts, names)):
            m = maps[f"ig|{s}|fog|ensemble|{p}"]
            vv = v if p in GROUPS else (np.abs(m).max() or 1)
            draw_map(axes[i, j], m, s, masks[s], cmap="RdBu_r", vmin=-vv, vmax=vv)
            axes[i, j].set_title(f"{STATIONS[s][2]}: {name}\nsum {m.sum():+.3f}", fontsize=7)
    fig.suptitle(f"Integrated gradients of P(fog), {lead} h, fog cases (ensemble; red = towards fog). "
                 f"Groups share one colour scale per airport", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"spatial_{lead}h_w{w}_ig.png"), dpi=150)
    plt.close(fig)


# ─── main ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--leads", default="0,6,12,24")
    parser.add_argument("--windows", default="0")
    parser.add_argument("--analyses", default="importance,spatial")
    parser.add_argument("--splits", default="testing,validation", help="splits scored for importance")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--mask", choices=["skt", "cartopy"], default="skt")
    parser.add_argument("--skt_threshold", type=float, default=1.0, help="K; land if the mean 12 h skt change is larger")
    parser.add_argument("--spatial_splits", default="validation,testing",
                        help="splits whose fog cases are composited (add 'training' for more cases)")
    parser.add_argument("--max_cases", type=int, default=0, help="at most this many fog cases per airport (0 = all)")
    parser.add_argument("--occ_window", type=int, default=8)
    parser.add_argument("--occ_stride", type=int, default=4)
    parser.add_argument("--ig_steps", type=int, default=32)
    parser.add_argument("--ig_batch", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = get_device()
    if device.type == "cuda":
        try:                     # a broken cuDNN set-up (e.g. after a pod restart) fails on the first convolution
            torch.nn.Conv3d(1, 1, 3).to(device)(torch.zeros(1, 1, 3, 3, 3, device=device))
        except RuntimeError as exc:
            print(f"WARNING: cuDNN does not work ({exc}); using PyTorch's own convolutions (same results, slower)")
            torch.backends.cudnn.enabled = False
    args.out_dir = os.path.join(args.run_dir, "xai_station_spatial")
    os.makedirs(args.out_dir, exist_ok=True)
    analyses = {a.strip() for a in args.analyses.split(",")}
    leads = [int(x) for x in args.leads.split(",")]
    windows = [int(x) for x in args.windows.split(",")]

    def lead_setup(lead, w):
        lead_dir = os.path.join(args.run_dir, f"lead_{lead}h_w{w}")
        seed_dirs = sorted(d for d in (os.path.join(lead_dir, n) for n in os.listdir(lead_dir))
                           if os.path.isdir(d) and os.path.basename(d).startswith("seed_"))
        return lead_dir, seed_dirs, [json.load(open(os.path.join(d, "run_summary.json"))) for d in seed_dirs]

    _, sd0, sum0 = lead_setup(leads[0], windows[0])
    run0 = sum0[0]
    stations = run0["stations"]
    print("Land-sea masks of the patches:")
    masks = build_masks(args, run0.get("data_dir", "./data/"), run0["val_years"] + run0["test_years"], stations,
                        args.out_dir)

    rows, agree_rows = [], []
    n_split = len([s for s in args.splits.split(",") if s.strip()])
    clock = {"start": time.time(), "done": 0,
             "total": len(leads) * len(windows) * n_split * len(sd0) * (1 + (len(GROUPS) + 2 + N_TIMES) * args.repeats)}
    t_start = time.time()
    for lead in leads:
        for w in windows:
            lead_dir, seed_dirs, summaries = lead_setup(lead, w)
            if "importance" in analyses:
                run_importance(args, lead, w, lead_dir, seed_dirs, summaries, masks, device, rows, clock)
            if "spatial" in analyses:
                run_spatial(args, lead, w, seed_dirs, summaries, masks, device, agree_rows)
                pd.DataFrame(agree_rows).to_csv(os.path.join(args.out_dir, "spatial_seed_agreement.csv"), index=False)

    if rows:
        raw = pd.DataFrame(rows)
        summary = (raw.groupby(["lead", "window", "split", "model", "station", "kind", "variable"], sort=False)
                   .agg(HSS_base=("HSS_base", "first"), n=("n", "first"), n_fog=("n_fog", "first"),
                        drop_mean=("drop", "mean"), drop_sd=("drop", "std"), repeats=("drop", "size")).reset_index())
        summary.to_csv(os.path.join(args.out_dir, "station_importance_summary.csv"), index=False)
        plot_importance(summary, args.out_dir, stations)
        print("\nEnsemble drop in HSS per airport (testing):")
        e = summary[(summary.model == "ensemble") & (summary.split == "testing")]
        print(e.pivot_table(index=["lead", "variable"], columns="station", values="drop_mean", sort=False).round(3)
              .to_string())
    if agree_rows:
        a = pd.DataFrame(agree_rows)
        print("\nMean correlation between seed maps (fog cases):")
        print(a[a.cases == "fog"].groupby(["lead", "method", "part"]).r.mean().unstack("lead").round(2).to_string())
    print(f"\nDone in {(time.time() - t_start) / 3600:.2f} h. Results in {args.out_dir}")


if __name__ == "__main__":
    main()
