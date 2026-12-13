"""
Figures for the second IGARSS 2027 paper (importance of FogNet's physical predictor groups).
Data: permutation importance of the benchmark run (Run 7, Run_20261013_104853_re_evaluated),
written by permutation_importance.py (groups and input times, 3 seeds + ensemble, 5 shuffles,
validation and test, fog at the label time). Run from the repository root:
    python paper/igarss2027_importance/make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "..", "..", "base_case_output", "Run_20261013_104853_re_evaluated")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})

pi = pd.concat([pd.read_csv(os.path.join(RUN, d, "importance_summary.csv"))
                for d in ["permutation_importance", "permutation_importance_12h"]], ignore_index=True)
pi = pi[pi.window == 0]
LEADS = [0, 6, 12, 24]
assert sorted(pi.lead.unique()) == LEADS and (pi.repeats == 5).all()
GROUPS = ["G1 wind", "G2 humidity (levels)", "G3 thermodynamic profile", "G4 moisture / microphysics", "G5 sea surface"]
GLAB = ["G1 Wind", "G2 Humidity (levels)", "G3 Thermodynamic profile", "G4 Moisture, microphysics", "G5 Sea surface"]
TIMES = ["input time t-12 h", "input time t-6 h", "input time t"]
TLAB = ["Inputs at $t-12$ h", "Inputs at $t-6$ h", "Inputs at $t$"]
SEEDS = ["seed_1", "seed_2", "seed_3"]
GCOL = ["#2a6fb0", "#9aa0a6", "#c0392b", "#e08a2c", "#3c9a5f"]
NCH = [10, 4, 11, 7, 3]                      # predictors per group (prepare_base_case_data.PHYSICAL_GROUPS)
assert sum(NCH) == 35


def d(var, lead, model="ensemble", split="testing", col="drop_mean"):
    r = pi[(pi.variable == var) & (pi.lead == lead) & (pi.model == model) & (pi.split == split)]
    assert len(r) == 1, (var, lead, model, split)
    return float(r[col].iloc[0])


# ---------------- Fig. 1: input tensor and the two permutation schemes (schematic) ----------------
fig, ax = plt.subplots(figsize=(3.45, 1.9))
ax.set_xlim(0, 10.4); ax.set_ylim(-0.75, 5.75); ax.axis("off")
cw, ch, x0 = 1.05, 0.82, 2.55
for j, tl in enumerate(["$t-12$ h", "$t-6$ h", "$t$"]):
    ax.text(x0 + j * (cw + 0.12) + cw / 2, 5.45, tl, ha="center", fontsize=6.5)
for i, (g, n, c) in enumerate(zip(GLAB, NCH, GCOL)):
    y = 4.4 - i * (ch + 0.1)
    ax.text(x0 - 0.1, y + ch / 2, f"{g.split(' ', 1)[0]} ({n})", ha="right", va="center", fontsize=6, color=c)
    for j in range(3):
        x = x0 + j * (cw + 0.12)
        hl_row, hl_col = i == 0, j == 2
        ax.add_patch(Rectangle((x, y), cw, ch, facecolor=c, alpha=0.28 if not (hl_row or hl_col) else 0.6,
                               edgecolor="k", lw=0.4))
        for k in range(1, 4):              # suggest the 32 x 32 grid
            ax.plot([x + k * cw / 4] * 2, [y, y + ch], color="white", lw=0.3)
            ax.plot([x, x + cw], [y + k * ch / 4] * 2, color="white", lw=0.3)
ax.add_patch(Rectangle((x0 - 0.05, 4.4 - 0.05), 3 * cw + 0.34, ch + 0.1, fill=False, edgecolor="#123a6b", lw=1.2, ls="--"))
ax.add_patch(Rectangle((x0 + 2 * (cw + 0.12) - 0.05, 4.4 - 4 * (ch + 0.1) - 0.05), cw + 0.1, 5 * ch + 0.5,
                       fill=False, edgecolor="#8e1b10", lw=1.2, ls=":"))
ax.text(x0 + 1.6, -0.55, "35 predictors $\\times$ 3 times = 105 channels, 32 $\\times$ 32 each", ha="center", fontsize=5.8)
xa = x0 + 3 * (cw + 0.12) + 0.15
ax.add_patch(FancyArrowPatch((xa, 2.5), (xa + 0.9, 2.5), arrowstyle="-|>", mutation_scale=8, lw=0.8, color="k"))
ax.add_patch(Rectangle((xa + 0.95, 1.85), 1.35, 1.3, facecolor="#eeeeee", edgecolor="k", lw=0.5))
ax.text(xa + 1.62, 2.5, "FogNet\n(3 seeds)", ha="center", va="center", fontsize=6)
ax.add_patch(FancyArrowPatch((xa + 2.35, 2.5), (xa + 2.95, 2.5), arrowstyle="-|>", mutation_scale=8, lw=0.8, color="k"))
ax.text(xa + 3.0, 2.5, "P(fog)\n$\\rightarrow$ HSS", ha="left", va="center", fontsize=6)
ax.text(xa + 0.05, 4.75, "group\nshuffled", color="#123a6b", fontsize=5.8, ha="left", va="center")
ax.text(xa + 0.05, 0.55, "input time\nshuffled", color="#8e1b10", fontsize=5.8, ha="left", va="center")
fig.tight_layout(pad=0.1)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"scheme.{ext}"), dpi=300)

# ---------------- Fig. 2: ensemble importance heatmaps, test and validation ----------------
rows = GROUPS + TIMES[::-1]
rlab = GLAB + ["Inputs at $t$", "Inputs at $t-6$ h", "Inputs at $t-12$ h"]
fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.35), sharey=True)
for ax, split, title in [(axes[0], "testing", "(a) Test"), (axes[1], "validation", "(b) Validation")]:
    M = np.array([[d(v, L, split=split) for L in LEADS] for v in rows])
    im = ax.imshow(M, cmap="Reds", vmin=0, vmax=0.45, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.3,
                    color="white" if M[i, j] > 0.25 else "k")
    ax.axhline(4.5, color="k", lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{L} h" for L in LEADS], fontsize=6)
    ax.set_title(title, fontsize=6.8); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels(rlab, fontsize=5.8)
fig.text(0.62, 0.015, "Lead time", ha="center", fontsize=6.3)
fig.tight_layout(pad=0.2, w_pad=0.3, rect=(0, 0.03, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, "heatmap.{}".format(ext)), dpi=300)

# ---------------- Fig. 3: per-seed group importance (test) at each lead ----------------
fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.75), sharey=True)
w = 0.2
for ax, L in zip(axes, LEADS):
    for k, (m, mk) in enumerate(zip(SEEDS + ["ensemble"], ["Seed 1", "Seed 2", "Seed 3", "Ensemble"])):
        vals = [d(g, L, m) for g in GROUPS]
        err = [d(g, L, m, col="drop_sd") for g in GROUPS]
        ax.bar(np.arange(5) + (k - 1.5) * w, vals, width=w, yerr=err, capsize=0.8, error_kw={"lw": 0.4},
               color=["#cfd8e3", "#93a9c4", "#4f6f99", "#123a6b"][k], label=mk, edgecolor="none")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(["G1", "G2", "G3", "G4", "G5"], fontsize=6)
    ax.set_title(f"{L} h (HSS {d(GROUPS[0], L, col='HSS_base'):.2f})", fontsize=7)
    ax.grid(alpha=0.3, axis="y", lw=0.4); ax.tick_params(labelsize=6)
axes[0].set_ylabel("Drop in test HSS", fontsize=6.5)
axes[3].legend(fontsize=5.6, frameon=False, loc="upper left", ncol=2, handlelength=1, columnspacing=0.6)
fig.tight_layout(pad=0.2, w_pad=0.4)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, "seeds.{}".format(ext)), dpi=300)

# ---------------- Fig. 4: input-time importance against lead time (one column) ----------------
fig, ax = plt.subplots(figsize=(3.45, 1.95))
for v, lab, col, mk in zip(TIMES, TLAB, ["#8e44ad", "#16a085", "#123a6b"], ["s", "o", "D"]):
    for split, ls, fill in [("testing", "-", col), ("validation", "--", "white")]:
        ens = [d(v, L, split=split) for L in LEADS]
        lo = [min(d(v, L, m, split) for m in SEEDS) for L in LEADS]
        hi = [max(d(v, L, m, split) for m in SEEDS) for L in LEADS]
        if split == "testing":
            ax.fill_between(LEADS, lo, hi, color=col, alpha=0.12, lw=0)
        ax.plot(LEADS, ens, color=col, ls=ls, marker=mk, ms=3, mfc=fill, lw=1,
                label=f"{lab}" if split == "testing" else None)
ax.plot([], [], color="k", ls="--", mfc="white", marker="o", ms=3, lw=1, label="validation (dashed)")
hb = [d(GROUPS[0], L, col="HSS_base") for L in LEADS]
ax.plot(LEADS, hb, color="k", ls=":", lw=0.9, label="HSS unshuffled (test)")
ax.set_xticks(LEADS); ax.set_xlabel("Lead time (h)", fontsize=6.5); ax.set_ylabel("Drop in HSS", fontsize=6.5)
ax.axhline(0, color="k", lw=0.5); ax.grid(alpha=0.3, lw=0.4); ax.tick_params(labelsize=6)
ax.legend(fontsize=5.5, frameon=False, loc="upper right", ncol=2, handlelength=1.6, columnspacing=0.8)
ax.set_xlim(-1, 25); ax.set_ylim(-0.03, 0.66)
fig.tight_layout(pad=0.2)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, "times.{}".format(ext)), dpi=300)

# validation-test agreement of all importance values (quoted in the text, no longer plotted)
p = pi.pivot_table(index=["model", "lead", "variable"], columns="split", values="drop_mean").reset_index()
r_all = np.corrcoef(p.testing, p.validation)[0, 1]

# ---------------- Fig. 5: where the evidence for fog lies (integrated gradients, ensemble) ----------------
XS = os.path.join(RUN, "xai_station_spatial")
APT = {"EICK": ("Cork", 51.8413, -8.4911), "EIKN": ("Knock", 53.9103, -8.8185)}
SPAN_LAT, SPAN_LON = 3.4, 5.6                  # prepare_base_case_data.py --patch_span_deg
SLEADS = [0, 6, 12]


def km_grid(st):
    _, la, lo = APT[st]
    lats = np.linspace(la + SPAN_LAT / 2, la - SPAN_LAT / 2, 32)
    lons = np.linspace(lo - SPAN_LON / 2, lo + SPAN_LON / 2, 32)
    LO, LA = np.meshgrid(lons, lats)
    return LO, LA, np.hypot((LA - la) * 111.2, (LO - lo) * 111.2 * np.cos(np.radians(la)))


share = {}
fig, axes = plt.subplots(2, 3, figsize=(3.45, 2.2))
for i, st in enumerate(APT):
    name, la, lo = APT[st]
    LO, LA, R = km_grid(st)
    for j, L in enumerate(SLEADS):
        z = np.load(os.path.join(XS, f"spatial_{L}h_w0.npz"))
        m = z[f"ig|{st}|fog|ensemble|total"]
        land = z[f"mask|{st}"]
        share[(st, L)] = (np.abs(m)[R <= 100].sum() / np.abs(m).sum(), np.abs(m)[land].sum() / np.abs(m).sum())
        ax = axes[i, j]
        v = np.abs(m).max()
        im = ax.imshow(m / v, cmap="RdBu_r", vmin=-1, vmax=1, origin="upper", interpolation="nearest",
                       extent=[lo - SPAN_LON / 2, lo + SPAN_LON / 2, la - SPAN_LAT / 2, la + SPAN_LAT / 2])
        ax.contour(LO, LA, land.astype(float), levels=[0.5], colors="k", linewidths=0.45)
        ax.contour(LO, LA, R, levels=[100], colors="#444444", linewidths=0.5, linestyles="--")
        ax.plot(lo, la, marker="*", ms=5, mfc="white", mec="k", mew=0.4)
        ax.set_aspect(1 / np.cos(np.radians(la)))
        ax.text(0.03, 0.04, f"{share[(st, L)][0] * 100:.0f}%", transform=ax.transAxes, fontsize=5.5,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.4)
        if i == 0:
            ax.set_title(f"{L} h", fontsize=6.8, pad=2)
        if j == 0:
            ax.set_ylabel(name, fontsize=6.5, labelpad=2)
cax = fig.add_axes([0.875, 0.06, 0.02, 0.84])
cb = fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
cb.ax.tick_params(labelsize=5.5, length=2); cb.outline.set_linewidth(0.4)
cb.set_label("IG / max |IG|   (red: towards fog)", fontsize=5.6, labelpad=1)
fig.subplots_adjust(left=0.06, right=0.86, top=0.92, bottom=0.02, wspace=0.05, hspace=0.06)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, "spatial.{}".format(ext)), dpi=300)

# ---------------- Table 3: per airport, both evaluation periods ----------------
si = pd.read_csv(os.path.join(XS, "station_importance_summary.csv"))
si = si[si.window == 0]
# check: the pooled values reproduce permutation_importance.py exactly
chk = si[(si.station == "all") & si.kind.isin(["group", "time"])].merge(
    pi, on=["lead", "split", "model", "variable"], suffixes=("", "_pi"))
assert len(chk) == len(pi) and (chk.drop_mean - chk.drop_mean_pi).abs().max() < 1e-9


def ds(var, L, st, split, model="ensemble"):
    q = si[(si.variable == var) & (si.lead == L) & (si.station == st) & (si.split == split)]
    if model == "min":
        return q[q.model.isin(SEEDS)].drop_mean.min()
    r = q[q.model == model]
    assert len(r) == 1
    return float(r.drop_mean.iloc[0])


def f2(x):
    return f"{x:.2f}".replace("0.", ".").replace("-.", "$-$.")


T3 = [("G3 Thermodynamic, 0\\,h", "G3 thermodynamic profile", 0, "ensemble"),
      ("G4 Moisture, micro., 0\\,h", "G4 moisture / microphysics", 0, "ensemble"),
      ("G1 Wind, 6\\,h (min.\\ seed)", "G1 wind", 6, "min"),
      ("G5 all cells, 6\\,h", "G5 sea surface", 6, "ensemble"),
      ("G5 land cells, 6\\,h", "G5 sea surface: land cells", 6, "ensemble"),
      ("G5 sea cells, 6\\,h", "G5 sea surface: sea cells", 6, "ensemble")]
print("\n% Table 3 rows (Cork test/val, Knock test/val)")
for lab, var, L, model in T3:
    print(f"{lab:<30} & " + " & ".join(f"{f2(ds(var, L, st, 'testing', model))}/{f2(ds(var, L, st, 'validation', model))}"
                                         for st in APT) + r" \\")
print("fog cases test/val:", {st: [int(si[(si.station == st) & (si.split == sp) & (si.lead == 6)].n_fog.iloc[0])
                                  for sp in ["testing", "validation"]] for st in APT})
print("share of |IG| within 100 km / over land:", {k: tuple(round(x, 2) for x in v) for k, v in share.items()})
print("area within 100 km:", {st: round((km_grid(st)[2] <= 100).mean(), 3) for st in APT})
ag = pd.read_csv(os.path.join(XS, "spatial_seed_agreement.csv"))
print("seed agreement (fog cases), mean r:\n",
      ag[ag.cases == "fog"].groupby(["method", "part", "lead"]).r.mean().unstack().round(2))

# ---------------- numbers quoted in the text ----------------
seeds = pi[pi.model.isin(SEEDS)]
print("r(validation, test) all:", round(r_all, 3), "n", len(p))
e = p[p.model == "ensemble"]; print("r ensemble:", round(np.corrcoef(e.testing, e.validation)[0, 1], 3))
print("repeat sd median / max:", round(pi.drop_sd.median(), 3), round(pi.drop_sd.max(), 3))
print("min over seeds:\n", seeds.groupby(["split", "variable", "lead"]).drop_mean.min().unstack().round(3))
print("saved figures: scheme, heatmap, seeds, times, spatial")
