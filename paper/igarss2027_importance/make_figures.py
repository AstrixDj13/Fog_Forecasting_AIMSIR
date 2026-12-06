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

# ---------------- Fig. 4: input-time importance against lead time ----------------
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.1, 1.85), gridspec_kw={"width_ratios": [2.6, 1]})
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
ax.legend(fontsize=5.8, frameon=False, loc="upper right", ncol=2, handlelength=1.6)
ax.set_xlim(-1, 25); ax.set_ylim(-0.03, 0.62)
ax.set_title("(a) Input times (shading: range of the three seeds, test)", fontsize=6.8)

# ---------------- Fig. 5: validation vs test agreement of all importance values ----------------
p = pi.pivot_table(index=["model", "lead", "variable"], columns="split", values="drop_mean").reset_index()
r_all = np.corrcoef(p.testing, p.validation)[0, 1]
ax = ax2
for kind, col, mk, lab in [("group", "#c0392b", "o", "groups"), ("time", "#123a6b", "s", "input times")]:
    q = p[p.variable.str.startswith("G") == (kind == "group")]
    ax.scatter(q.validation, q.testing, s=6, color=col, marker=mk, lw=0, alpha=0.8, label=lab)
ax.plot([-0.05, 0.5], [-0.05, 0.5], color="k", lw=0.5, ls="--")
ax.set_xlim(-0.05, 0.5); ax.set_ylim(-0.05, 0.5)
ax.set_xlabel("Drop, validation", fontsize=6); ax.set_ylabel("Drop, test", fontsize=6)
ax.text(0.0, 0.44, f"r = {r_all:.2f}\n(n = {len(p)})", fontsize=5.8)
ax.legend(fontsize=5.2, frameon=False, loc="lower right", handletextpad=0.2)
ax.tick_params(labelsize=5.5); ax.set_title("(b) Validation against test", fontsize=6.8)
fig.tight_layout(pad=0.2, w_pad=1.0)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, "times.{}".format(ext)), dpi=300)

# ---------------- numbers quoted in the text ----------------
seeds = pi[pi.model.isin(SEEDS)]
print("r(validation, test) all:", round(r_all, 3), "n", len(p))
e = p[p.model == "ensemble"]; print("r ensemble:", round(np.corrcoef(e.testing, e.validation)[0, 1], 3))
print("repeat sd median / max:", round(pi.drop_sd.median(), 3), round(pi.drop_sd.max(), 3))
print("min over seeds:\n", seeds.groupby(["split", "variable", "lead"]).drop_mean.min().unstack().round(3))
print("saved figures: scheme, heatmap, seeds, times")
