"""One-page note for Kyle Lee (Met Eireann): FogNet combined with the METAR fog observation at the issue time."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image
from PIL import Image as PILImage

REPO = r"C:\Users\debji\OneDrive\Desktop\PHD WORK\Fog_Forecasting_AIMSIR"
CD = os.path.join(REPO, "base_case_output", "Combination_obs_20261201")
PDF = os.path.join(REPO, "reports", "FogNet_plus_observation_note_2026-12-01.pdf")
FIG = os.path.join(REPO, "reports", "book_figures", "combination_obs.png")
LEADS = [3, 6, 12]
C = pd.read_csv(os.path.join(CD, "combination.csv"))
K = pd.read_csv(os.path.join(CD, "combination_coefficients.csv"))


def r(L, split, q):
    return C[(C.lead == L) & (C.split == split) & (C.quantity == q)].iloc[0]


def ci(x):
    s = f"{x.HSS:+.3f} [{x.ci_low:+.2f}, {x.ci_high:+.2f}]"
    return f"<b>{s}</b>" if x.ci_low > 0 or x.ci_high < 0 else s


def k(L, model="Combination"):
    return K[(K.lead == L) & (K.model == model)].iloc[0]


# figure: HSS of the three forecasts on identical samples, validation and test
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3), sharey=True)
for ax, split, title in [(axes[0], "validation", "Validation (2018, 2020)"), (axes[1], "testing", "Test (2022)")]:
    for i, (q, col, lab) in enumerate([("Persistence", "#3c9a5f", "Persistence"), ("FogNet ensemble", "#123a6b", "FogNet ensemble"),
                                       ("Combination", "#c0392b", "FogNet + observation at t")]):
        x = [L + (i - 1) * 0.5 for L in LEADS]
        rows = [r(L, split, q) for L in LEADS]
        ax.bar(x, [v.HSS for v in rows], width=0.5, color=col, alpha=0.85, label=lab,
               yerr=[[v.HSS - v.ci_low for v in rows], [v.ci_high - v.HSS for v in rows]], capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(LEADS); ax.set_xticklabels([f"+{L} h" for L in LEADS]); ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3, axis="y"); ax.tick_params(labelsize=8); ax.axhline(0, color="k", lw=0.6)
axes[0].set_ylabel("HSS", fontsize=8.5)
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(FIG, dpi=220); plt.close(fig)

ss = getSampleStyleSheet()
NAVY = colors.HexColor("#1d3d5c")
T = ParagraphStyle("T", parent=ss["Title"], fontSize=14, leading=18, textColor=NAVY, spaceAfter=0)
SUB = ParagraphStyle("SUB", parent=ss["BodyText"], fontSize=8.8, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=5)
H1 = ParagraphStyle("H1", parent=ss["Heading2"], fontSize=10.8, textColor=NAVY, spaceBefore=4, spaceAfter=1.5)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=8.7, leading=11.4, spaceAfter=2)
BUL = ParagraphStyle("BUL", parent=B, leftIndent=11, bulletIndent=2, spaceAfter=1.5)
CAP = ParagraphStyle("CAP", parent=B, fontSize=7.5, leading=9.4, textColor=colors.HexColor("#555555"), spaceAfter=4)
CELL = ParagraphStyle("CELL", parent=B, fontSize=7.6, leading=9.2, spaceAfter=0)
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold")
W = A4[0] - 3.0 * cm


def P(t, s=B): return Paragraph(t, s)
def bullets(items): return [Paragraph(t, BUL, bulletText="•") for t in items]


def table(rows, widths):
    data = [[Paragraph(str(c), CELLB if i == 0 else CELL) for c in row] for i, row in enumerate(rows)]
    t = Table(data, colWidths=widths)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c7ccd1")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
          ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
          ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3ebf3"))]
    for i in range(2, len(rows), 2):
        st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f6f8fa")))
    t.setStyle(TableStyle(st)); return t


box = ParagraphStyle("box", parent=B, backColor=colors.HexColor("#eef3f9"), borderColor=colors.HexColor("#2a6fb0"),
                     borderWidth=0.9, borderPadding=5, spaceBefore=2, spaceAfter=6)
v3, t3 = r(3, "validation", "Combination - FogNet ensemble"), r(3, "testing", "Combination - FogNet ensemble")
story = [P("FogNet combined with the fog observation at the issue time", T),
         P("Follow-up to the +3/+6/+12 h summary &nbsp;·&nbsp; Debjit Majumder &nbsp;·&nbsp; 1 December 2026", SUB),
         P("<b>Short answer.</b> Adding the METAR fog state at the issue time to FogNet helps at +3 h on the validation "
           f"years (HSS {r(3, 'validation', 'FogNet ensemble').HSS:.2f} → {r(3, 'validation', 'Combination').HSS:.2f}, "
           f"interval excluding zero) but not on the test year 2022 ({r(3, 'testing', 'FogNet ensemble').HSS:.2f} → "
           f"{r(3, 'testing', 'Combination').HSS:.2f}). At +6 and +12 h it adds almost nothing. The evidence is suggestive, "
           "not conclusive; I suggest keeping it out of the IGARSS paper and revisiting it with more test years.", box)]

story.append(P("What was done", H1))
story += bullets([
    "A logistic regression of fog at t + lead on two inputs: FogNet's ensemble fog probability (as log-odds) and whether "
    "fog was observed at the issue time t (0/1). Fitted on the training years, with the decision threshold chosen to "
    "maximise HSS on the training years, as for every other forecast. FogNet itself is not retrained.",
    "Scored against the FogNet ensemble and persistence on identical samples: those with a METAR report at t (persistence "
    "needs it). Paired day-block bootstrap, 2000 resamples, 95% intervals.",
    "Check: because FogNet's training-year probabilities are in-sample, the combination was also fitted on the "
    "validation years and scored on 2022 (last row of Table 1 per lead).",
])

story.append(P("Results", H1))
rows = [["Lead", "Split", "Fog cases", "Persistence", "FogNet ensemble", "FogNet + obs.", "Combination − FogNet",
         "Combination − persistence"]]
for L in LEADS:
    for split, lab in [("validation", "Validation"), ("testing", "Test")]:
        rows.append([f"+{L} h" if split == "validation" else "", lab, str(int(r(L, split, "Persistence").fog)),
                     f"{r(L, split, 'Persistence').HSS:.3f}", f"{r(L, split, 'FogNet ensemble').HSS:.3f}",
                     f"{r(L, split, 'Combination').HSS:.3f}", ci(r(L, split, "Combination - FogNet ensemble")),
                     ci(r(L, split, "Combination - Persistence"))])
    q = "Combination (fitted on validation)"
    rows.append(["", "Test, fit on val.", "", "", "", f"{r(L, 'testing', q).HSS:.3f}", ci(r(L, "testing", f"{q} - FogNet ensemble")),
                 ci(r(L, "testing", f"{q} - Persistence"))])
story.append(table(rows, [1.0 * cm, 2.3 * cm, 1.4 * cm, 1.95 * cm, 2.0 * cm, 1.8 * cm] + [(W - 10.45 * cm) / 2] * 2))
story.append(P("Table 1. HSS (Cork and Knock pooled, one threshold) on samples with an observation at t, with the paired "
               "differences and 95% intervals; bold: interval excludes zero. FogNet's HSS here differs slightly from the "
               "summary, which used all samples.", CAP))
w, h = PILImage.open(FIG).size
story.append(Image(FIG, width=0.74 * W, height=0.74 * W * h / w))
story.append(P("Figure 1. HSS of the three forecasts on identical samples (error bars: 95% intervals).", CAP))

story.append(P("What it means", H1))
story += bullets([
    f"<b>+3 h, validation:</b> the combination beats FogNet by {v3.HSS:+.3f} [{v3.ci_low:+.2f}, {v3.ci_high:+.2f}] and "
    f"persistence by {r(3, 'validation', 'Combination - Persistence').HSS:+.3f} (interval just reaching zero), with more "
    f"hits ({int(r(3, 'validation', 'Combination').hits)} vs {int(r(3, 'validation', 'FogNet ensemble').hits)} and "
    f"{int(r(3, 'validation', 'Persistence').hits)}) of {int(r(3, 'validation', 'Persistence').fog)} fog cases.",
    f"<b>+3 h, test:</b> all three are within 0.02 ({t3.HSS:+.3f} [{t3.ci_low:+.2f}, {t3.ci_high:+.2f}] vs FogNet). "
    f"With only {int(r(3, 'testing', 'Persistence').fog)} fog cases in 2022 the test year cannot separate them; "
    "the validation years (four times as many fog cases) favour the combination.",
    f"<b>The observation's weight falls with lead time</b> ({k(3).coef_obs_t:.1f}, {k(6).coef_obs_t:.1f}, "
    f"{k(12).coef_obs_t:.1f} at +3, +6, +12 h, against about {k(6).coef_logit_fognet:.1f} for FogNet's log-odds): fog "
    "seen now says less the further ahead one looks, and by +6 h FogNet already carries what it contains.",
    "<b>Suggestion:</b> report FogNet alone in the IGARSS paper (as agreed), and mention the combination only as future "
    "work. A leave-one-year-out evaluation (each of the 12 years as test year in turn) would settle whether the +3 h gain "
    "is real; it needs retraining and fits after the IGARSS submission.",
])


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.2); c.setFillColor(colors.HexColor("#777777"))
    c.drawString(1.5 * cm, 0.9 * cm, "FogNet + observation at t - note, 1 December 2026")
    c.restoreState()


SimpleDocTemplate(PDF, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.1 * cm, bottomMargin=1.3 * cm,
                  title="FogNet combined with the fog observation at t", author="Debjit Majumder").build(
    story, onFirstPage=footer, onLaterPages=footer)
print("PDF:", PDF)
