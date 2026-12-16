"""Supervisor update, 14 December 2026: work since 7 December (workbench fixed, per-airport / land-sea /
spatial analyses run, bug found and fixed, paper 2 updated, independent of paper 1 and cut to 4 pages)."""
import os

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Table, TableStyle

REPO = r"C:\Users\debji\OneDrive\Desktop\PHD WORK\Fog_Forecasting_AIMSIR"
PDF = os.path.join(REPO, "reports", "FogNet_ERA5_update_2026-12-14.pdf")
FIG = os.path.join(REPO, "paper", "igarss2027_importance", "figures", "spatial.png")

ss = getSampleStyleSheet()
NAVY = colors.HexColor("#1d3d5c")
T = ParagraphStyle("T", parent=ss["Title"], fontSize=15.5, leading=19, textColor=NAVY, spaceAfter=1)
SUB = ParagraphStyle("SUB", parent=ss["BodyText"], fontSize=9, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=5)
H1 = ParagraphStyle("H1", parent=ss["Heading2"], fontSize=11.5, textColor=NAVY, spaceBefore=5, spaceAfter=2)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=8.9, leading=11.6, spaceAfter=2)
BUL = ParagraphStyle("BUL", parent=B, leftIndent=11, bulletIndent=2, spaceAfter=1)
CAP = ParagraphStyle("CAP", parent=B, fontSize=7.6, leading=9.4, textColor=colors.HexColor("#555555"), spaceAfter=3)
CELL = ParagraphStyle("CELL", parent=B, fontSize=7.8, leading=9.4, spaceAfter=0)
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold")
W = A4[0] - 3.0 * cm


def P(t, s=B): return Paragraph(t, s)
def bullets(items): return [Paragraph(t, BUL, bulletText="•") for t in items]


def box(text, bg="#eef3f9", border="#2a6fb0"):
    st = ParagraphStyle("box", parent=B, backColor=colors.HexColor(bg), borderColor=colors.HexColor(border),
                        borderWidth=0.9, borderPadding=5, spaceBefore=3, spaceAfter=8)
    return Paragraph(text, st)


def table(rows, widths):
    data = [[Paragraph(str(c), CELLB if i == 0 or j == 0 else CELL) for j, c in enumerate(r)] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c7ccd1")),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3ebf3")),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
    return t



story = [P("FogNet on ERA5: paper 2 analyses complete, both IGARSS drafts ready for review", T),
         P("Work since 7 December &nbsp;·&nbsp; Debjit Majumder &nbsp;·&nbsp; PhD meeting, 14 December 2026", SUB)]

story.append(box(
    "<b>Summary.</b><br/>"
    "• <b>The GPU workbench works again.</b> The CUDA 13 libraries were replaced by the CUDA 12 set PyTorch needs; "
    "cuDNN passes its test.<br/>"
    "• <b>The three new analyses for paper 2 have run</b> on the real data: importance per airport, the land/sea split of the "
    "sea-surface group, and spatial attribution maps.<br/>"
    "• <b>A bug in the new script was found and fixed</b> before any result was used; after the fix it reproduces paper 2's "
    "pooled importance values exactly (all 32).<br/>"
    "• <b>Paper 2 updated</b> with the new results (one table, one figure), rewritten to stand on its own without paper 1 "
    "(Michela's comment), cut back to 4 pages, funding statement added.<br/>"
    "• <b>Every experiment planned for IGARSS is done.</b> Both drafts are ready for your feedback; deadline 11 January 2027."))

# 1. Workbench
story.append(P("1. GPU workbench repaired (7–8 Dec)", H1))
story += bullets([
    "The exact CUDA 12 NVIDIA packages were reinstalled from PyPI (<font face='Courier'>--index-url "
    "https://pypi.org/simple</font>). A one-layer test now runs with cuDNN 9.19, the version PyTorch 2.11+cu128 expects.",
    "Lesson: any <font face='Courier'>pip install</font> on the pod must name PyPI explicitly; the pod's default Red Hat "
    "index serves CUDA 13 packages, which the node's driver (575, CUDA ≤ 12.9) cannot run. The question of telling IT "
    "about the mismatch is still open."])

# 2. Runs and bug
story.append(P("2. New analyses run; one bug found and fixed (8–12 Dec)", H1))
story += bullets([
    "First run of <font face='Courier'>xai_station_spatial.py</font> (6.3 h, H100 slice): unshuffled HSS matched "
    "<font face='Courier'>train.py</font> for every seed, airport and period; land–sea mask agrees with the coastline on "
    "96 % (Cork) and 94 % (Knock) of cells.",
    "Check failed: in its ensemble table every predictor group had the same drop. Cause: the shuffled predictions were "
    "stored without the group's index, so each group's ensemble value was the last group's. Per-seed values and the maps "
    "were not affected. Fixed, verified on synthetic data (zero difference from <font face='Courier'>permutation_importance.py</font>), "
    "and the importance part rerun (4.9 h). All 32 pooled ensemble values now equal those already in paper 2."])

# 3. Findings
story.append(P("3. What the new analyses show", H1))
story.append(P("Only findings that hold on both the test year (2022) and the validation years (2018, 2020) are used; "
               "single-period differences between the airports are treated as noise (41 and 55 test fog cases).", B))
story += bullets([
    "<b>Per airport</b>: the paper's reading holds at each airport separately. At 0 h both rely on the thermodynamic "
    "profile and moisture/microphysics groups to the same degree, and the split between seeds (one seed uses moisture, "
    "two use the profile) appears at each airport, so it is not an artefact of pooling. Wind is needed by every seed at "
    "both airports at 6 h (smallest drop over seeds 0.09–0.13).",
    "<b>Land/sea split of the sea-surface group (6 h)</b>: at Knock the group acts through its <b>land</b> cells (drop "
    "0.13 test, 0.11 validation; sea cells 0.05, 0.04), supporting the reading that it is land skin temperature, i.e. "
    "night-time cooling. At Cork land and sea count about equally (0.05 each).",
    "<b>Spatial maps</b> (Integrated Gradients, checked with occlusion, fog cases): the evidence is concentrated near the "
    "airport at 0 h (34–35 % of the attribution within 100 km, which is 20 % of the patch) and spreads out at 6 h "
    "(24–25 %). At Knock 60–81 % of it lies over land (49 % of the patch). The seeds' maps agree closely for wind "
    "(r = 0.69–0.95) but not for moisture (r ≤ 0.34): the seeds read different saturation variables in the same places."])
w, h = PILImage.open(FIG).size
fw = 11.5 * cm
story.append(KeepTogether([Image(FIG, width=fw, height=fw * h / w),
                           P("Figure 1. Paper 2, Fig. 5: ensemble Integrated Gradients on fog cases at Cork (top) and Knock "
                             "(bottom), 0, 6 and 12 h; red pushes towards fog. Dashed circle: 100 km.", CAP)]))

# 4. Paper 2
story.append(P("4. Paper 2 updated (\"What Drives Deep-Learning Fog Forecasts at Irish Airports?\")", H1))
story += bullets([
    "<b>New</b>: per-airport scoring, land/sea mask and IG/occlusion in the method; Table 3 (per airport, test/validation); "
    "subsection <i>Where the evidence lies</i> with the spatial figure; Discussion and Conclusion updated.",
    "<b>Independent of paper 1</b> (Michela): removed the claim that FogNet outperforms the station references (paper 1's "
    "result) and the reference to paper 1's climatology; paper 2 now gives its own numbers (e.g. 06 UTC holds 41 % of Cork's "
    "and 64 % of Knock's training fog cases). Shared wording with paper 1 reduced to 1.7 % of the text (facts such as the "
    "label definition).",
    "<b>Length</b>: cut by about 600 words in Introduction, Data and Discussion, leaving Method and Results intact; "
    "Table I moved off page 1; funding statement (Grant Aid Agreement No. 2023-28) in the title footnote.",
    "Supervisor name corrected to Bertolotto in both papers."])

# 5. Status
story.append(P("5. Status of both papers and open items", H1))
story.append(table([
    ["Item", "Paper", "Who"],
    ["Feedback on the full drafts", "1 and 2", "supervisors"],
    ["AI-use disclosure statement (IEEE requires one)", "1 and 2", "supervisors to agree"],
    ["Funding statement in the title footnote (text already in paper 2)", "1", "me, one line"],
    ["Met Éireann citation for the fog climatology; airport elevations", "1", "Kyle"],
    ["Make the GitHub repository public before submission", "1 and 2", "me"],
    ["Confirm page count on Overleaf after the latest cuts", "2", "me"],
], [W * 0.66, W * 0.14, W * 0.20]))

doc = SimpleDocTemplate(PDF, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.3 * cm,
                        bottomMargin=1.3 * cm, title="FogNet on ERA5 - update 14 December 2026", author="Debjit Majumder")
doc.build(story)
print("wrote", PDF)
