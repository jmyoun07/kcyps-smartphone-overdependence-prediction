"""Figures 4 and 5 with corrected construct labels (minor comment 9).

Nothing about the SHAP analysis changes; only the names shown to the reader do.

  Figure 4  Redrawn from the frozen aggregated values of the submitted analysis
            (pipeline/03_results/shap_top25_xgboost_aggregated_filtered.csv), so
            every bar is the submitted value, with revnumbers.lab() names and the
            number of items in each group.
  Figure 5  The per-sample SHAP values of the submitted run were not saved and a refit
            under current library versions differs slightly (leading group 0.631
            against 0.641), so the plotted points are those of the submitted figure:
            the base image is the archived 2,338-px render of it
            (pipeline/04_figures/source_highres), which matches the submitted
            1,199-px image pixel for pixel once rescaled, and only the label column
            is replaced. Working from the archived render puts the supplementary
            artwork above the 300 dpi the Guide for Authors asks for.

Writes revision_R1/figures/Figure4_SHAP_bar_v2.png and Figure5_SHAP_beeswarm_v2.png.
"""
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
ROOT = os.path.dirname(REV)
BUNDLE = os.path.join(ROOT, "pipeline")
FIG = os.path.join(REV, "figures")
sys.path.insert(0, os.path.join(BUNDLE, "02_code"))
sys.path.insert(0, HERE)
import _paths
import revnumbers as NB
from grouped_shap_audit_labels import group_of

df = _paths.load_transitions()
feat = [c for c in df.columns if c not in {"ID", "WAVE", "TRANSITION", "y"}]
n_items = defaultdict(int)
for c in feat:
    g = group_of(c)
    if g is not None:
        n_items[g] += 1


def disp(g):
    k = n_items[g]
    return f"{NB.lab(g)} ({k})" if k > 1 else NB.lab(g)


# ---- Figure 4 ----
AGG = pd.read_csv(os.path.join(BUNDLE, "03_results",
                               "shap_top25_xgboost_aggregated_filtered.csv"),
                  encoding="utf-8-sig", index_col=0).iloc[:, 0]
top = AGG.head(15)
plt.rcParams.update({"font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(10, 9.5))
yp = list(range(len(top)))[::-1]
plt.barh(yp, top.values, color="#3B75AF")
plt.yticks(yp, [disp(g) for g in top.index], fontsize=10)
plt.xlabel("Mean |SHAP value| (aggregated within scale)")
plt.tight_layout()
os.makedirs(FIG, exist_ok=True)
plt.savefig(os.path.join(FIG, "Figure4_SHAP_bar_v2.png"), dpi=300, bbox_inches="tight",
            facecolor="white")
plt.close()

# ---- Figure 5: replace the label column of the submitted image ----
ORDER5 = ["Parental mediation", "Psychological well-being", "Smartphone use",
          "Parenting stress", "Time use", "Family relationship", "Device access",
          "Aggression", "Parent school involvement", "Self-control",
          "School engagement", "Father age", "Social anxiety", "After-school activity",
          "Career orientation"]            # top to bottom, as printed in the submitted image
src = Image.open(os.path.join(ROOT, "pipeline", "04_figures", "source_highres",
                              "Figure5_SHAP_beeswarm_300dpi.png")).convert("RGBA")
bg = Image.new("RGBA", src.size, (255, 255, 255, 255))
bg.alpha_composite(src)
img = bg.convert("RGB")
a = np.asarray(img).astype(int)
dark = a.sum(axis=2) < 600
W, H = img.size
S = W / 1199.0                   # the geometry below was read off the 1,199-px render
col = dark[:int(1030 * S)].sum(axis=0)
x_gap = next(x for x in range(int(300 * S), int(480 * S))
             if col[x] == 0)                                  # end of the label column
rows, inrun = [], False
for yy, v in enumerate(dark[:int(1040 * S), :x_gap].sum(axis=1)):
    if v > 0 and not inrun:
        s, inrun = yy, True
    if v == 0 and inrun:
        rows.append((s, yy))
        inrun = False
assert len(rows) == len(ORDER5), rows
font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), round(27 * S))
labels = [disp(g) for g in ORDER5]
meas = ImageDraw.Draw(img)
width = max(meas.textbbox((0, 0), t, font=font)[2] for t in labels)
L = width + round(40 * S)
out = Image.new("RGB", (W - x_gap + L, H), "white")
out.paste(img.crop((x_gap, 0, W, H)), (L, 0))
dr = ImageDraw.Draw(out)
for (y0, y1), t in zip(rows, labels):
    dr.text((L - round(12 * S), (y0 + y1) / 2), t, font=font, fill=(51, 51, 51),
            anchor="rm")
out.save(os.path.join(FIG, "Figure5_SHAP_beeswarm_v2.png"), dpi=(300, 300))

print("Figure 4 rows:")
for g in top.index:
    print(f"  {disp(g):<50} {AGG[g]:.4f}")
print("Figure 5 rows:", "; ".join(labels))
print(f"written: {FIG}")
