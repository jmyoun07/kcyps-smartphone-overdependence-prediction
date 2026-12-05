"""Redraw Figure 2, the held-out ROC curves, at print resolution.

The submitted image is 1,200 px wide, about 185 dpi across the printed width, below
the 300 dpi the Guide for Authors asks for. Nothing about the figure changes except
its resolution and the classifier names, which now match the text: the curves come
from the same frozen held-out predictions (pipeline/01_data/test_predictions.csv),
so every AUROC printed in the legend is the value reported in Table 3.

Writes revision_R1/figures/Figure2_ROC_v2.png.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUNDLE = os.path.join(os.path.dirname(ROOT), "pipeline")
OUT = os.path.join(ROOT, "figures", "Figure2_ROC_v2.png")
sys.path.insert(0, HERE)
import revnumbers as NB  # noqa: E402

df = pd.read_csv(os.path.join(BUNDLE, "01_data", "test_predictions.csv"))
y = df["y_true"].astype(int).values
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(7.0, 6.0))
for clf in NB.CLFS:
    fpr, tpr, _ = roc_curve(y, df[clf].values)
    name = NB.PRETTY[clf].replace("Logistic Regression", "logistic regression")
    ax.plot(fpr, tpr, lw=1.6,
            label=f"{name} (AUROC = {roc_auc_score(y, df[clf]):.3f})")
ax.plot([0, 1], [0, 1], ls="--", lw=1.1, color="0.5")
ax.set_xlabel("False positive rate (1 - specificity)")
ax.set_ylabel("True positive rate (sensitivity)")
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.02)
ax.grid(alpha=0.25, lw=0.6)
ax.legend(loc="lower right", frameon=True, fontsize=10)
fig.tight_layout()
fig.savefig(OUT, dpi=400)
plt.close(fig)
print(f"written: {OUT}")
for clf in NB.CLFS:
    print(f"  {NB.PRETTY[clf]:<30s} AUROC {roc_auc_score(y, df[clf]):.3f}")
