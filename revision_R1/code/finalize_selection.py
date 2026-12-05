"""Recompute the development-set selection summary under the final rule.

The first draft of selection_repeated_cv.py broke near-ties in mean fold AUROC by
mean fold F1-score at the fold-specific F1-optimal threshold. That tie-break is
inconsistent with the argument made elsewhere in this revision, namely that a
threshold-dependent metric cannot rank classifiers whose F1-optimal thresholds
differ. It also required two arbitrary choices, a tie margin and a tie-break
metric, rather than one.

The final rule is therefore the simplest defensible one:

    primary model = the classifier with the highest mean fold AUROC across the
                    15 folds of the repeated grouped cross-validation.

AUROC is the sole criterion because it is threshold-free and comparable across
classifiers. Mean fold PR-AUC and mean fold F1-score are retained in the output as
descriptive columns only. The separation between the leading classifiers is
reported alongside the standard error of the mean fold AUROC, so that a reader can
see directly how weakly the designation is supported.

This script reads selection_repeated_cv_folds.csv, which contains every fold, and
rewrites selection_repeated_cv.csv. No model is refitted.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
BUNDLE = os.path.join(os.path.dirname(REV), "pipeline")
RES = os.environ.get("REV_RESULTS", os.path.join(REV, "results"))
CLFS = ["XGBoost", "LightGBM", "CatBoost", "RandomForest", "ExtraTrees", "LogRegEN"]
PRETTY = {"XGBoost": "XGBoost", "LightGBM": "LightGBM", "CatBoost": "CatBoost",
          "RandomForest": "Random Forest", "ExtraTrees": "Extra Trees",
          "LogRegEN": "Elastic-net Logistic Regression"}

F = pd.read_csv(os.path.join(RES, "selection_repeated_cv_folds.csv"))
prev = pd.read_csv(os.path.join(RES, "selection_repeated_cv.csv"))
thr_prev = prev.set_index("classifier")["prespecified_threshold_rep1"].to_dict()
# The first draft recorded the repeat-1 out-of-fold threshold only for the model it
# selected. For any other model, fall back to the threshold frozen in the submitted
# analysis, which came from the same procedure (5-fold out-of-fold on the development
# set, seed 42) and is the value the reported test metrics were computed at.
FROZEN = json.load(open(os.path.join(BUNDLE, "03_results", "thresholds.json")))

wide = F.pivot_table(index=["repeat", "fold"], columns="classifier", values="AUROC")
best_per_fold = wide.idxmax(axis=1).value_counts()
ranks = wide.rank(axis=1, ascending=False).mean()

rows = []
for c in CLFS:
    f = F[F.classifier == c]
    rows.append(dict(
        classifier=c, pretty=PRETTY[c],
        mean_AUROC=f.AUROC.mean(), sd_AUROC=f.AUROC.std(ddof=1),
        se_AUROC=f.AUROC.std(ddof=1) / np.sqrt(len(f)),
        min_AUROC=f.AUROC.min(), max_AUROC=f.AUROC.max(),
        mean_PR_AUC=f.PR_AUC.mean(),
        mean_fold_F1=f.F1_at_fold_optimal_threshold.mean(),
        folds_ranked_first=int(best_per_fold.get(c, 0)),
        mean_rank=float(ranks[c]),
    ))
S = pd.DataFrame(rows).sort_values("mean_AUROC", ascending=False).reset_index(drop=True)

selected = S.classifier.iloc[0]
runner = S.classifier.iloc[1]
margin = S.mean_AUROC.iloc[0] - S.mean_AUROC.iloc[1]
se_sel = S.se_AUROC.iloc[0]

for c in CLFS:
    d = wide[selected] - wide[c]
    S.loc[S.classifier == c, "paired_diff_vs_selected"] = d.mean()
    S.loc[S.classifier == c, "paired_diff_lo"] = d.mean() - 1.96 * d.sem()
    S.loc[S.classifier == c, "paired_diff_hi"] = d.mean() + 1.96 * d.sem()

S["selected"] = S.classifier == selected
# Always report the threshold frozen in the primary analysis: it comes from the same
# procedure as repeat 1 (5-fold out-of-fold on the development set, seed 42) and is the
# value at which every reported threshold-dependent metric was computed, so quoting a
# freshly recomputed value would create a mismatch with Table 3.
thr_sel = FROZEN[selected]
thr_src = ("F1-optimal on the development out-of-fold predictions, as frozen in the "
           "primary analysis")
S["prespecified_threshold_rep1"] = np.where(S.classifier == selected, thr_sel, np.nan)
S["threshold_source"] = np.where(S.classifier == selected, thr_src, "")
S["margin_over_runner_up"] = np.where(S.classifier == selected, margin, np.nan)

print("=" * 78)
print("FINAL SELECTION RULE: highest mean fold AUROC, no tie-break")
print("=" * 78)
print(S[["pretty", "mean_AUROC", "sd_AUROC", "se_AUROC", "mean_PR_AUC",
         "mean_fold_F1", "folds_ranked_first", "mean_rank"]]
      .to_string(index=False, float_format="%.4f"))
print(f"\nselected: {PRETTY[selected]}")
print(f"margin over {PRETTY[runner]}: {margin:.4f}   "
      f"standard error of the mean fold AUROC: {se_sel:.4f}")
print("the margin is "
      + ("smaller" if margin < se_sel else "larger")
      + " than one standard error, so the designation among the leading classifiers "
        "is reported as weakly supported")
n_within = int((S.mean_AUROC >= S.mean_AUROC.iloc[0] - se_sel).sum())
print(f"classifiers within one standard error of the best mean AUROC: {n_within}")
print("\nfor reference, the threshold-dependent tie-break of the first draft would "
      "have chosen: "
      + PRETTY[S[S.mean_AUROC >= S.mean_AUROC.iloc[0] - 0.005]
               .sort_values("mean_fold_F1", ascending=False).classifier.iloc[0]])

S.to_csv(os.path.join(RES, "selection_repeated_cv.csv"), index=False, encoding="utf-8")
print(f"\nwritten: {os.path.join(RES, 'selection_repeated_cv.csv')}")
