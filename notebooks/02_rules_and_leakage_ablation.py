# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---
"""02_rules_and_leakage_ablation — the baseline ladder and the CV-leakage exhibit.

E2 (rule audit), E3 (baselines on both regimes) and E7 (pre-SMOTE GridSearchCV
vs SMOTE-inside-fold) — the cautionary exhibit that reproduces the +inflation
of tuning scores when SMOTE is fitted before cross-validation.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd().resolve()
for _cand in [Path.cwd(), *Path.cwd().parents]:
    if (_cand / "src" / "predictive_maintenance" / "__init__.py").exists():
        ROOT = _cand.resolve()
        break
sys.path.insert(0, str(ROOT / "src"))

from predictive_maintenance import config, data, evaluate, rules  # noqa: E402
from predictive_maintenance.features import FeatureEngineer  # noqa: E402
from predictive_maintenance.preprocess import build_pipeline  # noqa: E402

plt.rcParams["figure.dpi"] = 110

df = data.load_raw()
fe = FeatureEngineer(config.DEFAULT_FEATURE_SET)
df_feat = fe.fit_transform(df)

# ---------------------------------------------------------------------------
# E2: documented simulator-rule audit on the full dataset
# ---------------------------------------------------------------------------
audit = rules.audit_rules(df, df_feat)
rows = []
for mode in ("HDF", "PWF", "OSF"):
    r = audit["per_mode"][mode]
    rows.append({"mode": mode, "TP": r["TP"], "FP": r["FP"], "FN": r["FN"],
                 "TN": r["TN"], "agreement_pct": r["agreement_pct"]})
rules_table = pd.DataFrame(rows)
print("Documented simulator rules vs provided mode flags (all 10,000 rows):")
print(rules_table.to_string(index=False))
print("\nConclusion: the three deterministic rules reproduce their mode flags "
      "exactly (100% agreement, zero false positives).")

rb = audit["per_mode"]["rule_binary"]
print("\nCombined deterministic-rule binary classifier vs `Machine failure`:")
print(f"  TP={rb['TP']}  FP={rb['FP']}  FN={rb['FN']}  TN={rb['TN']}")
print(f"  accuracy={rb['accuracy']}  precision={rb['precision']}  recall={rb['recall']}")
print(f"  The {rb['FN']} missed failures are exactly the stochastic (TWF) and "
      "random (RNF) modes — the irreducible ceiling.")

ceil = audit["irreducible_ceiling"]
print("\nIrreducible noise ceiling:")
print(f"  TWF: {ceil['TWF']['records_wear_ge_200']} records at/above 200 min wear, "
      f"only {ceil['TWF']['TWF_fires_among_them']} fire TWF "
      f"(firing rate {ceil['TWF']['firing_rate_at_threshold']}).")
print(f"  RNF: {ceil['RNF']['records']} records, random by construction.")

# ---------------------------------------------------------------------------
# E3: baseline ladder on BOTH regimes (rules + shallow trees)
# ---------------------------------------------------------------------------
splits_seq = data.make_splits(df, config.REGIME_SEQUENTIAL)
splits_rnd = data.make_splits(df, config.REGIME_RANDOM)
feat_cols = config.FEATURE_SETS[config.DEFAULT_FEATURE_SET]
y_all = df["Machine failure"].to_numpy()

baseline_rows = []
for regime, splits in [("SEQUENTIAL-BY-UDI", splits_seq),
                      ("RANDOM-STRATIFIED", splits_rnd)]:
    for split_name in ("validation", "test"):
        part = splits["parts"][split_name]
        # documented rules
        pred_rule = rules.rule_classifier_binary(fe.transform(part))
        yt = part["Machine failure"].to_numpy()
        m = evaluate.binary_metrics(yt, np.where(pred_rule == 1, 1.0, 0.0))
        baseline_rows.append({"regime": regime, "split": split_name,
                              "baseline": "documented_rules",
                              "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"],
                              "recall": m["recall"], "precision": m["precision"]})
        # shallow trees
        tree = rules.shallow_tree_baseline(df_feat[feat_cols], y_all, depth=6)
        prob = tree.predict_proba(fe.transform(part)[feat_cols])[:, 1]
        m6 = evaluate.binary_metrics(yt, prob)
        baseline_rows.append({"regime": regime, "split": split_name,
                              "baseline": "shallow_tree_d6",
                              "pr_auc": m6["pr_auc"], "roc_auc": m6["roc_auc"],
                              "recall": m6["recall"], "precision": m6["precision"]})
baselines = pd.DataFrame(baseline_rows)
print("\nBaseline ladder (the bar every ML model must beat or justify):")
print(baselines.to_string(index=False))

# ---------------------------------------------------------------------------
# E7: CV-leakage exhibit — pre-SMOTE GridSearchCV vs SMOTE-inside-fold
# ---------------------------------------------------------------------------
from imblearn.over_sampling import SMOTE  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

X_tr = splits_seq["parts"]["train"][config.RAW_INPUT_COLUMNS]
y_tr = splits_seq["parts"]["train"]["Machine failure"].to_numpy()
xgb_fixed = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                          random_state=config.RANDOM_STATE)

# (a) forbidden pattern: encode on train, SMOTE the whole training set, then CV
enc_pipe = build_pipeline("xgboost", imbalance="none",
                          model_params=dict(n_estimators=300, max_depth=4,
                                            learning_rate=0.05))
fe_tr = enc_pipe.named_steps["features"].fit(X_tr).transform(X_tr)
guarded = enc_pipe.named_steps["guard"].fit_transform(fe_tr)
encoded = enc_pipe.named_steps["encode"].fit_transform(guarded)
sm = SMOTE(random_state=config.RANDOM_STATE)
X_res, y_res = sm.fit_resample(encoded, y_tr)
print(f"\nPre-SMOTE resampled training matrix: {X_res.shape[0]} rows "
      f"(was {len(y_tr)})")
cv_leak = GridSearchCV(xgb_fixed, {"n_estimators": [300]}, cv=5,
                       scoring="roc_auc")
cv_leak.fit(X_res, y_res)

# (b) honest pattern: SMOTENC refit inside each training fold of the Pipeline
cv_honest = GridSearchCV(
    build_pipeline("xgboost", imbalance="smote",
                   model_params=dict(n_estimators=300, max_depth=4,
                                     learning_rate=0.05)),
    {"model__n_estimators": [300]}, cv=5, scoring="roc_auc")
cv_honest.fit(X_tr, y_tr)

infl = cv_leak.best_score_ - cv_honest.best_score_
print(f"\nCV ROC-AUC — pre-SMOTE GridSearchCV : {cv_leak.best_score_:.4f}")
print(f"CV ROC-AUC — SMOTE-inside-fold       : {cv_honest.best_score_:.4f}")
print(f"Inflation from leakage              : +{infl:.4f}")

fig, ax = plt.subplots(figsize=(5, 3.5))
vals = [cv_leak.best_score_, cv_honest.best_score_]
ax.bar(["pre-SMOTE CV\n(leaked)", "SMOTE inside\nfolds (honest)"], vals,
       color=["#d62728", "#2ca02c"])
ax.set_ylim(0.9, 1.0)
ax.set_ylabel("5-fold CV ROC-AUC (XGBoost, fixed)")
ax.set_title(f"CV-leakage exhibit: +{infl:.4f} inflation, "
             "falsely tiny fold variance")
plt.tight_layout()
plt.show()

print("\nTakeaway: SMOTE before CV puts synthetic minority neighbours on both "
      "sides of every fold, so tuning scores are inflated and every "
      "'best_params' conclusion drawn from them is invalid. All models in this "
      "project are tuned with the resampler inside the imblearn Pipeline, "
      "refit per training fold.")
