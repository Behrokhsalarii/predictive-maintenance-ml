#!/usr/bin/env python3
"""Training pipeline: runs the full protocol (E1-E11) on the primary
sequential-by-UDI regime, selects the shipped model, freezes the decision
threshold, saves the single Pipeline artifact + model card and dumps every
number to artifacts/metrics/metrics.json.

Usage:  python scripts/train.py [--regime SEQUENTIAL-BY-UDI]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from predictive_maintenance import artifacts, config, data, evaluate, explain, rules  # noqa: E402
from predictive_maintenance.features import FeatureEngineer  # noqa: E402
from predictive_maintenance.preprocess import build_pipeline  # noqa: E402

MODELS_COMPLEXITY_RANK = {"logistic_regression": 0, "random_forest": 1,
                          "lightgbm": 2, "xgboost": 3}
IMBALANCE_SIMPLICITY_RANK = {"none": 0, "class_weight": 1, "smote": 2}


def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return "untracked-worktree"


def bootstrap_bundle(y_true, y_prob, threshold) -> dict:
    """PR-AUC / ROC-AUC / F1 bootstrap CIs for one cohort."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "pr_auc": evaluate.bootstrap_metric(y_true, y_prob,
                                            evaluate.average_precision_score),
        "roc_auc": evaluate.bootstrap_metric(y_true, y_prob,
                                             evaluate.roc_auc_score),
        "f1": evaluate.bootstrap_metric(y_true, y_pred,
                                        lambda a, b: evaluate.f1_score(a, b,
                                                                       zero_division=0)),
        "recall": evaluate.bootstrap_metric(y_true, y_pred,
                                            lambda a, b: evaluate.recall_score(a, b,
                                                                              zero_division=0)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regime", default=config.REGIME_SEQUENTIAL)
    args = parser.parse_args()
    regime = args.regime
    t0 = time.time()
    metrics: dict = {"regime": regime, "git_sha": git_sha()}

    # ---------------------------------------------------------------- E1
    print("[E1] data contract & provenance ...", flush=True)
    df = data.load_raw()
    contract = data.validate_contract(df)
    consistency = data.audit_label_mode_consistency(df)
    metrics["E1"] = {"contract": contract, "label_mode_consistency": consistency}

    # ------------------------------------------------- feature layer + E2
    fe = FeatureEngineer(feature_set=config.DEFAULT_FEATURE_SET)
    df_feat = fe.fit_transform(df)
    rule_audit = rules.audit_rules(df, df_feat)
    metrics["E2"] = rule_audit

    # ---------------------------------------------------------------- E3
    print("[E3] baseline ladder (prevalence / rules / shallow trees) ...", flush=True)
    splits = data.make_splits(df, regime)
    metrics["split_stats"] = splits["stats"]
    parts = splits["parts"]
    y_bin = df["Machine failure"].to_numpy()

    baselines: dict = {}
    # prevalence baseline
    for split_name in ("validation", "test"):
        part = parts[split_name]
        prev = float(part["Machine failure"].mean())
        baselines.setdefault("prevalence", {})[split_name] = {
            "predict_constant_prevalence": prev,
            "pr_auc": None,
            "roc_auc": None,
            "accuracy": prev,
        }
    # rule classifier baseline
    for split_name in ("validation", "test"):
        part = parts[split_name]
        feat = fe.transform(part)
        pred = rules.rule_classifier_binary(feat)
        yt = part["Machine failure"].to_numpy()
        baselines.setdefault("documented_rules", {})[split_name] = {
            **evaluate.binary_metrics(yt, np.where(pred == 1, 1.0, 0.0)),
            "per_mode_recall": evaluate.per_mode_recall(part[config.MODE_COLUMNS], pred),
        }
    # shallow trees baseline
    for depth in config.SHALLOW_TREE_DEPTHS:
        model = rules.shallow_tree_baseline(df_feat[config.FEATURE_SETS[config.DEFAULT_FEATURE_SET]],
                                            y_bin, depth)
        per_split = {}
        for split_name in ("validation", "test"):
            part = parts[split_name]
            feat = fe.transform(part)[config.FEATURE_SETS[config.DEFAULT_FEATURE_SET]]
            prob = model.predict_proba(feat)[:, 1]
            per_split[split_name] = {**evaluate.binary_metrics(part["Machine failure"].to_numpy(), prob),
                                     "per_mode_recall": evaluate.per_mode_recall(
                                         part[config.MODE_COLUMNS],
                                         (prob >= 0.5).astype(int))}
        baselines[f"shallow_tree_depth{depth}"] = per_split
    metrics["E3"] = baselines

    # ---------------------------------------------------------------- E7
    print("[E7] CV-leakage exhibit (pre-SMOTE vs SMOTE-inside-fold) ...", flush=True)
    from sklearn.model_selection import GridSearchCV
    from xgboost import XGBClassifier

    X_tr, y_tr = parts["train"][config.RAW_INPUT_COLUMNS], parts["train"]["Machine failure"].to_numpy()
    xgb_fixed = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                              random_state=config.RANDOM_STATE)

    # (a) the forbidden pattern: SMOTE on the whole training set, then CV.
    from imblearn.over_sampling import SMOTE

    # The feature encoder is fitted on train only (as in the original notebook),
    # then SMOTE resamples the encoded matrix, and CV runs on the resampled data.
    enc_pipe = build_pipeline("xgboost", imbalance="none",
                              model_params=dict(n_estimators=300, max_depth=4,
                                                learning_rate=0.05))
    fe_tr = enc_pipe.named_steps["features"].fit(X_tr).transform(X_tr)
    guarded_tr = enc_pipe.named_steps["guard"].fit_transform(fe_tr)
    encoded_tr = enc_pipe.named_steps["encode"].fit_transform(guarded_tr)
    sm = SMOTE(random_state=config.RANDOM_STATE)
    X_tr_res, y_tr_res = sm.fit_resample(encoded_tr, y_tr)
    cv_leak = GridSearchCV(xgb_fixed, {"n_estimators": [300]}, cv=5,
                           scoring="roc_auc")
    cv_leak.fit(X_tr_res, y_tr_res)

    # (b) the honest pattern: SMOTENC inside the imblearn Pipeline per fold.
    cv_honest = GridSearchCV(
        build_pipeline("xgboost", imbalance="smote",
                       model_params=dict(n_estimators=300, max_depth=4,
                                         learning_rate=0.05)),
        {"model__n_estimators": [300]}, cv=5, scoring="roc_auc")
    cv_honest.fit(X_tr, y_tr)

    metrics["E7"] = {
        "estimator": "XGBClassifier(n_estimators=300, max_depth=4, lr=0.05), 5-fold CV on sequential train",
        "pre_smote_gridsearch_cv_roc_auc": cv_leak.best_score_,
        "smote_inside_fold_cv_roc_auc": cv_honest.best_score_,
        "inflation": float(cv_leak.best_score_ - cv_honest.best_score_),
        "explanation": (
            "SMOTE before CV places synthetic minority neighbours into BOTH sides of "
            "every CV fold, so folds score against resampled training data; the honest "
            "pipeline refits the resampler inside each training fold only."
        ),
    }

    # ------------------------------------------- E8 + E6: model comparison
    print("[E8/E6] model comparison + imbalance axis (tuning inside folds) ...",
          flush=True)
    comparison: dict = {}
    for model_name in config.MODEL_NAMES:
        for imbalance in config.IMBALANCE_AXIS:
            tag = f"{model_name}|{imbalance}"
            print(f"    tuning {tag}", flush=True)
            pipe = build_pipeline(model_name, imbalance=imbalance,
                                  model_params=config.FIXED_MODEL_PARAMS[model_name])
            grid = {f"model__{k}": v for k, v in config.MODEL_GRIDS[model_name].items()}
            gs = GridSearchCV(pipe, grid, cv=5, scoring="average_precision",
                              n_jobs=1, refit=False)
            gs.fit(X_tr, y_tr)
            best = gs.best_params_
            best_pipe = build_pipeline(model_name, imbalance=imbalance,
                                       model_params={**config.FIXED_MODEL_PARAMS[model_name],
                                                     **{k.replace("model__", ""): v
                                                        for k, v in best.items()}})
            best_pipe.fit(X_tr, y_tr)
            val_prob = best_pipe.predict_proba(parts["validation"][config.RAW_INPUT_COLUMNS])[:, 1]
            yt_val = parts["validation"]["Machine failure"].to_numpy()
            row = {
                "best_params": best,
                "cv_pr_auc_mean": float(gs.best_score_),
                "validation": {
                    **evaluate.binary_metrics(yt_val, val_prob),
                    "ci": bootstrap_bundle(yt_val, val_prob, 0.5),
                    "calibration_raw": evaluate.calibration_diagnostics(yt_val, val_prob),
                },
            }
            # E6: calibration after recalibration (isotonic) for every config
            cal_pipe = build_pipeline(model_name, imbalance=imbalance, calibrator="isotonic",
                                      model_params={**config.FIXED_MODEL_PARAMS[model_name],
                                                    **{k.replace("model__", ""): v
                                                       for k, v in best.items()}})
            cal_pipe.fit(X_tr, y_tr)
            val_prob_cal = cal_pipe.predict_proba(parts["validation"][config.RAW_INPUT_COLUMNS])[:, 1]
            row["validation"]["calibration_isotonic"] = evaluate.calibration_diagnostics(
                yt_val, val_prob_cal)
            comparison[tag] = row

    # select: best validation PR-AUC; ties within one SE prefer simpler model
    def val_pr(tag):
        return comparison[tag]["validation"]["pr_auc"]

    def val_pr_se(tag):
        return comparison[tag]["validation"]["ci"]["pr_auc"]["ci95"][1] - \
            comparison[tag]["validation"]["ci"]["pr_auc"]["mean"]

    best_tag = max(comparison, key=val_pr)
    best_mean = val_pr(best_tag)
    candidates = [t for t in comparison
                  if val_pr(t) >= best_mean - max(val_pr_se(best_tag), 1e-9)]
    selected_tag = min(
        candidates,
        key=lambda t: (MODELS_COMPLEXITY_RANK[t.split("|")[0]],
                       IMBALANCE_SIMPLICITY_RANK[t.split("|")[1]], t))
    selected_model, selected_imbalance = selected_tag.split("|")
    metrics["E8"] = {"comparison": comparison, "selected": selected_tag,
                     "selection_rule": (
                         "highest validation PR-AUC; configs within one standard error "
                         "of the best prefer the simpler model family; test set untouched")}

    # ---------------------------------------------------------------- E4
    print("[E4] feature ablation (selected model/imbalance) ...", flush=True)
    ablation: dict = {}
    sel_params = {**config.FIXED_MODEL_PARAMS[selected_model],
                  **{k.replace("model__", ""): v
                     for k, v in comparison[selected_tag]["best_params"].items()}}
    for set_name, feat_cols in config.FEATURE_SETS.items():
        pipe = build_pipeline(selected_model, imbalance=selected_imbalance,
                              feature_set=set_name, model_params=sel_params)
        pipe.fit(X_tr, y_tr)
        prob = pipe.predict_proba(parts["validation"][config.RAW_INPUT_COLUMNS])[:, 1]
        ablation[set_name] = evaluate.binary_metrics(
            parts["validation"]["Machine failure"].to_numpy(), prob)
    metrics["E4"] = ablation

    # --------------------------------------------- selected pipeline + E9
    print("[E9] calibration study on the selected pipeline ...", flush=True)
    calib_study: dict = {}
    best_calib = None
    for method in config.CALIBRATOR_CHOICES:
        pipe = build_pipeline(selected_model, imbalance=selected_imbalance,
                              calibrator=method, model_params=sel_params)
        pipe.fit(X_tr, y_tr)
        prob = pipe.predict_proba(parts["validation"][config.RAW_INPUT_COLUMNS])[:, 1]
        yt_val = parts["validation"]["Machine failure"].to_numpy()
        diag = evaluate.calibration_diagnostics(yt_val, prob)
        calib_study[method] = {**diag, "pr_auc": float(evaluate.average_precision_score(yt_val, prob))}
        # primary: Brier (probability quality), tie-break log-loss
        score = (diag["brier"], diag["log_loss"])
        if best_calib is None or score < best_calib[0]:
            best_calib = (score, method)
    selected_calibrator = best_calib[1]
    metrics["E9"] = {"study": calib_study, "selected": selected_calibrator,
                     "rule": "lowest validation Brier, log-loss tie-break"}

    # ship the selected pipeline
    final_pipe = build_pipeline(selected_model, imbalance=selected_imbalance,
                                calibrator=selected_calibrator, model_params=sel_params)
    final_pipe.fit(X_tr, y_tr)

    # ---------------------------------------------------------------- E10
    print("[E10] threshold / cost policy on validation ...", flush=True)
    val_prob = final_pipe.predict_proba(parts["validation"][config.RAW_INPUT_COLUMNS])[:, 1]
    yt_val = parts["validation"]["Machine failure"].to_numpy()
    metrics["E10"] = {"threshold_study": evaluate.tune_thresholds(yt_val, val_prob)}
    frozen = evaluate.frozen_policy_threshold(yt_val, val_prob)
    metrics["frozen_policy"] = frozen

    # ------------------------------------------------------- explainability
    print("[G8] grouped permutation + SHAP on validation ...", flush=True)
    metrics["explainability"] = {
        "permutation": explain.grouped_permutation_importance(
            final_pipe, parts["validation"][config.RAW_INPUT_COLUMNS], yt_val),
        "shap": explain.shap_summary(
            final_pipe, parts["validation"][config.RAW_INPUT_COLUMNS]),
    }

    # ------------------------------------------------- save artifact/card
    val_metrics = {**evaluate.binary_metrics(yt_val, val_prob, frozen["frozen_threshold"]),
                   "per_mode_recall": evaluate.per_mode_recall(
                       parts["validation"][config.MODE_COLUMNS],
                       (val_prob >= frozen["frozen_threshold"]).astype(int))}
    card = artifacts.build_model_card(
        final_pipe, splits["stats"], frozen, val_metrics,
        rule_metrics=metrics["E3"]["documented_rules"]["validation"],
        calibration_method=selected_calibrator,
        feature_set=config.DEFAULT_FEATURE_SET, imbalance=selected_imbalance,
        extra={"selected_tag": selected_tag, "selected_params": sel_params,
               "git_sha": git_sha(),
               "model_version": "2.0.0"})
    paths = artifacts.save_artifact(final_pipe, card,
                                     frozen_threshold=frozen["frozen_threshold"])
    metrics["artifact"] = paths

    # ------------------------------------------------------------ E12a
    # raw-row round-trip: score a raw validation row through the artifact
    loaded, _ = artifacts.load_artifact()
    rt = artifacts.score_records(loaded, parts["validation"][config.RAW_INPUT_COLUMNS].head(50))
    direct = final_pipe.predict_proba(
        parts["validation"][config.RAW_INPUT_COLUMNS].head(50))[:, 1]
    metrics["E12_roundtrip_max_abs_diff"] = float(np.max(np.abs(rt["probability"] - direct)))

    metrics["elapsed_seconds"] = round(time.time() - t0, 1)
    out = ROOT / "artifacts" / "metrics" / "metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    print(f"\nSelected: {selected_tag} | calibrator: {selected_calibrator}")
    print(f"Frozen threshold: {frozen['frozen_threshold']:.4f} "
          f"(FN:FP={config.PRIMARY_POLICY['fn_fp_ratio']}:1)")
    print(f"Metrics -> {out}")
    print(f"Artifact -> {paths}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
