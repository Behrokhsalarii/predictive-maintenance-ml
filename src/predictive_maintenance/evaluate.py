"""Metrics: binary + per-mode + per-Type, calibration, bootstrap CIs, cost policy.

Reporting rules (G6, R6, R7, R8):
  * PR-AUC (average precision) is the primary metric — prevalence is 3.4%, so
    accuracy is meaningless.
  * Every headline number carries a regime label, threshold, n and a bootstrap
    confidence interval. With ~40-68 test positives, an un-intervalled number
    is an anecdote.
  * Per-mode recall with counts; per-Type table with small-n flags.
  * Cost policy: thresholds chosen on validation across FN:FP ratios and
    capacity caps, then frozen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config

SMALL_N_THRESHOLD = 10  # segments with fewer positives are flagged, not over-read


# ---------------------------------------------------------------------------
# Bootstrap CIs
# ---------------------------------------------------------------------------
def bootstrap_metric(y_true, y_pred, metric_fn, n: int = config.N_BOOTSTRAP,
                     seed: int = config.SEED) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    point = float(metric_fn(y_true, y_pred))
    reps = []
    n_rows = len(y_true)
    for _ in range(n):
        idx = rng.integers(0, n_rows, n_rows)
        reps.append(float(metric_fn(y_true[idx], y_pred[idx])))
    reps = np.asarray(reps)
    return {
        "mean": point,
        "ci95": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
        "n_positives": int((np.asarray(y_true) == 1).sum()),
        "n_rows": n_rows,
    }


# ---------------------------------------------------------------------------
# Core metric bundle
# ---------------------------------------------------------------------------
def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "n_rows": int(len(y_true)),
        "n_positives": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if y_true.sum() and (y_true < 1).sum() else None,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if y_true.sum() else None,
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "accuracy": float((y_true == y_pred).mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion": {"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)},
    }


def per_mode_recall(y_true_modes: pd.DataFrame, y_pred: np.ndarray) -> dict:
    """R6: per-mode recall with counts; every mode reported, no binary hiding."""
    y_pred = np.asarray(y_pred)
    out = {}
    for mode in config.MODE_COLUMNS:
        mask = y_true_modes[mode].to_numpy() == 1
        n = int(mask.sum())
        out[mode] = {
            "n": n,
            "caught": int((mask & (y_pred == 1)).sum()),
            "recall": float((mask & (y_pred == 1)).sum() / n) if n else None,
            "small_n": n < SMALL_N_THRESHOLD,
        }
    return out


def per_type_metrics(df_raw: pd.DataFrame, y_pred: np.ndarray,
                     y_prob: np.ndarray, threshold: float) -> dict:
    """E11: per-Type binary metrics; small-n segments flagged, not over-read."""
    y_pred = np.asarray(y_pred)
    out = {}
    for product_type in ("L", "M", "H"):
        mask = (df_raw["Type"] == product_type).to_numpy()
        yt = df_raw.loc[mask, "Machine failure"].to_numpy()
        yp = y_pred[mask]
        n = int(yt.sum())
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        out[product_type] = {
            "n_rows": int(mask.sum()),
            "n_positives": n,
            "small_n": n < SMALL_N_THRESHOLD,
            "recall": float(tp / (tp + fn)) if n else None,
            "precision": float(tp / (tp + fp)) if (tp + fp) else None,
            "mean_predicted_prob": float(y_prob[mask].mean()),
        }
    return out


# ---------------------------------------------------------------------------
# Calibration (R8)
# ---------------------------------------------------------------------------
def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi) if hi < 1.0 else (y_prob >= lo) & (y_prob <= hi)
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def calibration_diagnostics(y_true, y_prob) -> dict:
    """ECE, Brier, log-loss, plus calibration slope/intercept (Platt form).

    Slope/intercept come from a logistic regression of the label on the logit
    of the predicted probability: slope ~1 and intercept ~0 mean the
    predicted probabilities are on the correct scale.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    eps = 1e-6
    logit = np.log((y_prob + eps) / (1 - y_prob + eps))
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(logit.reshape(-1, 1), y_true)
    slope, intercept = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return {
        "ece": expected_calibration_error(y_true, y_prob),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "mean_predicted_prob": float(y_prob.mean()),
        "prevalence": float(y_true.mean()),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
    }


def reliability_curve(y_true, y_prob, n_bins: int = 10) -> dict:
    """Binned (fraction_positive, mean_predicted_prob, count) for reliability plots."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi) if hi < 1.0 else (y_prob >= lo) & (y_prob <= hi)
        if mask.sum() == 0:
            continue
        rows.append({
            "bin_lo": float(lo),
            "bin_hi": float(hi),
            "count": int(mask.sum()),
            "mean_pred": float(y_prob[mask].mean()),
            "frac_positive": float(y_true[mask].mean()),
        })
    return {"bins": rows}


# ---------------------------------------------------------------------------
# Cost / threshold policy (R8, G7)
# ---------------------------------------------------------------------------
def cost_curve(y_true, y_prob, fn_fp_ratio: float, c_fn: float, c_fp: float,
               capacity_cap: float | None = None,
               n_thresholds: int = 1999) -> dict:
    """Optimal operating threshold on validation probabilities.

    Expected cost per record = c_fn * P(missed failure) + c_fp * P(false alarm).
    With c_fn = ratio * c_fp the ratio alone drives the threshold. A capacity cap
    limits the flag rate (fraction of rows inspected per shift).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    thresholds = np.linspace(0.001, 0.999, n_thresholds)
    best = None
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        fn_rate = float(((y_true == 1) & (y_pred == 0)).mean())
        fp_rate = float(((y_true == 0) & (y_pred == 1)).mean())
        flag_rate = float(y_pred.mean())
        if capacity_cap is not None and flag_rate > capacity_cap:
            continue
        cost = c_fn * fn_rate + c_fp * fp_rate
        if best is None or cost < best["cost_per_record"]:
            best = {
                "threshold": float(thr),
                "cost_per_record": cost,
                "cost_per_1000": 1000.0 * cost,
                "flag_rate": flag_rate,
            }
    if best is None:
        # No threshold satisfies the cap: fall back to the smallest flag rate.
        thr = float(np.quantile(y_prob, 1 - (capacity_cap or 0.5)))
        y_pred = (y_prob >= thr).astype(int)
        fn_rate = float(((y_true == 1) & (y_pred == 0)).mean())
        fp_rate = float(((y_true == 0) & (y_pred == 1)).mean())
        best = {"threshold": thr,
                "cost_per_record": c_fn * fn_rate + c_fp * fp_rate,
                "cost_per_1000": 1000.0 * (c_fn * fn_rate + c_fp * fp_rate),
                "flag_rate": float(y_pred.mean()),
                "cap_infeasible": True}
    best["fn_fp_ratio"] = fn_fp_ratio
    best["capacity_cap"] = capacity_cap
    best["c_fn"] = c_fn
    best["c_fp"] = c_fp
    return best


def tune_thresholds(y_true, y_prob) -> dict:
    """E10: cost-per-1000 across FN:FP ratios, plus capacity-capped variants.

    The FN:FP ratio is the cost ratio itself: a missed failure costs `ratio`
    times a false-alarm inspection, so c_fn = ratio * c_fp.
    """
    out = {"uncapped": {}, "capacity_capped": {}}
    for ratio in config.FN_FP_RATIOS:
        c_fn = ratio * config.C_FP_DEFAULT
        out["uncapped"][f"{ratio}:1"] = cost_curve(
            y_true, y_prob, ratio, c_fn, config.C_FP_DEFAULT)
        for cap in config.CAPACITY_CAPS:
            curve = cost_curve(
                y_true, y_prob, ratio, c_fn, config.C_FP_DEFAULT,
                capacity_cap=cap)
            out["capacity_capped"][f"{ratio}:1_cap{cap:g}"] = curve
    return out


def cost_at_threshold(y_true, y_prob, threshold: float, fn_fp_ratio: float,
                      c_fp: float = config.C_FP_DEFAULT) -> dict:
    """Expected cost at a FROZEN threshold — no re-optimisation on the data."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    fn_rate = float(((y_true == 1) & (y_pred == 0)).mean())
    fp_rate = float(((y_true == 0) & (y_pred == 1)).mean())
    c_fn = fn_fp_ratio * c_fp
    return {
        "threshold": float(threshold),
        "fn_fp_ratio": fn_fp_ratio,
        "c_fn": c_fn,
        "c_fp": c_fp,
        "fn_rate": fn_rate,
        "fp_rate": fp_rate,
        "flag_rate": float(y_pred.mean()),
        "cost_per_record": c_fn * fn_rate + c_fp * fp_rate,
        "cost_per_1000": 1000.0 * (c_fn * fn_rate + c_fp * fp_rate),
    }


def frozen_policy_threshold(y_true, y_prob) -> dict:
    """Freeze the primary operating threshold from the validation set."""
    primary = config.PRIMARY_POLICY
    tuned = cost_curve(
        y_true, y_prob, primary["fn_fp_ratio"], primary["c_fn"], primary["c_fp"],
        capacity_cap=primary["capacity_cap"])
    return {
        "policy": primary,
        "frozen_threshold": tuned["threshold"],
        "tuned_on": "validation",
        "cost_per_1000_at_frozen": tuned["cost_per_1000"],
        "flag_rate_at_frozen": tuned["flag_rate"],
    }
