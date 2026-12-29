"""Documented simulator-rule classifier and shallow-tree baseline (R2, E2, E3).

The AI4I 2020 data dictionary documents the simulator's failure rules. This
module reproduces them, audits their agreement with the provided mode flags on
the full dataset, and exposes the rule classifier + shallow decision tree as the
baseline ladder every ML model must beat or justify itself against.

Documented rules (verified empirically on all 10,000 rows):
  HDF  <=> Temp_diff < 8.6 K  AND  rotational speed < 1380 rpm        (deterministic)
  PWF  <=> Power < 3500 W  OR  Power > 9000 W                        (deterministic)
           with Power [W] = Torque [Nm] x angular speed [rad/s] = torque x rpm x 2*pi/60
  OSF  <=> Tool wear * Torque > 11000 (L) / 12000 (M) / 13000 (H)    (deterministic, Type-specific)
  TWF  <=> Tool wear >= ~200 min, stochastic firing (random threshold)
  RNF  <=> random, independent of the row's features
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

# Documented thresholds from the AI4I 2020 data dictionary / simulator.
HDF_TEMP_DIFF_K = 8.6
HDF_SPEED_RPM = 1380
PWF_POWER_W_LOW = 3500.0
PWF_POWER_W_HIGH = 9000.0
OSF_OVERSTRAIN_BY_TYPE = {"L": 11000.0, "M": 12000.0, "H": 13000.0}
TWF_WEAR_MIN_THRESHOLD = 200.0


def rule_flags(df_features: pd.DataFrame) -> pd.DataFrame:
    """Apply the documented rules to an engineered feature frame.

    ``df_features`` must contain the sanitised columns (see features.py)
    including ``Type``.
    """
    out = pd.DataFrame(index=df_features.index)
    temp_diff = df_features["temp_diff_k"]
    speed = df_features["rotational_speed_rpm"]
    power = df_features["power_w"]
    overstrain = df_features["overstrain_index"]

    out["HDF_pred"] = ((temp_diff < HDF_TEMP_DIFF_K) & (speed < HDF_SPEED_RPM)).astype(int)
    out["PWF_pred"] = ((power < PWF_POWER_W_LOW) | (power > PWF_POWER_W_HIGH)).astype(int)

    osf = pd.Series(0, index=df_features.index)
    for product_type, threshold in OSF_OVERSTRAIN_BY_TYPE.items():
        osf = osf | ((df_features["Type"] == product_type) &
                     (overstrain > threshold))
    out["OSF_pred"] = osf.astype(int)

    # TWF: stochastic firing above the documented wear threshold; the deterministic
    # side (wear >= threshold) is what features can see — the rest is irreducible.
    out["TWF_pred_deterministic"] = (
        df_features["tool_wear_min"] >= TWF_WEAR_MIN_THRESHOLD
    ).astype(int)
    out["RNF_pred"] = pd.Series(0, index=df_features.index)  # random: no rule exists
    return out


def rule_classifier_binary(df_features: pd.DataFrame) -> np.ndarray:
    """Binary prediction: union of the three deterministic documented rules."""
    flags = rule_flags(df_features)
    return (flags["HDF_pred"] | flags["PWF_pred"] | flags["OSF_pred"]).to_numpy()


def audit_rules(df_raw: pd.DataFrame, df_features: pd.DataFrame) -> dict:
    """E2: per-mode agreement of the documented rules on the full dataset.

    Returns agreement tables plus the quantified irreducible noise ceiling.
    """
    modes = df_raw[config.MODE_COLUMNS]
    flags = rule_flags(df_features)

    agreement = {}
    for mode, pred_col in [("HDF", "HDF_pred"), ("PWF", "PWF_pred"), ("OSF", "OSF_pred")]:
        tp = int(((modes[mode] == 1) & (flags[pred_col] == 1)).sum())
        fp = int(((modes[mode] == 0) & (flags[pred_col] == 1)).sum())
        fn = int(((modes[mode] == 1) & (flags[pred_col] == 0)).sum())
        tn = int(((modes[mode] == 0) & (flags[pred_col] == 0)).sum())
        agreement[mode] = {
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "agreement_pct": round(100.0 * (tp + tn) / len(df_raw), 2),
            "precision": round(tp / (tp + fp), 4) if (tp + fp) else 1.0,
            "recall": round(tp / (tp + fn), 4) if (tp + fn) else 1.0,
        }

    # TWF stochasticity: among records at/above the wear threshold, only a fraction
    # actually fire TWF — the rest is irreducible from row-wise features.
    wear = df_features["tool_wear_min"]
    at_threshold = wear >= TWF_WEAR_MIN_THRESHOLD
    twf_rows = df_raw["TWF"] == 1
    ceiling = {
        "TWF": {
            "records_wear_ge_200": int(at_threshold.sum()),
            "TWF_fires_among_them": int((at_threshold & twf_rows).sum()),
            "firing_rate_at_threshold": round(
                float((at_threshold & twf_rows).sum()) / float(at_threshold.sum()), 4),
            "note": (
                "TWF fires on a stochastic tool-wear threshold: even a perfect wear "
                "classifier cannot separate firing from non-firing rows above 200 min."
            ),
        },
        "RNF": {
            "records": int((df_raw["RNF"] == 1).sum()),
            "note": "RNF is random by construction and independent of the row's features.",
        },
    }

    # Combined deterministic-rule binary metrics vs the provided label.
    pred = rule_classifier_binary(df_features)
    y = df_raw["Machine failure"].to_numpy()
    agreement["rule_binary"] = {
        "TP": int(((y == 1) & (pred == 1)).sum()),
        "FP": int(((y == 0) & (pred == 1)).sum()),
        "FN": int(((y == 1) & (pred == 0)).sum()),
        "TN": int(((y == 0) & (pred == 0)).sum()),
        "accuracy": round(float((y == pred).mean()), 4),
        "precision": round(float(((y == 1) & (pred == 1)).sum()) /
                           max(float(((y == 1) & (pred == 1)).sum() +
                                     ((y == 0) & (pred == 1)).sum()), 1.0), 4),
        "recall": round(float(((y == 1) & (pred == 1)).sum()) /
                        max(float((y == 1).sum()), 1.0), 4),
    }
    return {"per_mode": agreement, "irreducible_ceiling": ceiling}


def shallow_tree_baseline(X: pd.DataFrame, y: np.ndarray, depth: int,
                          random_state: int = config.RANDOM_STATE):
    """E3: a shallow decision tree (no resampling, no tuning)."""
    from sklearn.tree import DecisionTreeClassifier

    model = DecisionTreeClassifier(max_depth=depth, random_state=random_state)
    model.fit(X, y)
    return model
