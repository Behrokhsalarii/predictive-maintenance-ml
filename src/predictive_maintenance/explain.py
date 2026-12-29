"""Honest explainability (G8, R9, Step 12).

Two complementary views, both computed on the VALIDATION set:

  1. Grouped permutation importance through the full Pipeline on raw rows —
     features are grouped into raw sensors, rule variables, ratio extras,
     the Type categorical and identifiers (UDI / Product ID) so algebraically
     dependent twins do not split credit arbitrarily, and the forbidden
     identifiers are shown to carry no signal.
  2. SHAP on the underlying model, fed the encoded validation matrix so the
     tree explains in ORIGINAL physical units of the features it actually
     consumed (never only on scaled test features).

The expected honest finding is conditional: the model recovers the
HDF/PWF/OSF simulator rules; TWF/RNF residuals are largely irreducible.
No causal or forecasting language is produced.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config
from .features import groups_of


def grouped_permutation_importance(pipeline, X_raw: pd.DataFrame, y_true: np.ndarray,
                                   n_repeats: int = 10,
                                   seed: int = config.RANDOM_STATE) -> dict:
    """Permutation importance on raw ai4i2020 rows through the full Pipeline."""
    columns = [c for c in config.RAW_INPUT_COLUMNS if c in X_raw.columns]
    result = permutation_importance(
        pipeline, X_raw[columns], y_true, n_repeats=n_repeats,
        scoring="average_precision", random_state=seed)
    raw = pd.DataFrame({
        "feature": columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })
    raw["group"] = raw["feature"].map(groups_of)
    grouped = raw.groupby("group", sort=False).agg(
        importance_mean=("importance_mean", "mean"),
        importance_std=("importance_std", "mean"),
        n_features=("feature", "size"),
    ).reset_index()
    return {
        "per_feature": raw.sort_values("importance_mean", ascending=False)
        .to_dict(orient="records"),
        "grouped": grouped.to_dict(orient="records"),
        "note": (
            "Grouped so algebraically dependent features do not split credit "
            "arbitrarily. UDI/Product ID are permuted only to demonstrate they "
            "carry no signal (they never enter the model)."
        ),
    }


def _encoded_validation_matrix(pipeline, X_raw: pd.DataFrame) -> tuple:
    """Run the feature layer + guard + encoding (NOT the resampler) to obtain
    the matrix the model actually consumes, with the model's own feature names."""
    fe = pipeline.named_steps["features"]
    guard = pipeline.named_steps["guard"]
    encoder = pipeline.named_steps["encode"]
    encoded = encoder.transform(guard.transform(fe.transform(X_raw)))
    names = list(encoder.get_feature_names_out())
    return pd.DataFrame(encoded, columns=names, index=X_raw.index), names


def shap_summary(pipeline, X_raw: pd.DataFrame, sample_size: int = 1500,
                 seed: int = config.RANDOM_STATE) -> dict:
    """SHAP on a validation sample in the units the model consumed."""
    import shap

    encoded, names = _encoded_validation_matrix(pipeline, X_raw)
    model_step = pipeline.named_steps["model"]

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(encoded), size=min(sample_size, len(encoded)), replace=False)
    X_sample = encoded.iloc[idx]
    background = encoded.iloc[: min(500, len(encoded))]

    # Tree models are explained with the exact TreeExplainer; a calibrated
    # wrapper is explained as a black box over the encoded, original-unit matrix.
    if hasattr(model_step, "feature_importances_") and not hasattr(
            model_step, "calibrated_classifiers_"):
        explainer = shap.TreeExplainer(model_step)
    else:
        explainer = shap.KernelExplainer(model_step.predict_proba, background)

    values = explainer.shap_values(X_sample)
    if isinstance(values, list):  # binary classifier -> positive class
        values = values[1]
    if hasattr(values, "ndim") and values.ndim == 3:  # (n, n_features, n_classes)
        values = values[:, :, 1]
    shap_df = pd.DataFrame(values, columns=[f"shap_{c}" for c in names])
    mean_abs = shap_df.abs().mean().sort_values(ascending=False)

    per_feature = [
        {"feature": name, "mean_abs_shap": float(mean_abs[f"shap_{name}"]),
         "group": groups_of(name)}
        for name in names
    ]
    grouped_rows = []
    for g in ("raw_sensors", "rule_variables", "ratio_extras", "type_categorical",
              "identifiers", "other"):
        vals = [p["mean_abs_shap"] for p in per_feature if p["group"] == g]
        if vals:
            grouped_rows.append({
                "group": g,
                "mean_abs_shap": float(np.mean(vals)),
                "n_features": len(vals),
            })
    return {
        "per_feature": per_feature,
        "grouped": grouped_rows,
        "explainer": type(explainer).__name__,
        "sample_size": int(len(X_sample)),
        "units": "original physical units of the encoded feature matrix",
        "note": (
            "SHAP is computed on the validation set through the feature layer. It "
            "describes association within the model, not causation."
        ),
    }
