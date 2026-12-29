"""Single-artifact contract (G9, R10, Step 13).

The deliverable is ONE imblearn Pipeline (feature engineering -> impute/scale
-> resample -> one-hot -> model -> calibrator) plus a model card. The scoring
entry point ``score_records`` accepts RAW ai4i2020 rows/frames and performs the
engineering itself — a caller never recreates Temp_diff/Power by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from . import config

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"


def save_artifact(pipeline, model_card: dict, out_dir: Path | str | None = None,
                  frozen_threshold: float | None = None) -> dict:
    out_dir = Path(out_dir) if out_dir is not None else ARTIFACT_DIR
    model_dir = out_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = model_dir / "pipeline.joblib"
    card_path = model_dir / "model_card.json"
    if frozen_threshold is not None:
        # Carry the frozen threshold inside the artifact so a loaded Pipeline can
        # score without a separately-managed config lookup.
        pipeline.frozen_threshold = float(frozen_threshold)
    joblib.dump(pipeline, pipeline_path)
    with open(card_path, "w", encoding="utf-8") as fh:
        json.dump(model_card, fh, indent=2, ensure_ascii=False)
    return {"pipeline": str(pipeline_path), "model_card": str(card_path)}


def load_artifact(out_dir: Path | str | None = None) -> tuple:
    out_dir = Path(out_dir) if out_dir is not None else ARTIFACT_DIR
    pipeline = joblib.load(out_dir / "model" / "pipeline.joblib")
    with open(out_dir / "model" / "model_card.json", encoding="utf-8") as fh:
        card = json.load(fh)
    return pipeline, card


def score_records(pipeline, raw_records, threshold: float | None = None) -> dict:
    """Score RAW ai4i2020 records through the single Pipeline.

    Accepts a DataFrame or a single dict-like record; returns probabilities and
    the frozen-threshold decision. The feature engineering is performed inside
    the Pipeline — callers never touch Temp_diff/Power/Overstrain themselves.
    """
    if isinstance(raw_records, dict):
        df = pd.DataFrame([raw_records])
    else:
        df = raw_records.copy()
    missing = [c for c in config.RAW_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Raw record missing required columns: {missing}")
    if threshold is None:
        threshold = getattr(pipeline, "frozen_threshold", None)
    if threshold is None:
        raise ValueError(
            "No frozen threshold available on this Pipeline. Pass the threshold "
            "explicitly, or save the artifact via save_artifact(..., frozen_threshold=...)."
        )
    probs = pipeline.predict_proba(df)[:, 1]
    decisions = (probs >= threshold).astype(int)
    return {
        "probability": np.asarray(probs),
        "decision": np.asarray(decisions),
        "threshold": float(threshold),
    }


def build_model_card(
    pipeline,
    split_stats: dict,
    frozen: dict,
    validation_metrics: dict,
    rule_metrics: dict,
    calibration_method: str,
    feature_set: str,
    imbalance: str,
    extra: dict | None = None,
) -> dict:
    """Model card: input schema, regimes, baselines, threshold + cost rationale,
    calibration, per-mode/per-Type summaries, provenance, intended use."""
    card = {
        "task_statement": config.TASK_STATEMENT,
        "label_definition": config.LABEL_DEFINITION,
        "artifact": {
            "type": "single imblearn Pipeline (features -> impute/scale -> resample "
                    "-> one-hot -> model -> calibrator)",
            "feature_set": feature_set,
            "imbalance_axis": imbalance,
            "calibration_method": calibration_method,
            "threshold_rule": (
                f"Frozen on validation: minimize expected cost at FN:FP = "
                f"{config.PRIMARY_POLICY['fn_fp_ratio']}:1 "
                f"(c_fn={config.PRIMARY_POLICY['c_fn']}, c_fp={config.PRIMARY_POLICY['c_fp']} "
                f"operational units), no capacity cap."
            ),
            "frozen_threshold": frozen["frozen_threshold"],
            "expected_cost_per_1000_at_frozen": frozen["cost_per_1000_at_frozen"],
        },
        "input_schema": {
            "raw_ai4i2020_columns": config.RAW_INPUT_COLUMNS,
            "forbidden_as_features": ["UDI", "Product ID"] + list(config.MODE_COLUMNS),
            "note": "UDI is retained as the regime/split variable, never as a feature.",
        },
        "split_regimes": split_stats,
        "rule_baseline": rule_metrics,
        "validation_metrics": validation_metrics,
        "intended_use": (
            "Simulation-trained failure-state classifier for the AI4I 2020 benchmark "
            "and for methodology demonstration. NOT a production predictive-maintenance "
            "forecasting model: the dataset is simulated, cross-sectional and has no "
            "time horizon, lead time or time-to-failure labels."
        ),
        "prohibited_uses": [
            "Declaring production predictive maintenance / failure forecasting on this "
            "artifact alone.",
            "Using the frozen threshold without re-deriving costs against the target "
            "plant's actual downtime and inspection costs.",
            "Treating SHAP importances as causal drivers of failure.",
            "Feeding non-AI4I2020-schema rows without re-validating the data contract.",
        ],
        "provenance": {
            "dataset": config.DATA_PROVENANCE,
            "seed": config.SEED,
            "python_version": __import__("sys").version.split()[0],
            "library_versions": _library_versions(),
        },
    }
    if extra:
        card.update(extra)
    return card


def _library_versions() -> dict:
    import sklearn
    versions = {
        "python": __import__("sys").version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
    }
    for name in ("xgboost", "lightgbm", "imblearn", "shap", "joblib"):
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__")
        except Exception:  # pragma: no cover
            versions[name] = "not-installed"
    return versions
