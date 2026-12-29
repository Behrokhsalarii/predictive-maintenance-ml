"""Model families under one protocol (R2, Step 7).

The baseline ladder (prevalence, documented rules, shallow trees) lives in
rules.py / evaluate.py; here we only define the ML families and their search
grids. Every model is trained through the same Pipeline contract produced by
preprocess.build_pipeline, so cohort, features, split and preprocessing budget
are identical across families (R2).
"""

from __future__ import annotations

from . import config
from .preprocess import build_pipeline


def get_grid(model_name: str) -> dict:
    return config.MODEL_GRIDS[model_name]


def build_model_pipeline(
    model_name: str,
    imbalance: str,
    feature_set: str = config.DEFAULT_FEATURE_SET,
    calibrator: str = "none",
    params: dict | None = None,
):
    """Convenience wrapper around preprocess.build_pipeline."""
    return build_pipeline(
        model_name=model_name,
        imbalance=imbalance,
        feature_set=feature_set,
        calibrator=calibrator,
        model_params=params,
    )
