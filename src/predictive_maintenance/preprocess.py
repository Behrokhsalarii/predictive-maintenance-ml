"""Pipeline factories: everything fitted lives inside training folds (G4, R4).

Design:
  FeatureEngineer (row-wise, fit-free)
    -> NumericImputer (median, fitted per fold)      [data are complete; guard kept]
    -> NumericScaler (standard, only for the linear model; fitted per fold)
    -> resample step: 'passthrough' | SMOTENC (fitted per fold; categorical Type
       interpolated by mode — never fractional Type codes, R5/G5)
    -> OneHotEncoder(Type, handle_unknown='ignore')
    -> model
    -> calibrator: 'passthrough' | CalibratedClassifierCV(sigmoid|isotonic)

All fitted objects (imputer, scaler, resampler, encoder, calibrator, threshold)
are fitted only on training folds; validation/test see them only as frozen
consumers. The shipped artifact is one such imblearn Pipeline (G9).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from . import config
from .features import FeatureEngineer


class TypeOneHot(BaseEstimator, TransformerMixin):
    """One-hot encode ONLY the Type column; pass numeric columns through as
    float64.

    Explicit by design: sklearn's OneHotEncoder can one-hot numeric columns
    depending on version/dtype, which explodes the feature space. This
    transformer pins the contract: numeric block unchanged, Type one-hot
    with handle_unknown='ignore' (unseen Type -> all-zero row, fail-safe).
    """

    def __init__(self):
        self.categories_ = None

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TypeOneHot expects a DataFrame")
        self.numeric_columns_ = [c for c in X.columns if c != "Type"]
        types = pd.Categorical(X["Type"])
        self.categories_ = types.categories.tolist()
        self.feature_names_out_ = self.numeric_columns_ + [
            f"Type_{c}" for c in self.categories_]
        return self

    def transform(self, X):
        numeric = X[self.numeric_columns_].astype(float)
        cat_dtype = pd.CategoricalDtype(categories=self.categories_, ordered=False)
        oh = pd.get_dummies(X["Type"].astype(cat_dtype), prefix="Type")
        oh = oh.reindex(columns=[f"Type_{c}" for c in self.categories_],
                        fill_value=0).astype(float)
        return pd.concat([numeric, oh], axis=1)[self.feature_names_out_]

    def get_feature_names_out(self, input_features=None):
        import numpy as np
        return np.array(self.feature_names_out_, dtype=object)


class NumericGuard(BaseEstimator, TransformerMixin):
    """Impute (median) and optionally scale ONLY the numeric block of a frame,
    leaving categorical columns untouched. Fitted per training fold."""

    def __init__(self, scale: bool = False):
        self.scale = scale

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("NumericGuard expects a DataFrame")
        self.numeric_columns_ = [c for c in X.columns if X[c].dtype.kind in "fiu"]
        self.cat_columns_ = [c for c in X.columns if c not in self.numeric_columns_]
        self.medians_ = X[self.numeric_columns_].median()
        self.scaler_ = StandardScaler() if self.scale else None
        if self.scaler_ is not None:
            self.scaler_.fit(X[self.numeric_columns_])
        return self

    def transform(self, X):
        out = X.copy()
        out[self.numeric_columns_] = (
            out[self.numeric_columns_].fillna(self.medians_))
        if self.scaler_ is not None:
            out[self.numeric_columns_] = self.scaler_.transform(out[self.numeric_columns_])
        return out


def make_resampler(imbalance: str):
    """Return (step_name, step) for the imbalance axis.

    SMOTE is used ONLY as SMOTENC inside the imblearn Pipeline, fitted per
    training fold; the categorical Type column is interpolated by mode so no
    fractional product types are ever created.
    """
    if imbalance == "none":
        return "passthrough", "passthrough"
    if imbalance == "class_weight":
        return "passthrough", "passthrough"  # weights live on the model itself
    if imbalance == "smote":
        from imblearn.over_sampling import SMOTENC

        return "smote", SMOTENC(
            sampling_strategy="auto",
            categorical_features=["Type"],
            random_state=config.RANDOM_STATE,
        )
    raise ValueError(f"Unknown imbalance axis: {imbalance}")


def make_calibrator(method: str, estimator=None):
    """CalibratedClassifierCV wrapper; 'none' passes the model through.

    'platt' is the study label for Platt scaling, i.e. sklearn's 'sigmoid'.
    """
    if method == "none":
        return "passthrough", "passthrough"
    from sklearn.calibration import CalibratedClassifierCV

    sk_method = "sigmoid" if method == "platt" else method
    cal = CalibratedClassifierCV(
        estimator, method=sk_method, cv=3, n_jobs=1)
    return "calibrator", cal


def model_class(name: str):
    if name == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(
    model_name: str,
    imbalance: str = "none",
    feature_set: str = config.DEFAULT_FEATURE_SET,
    calibrator: str = "none",
    model_params: dict | None = None,
):
    """Single Pipeline: features -> impute/scale -> resample -> encode -> model
    -> calibrator. The model estimator is created here; calibrator wraps it.
    """
    params = dict(model_params or {})
    cls = model_class(model_name)
    params.pop("random_state", None)  # pinned centrally via config.RANDOM_STATE

    needs_scale = model_name == "logistic_regression"
    if imbalance == "class_weight":
        # Trees accept class_weight natively; XGBoost uses scale_pos_weight.
        if model_name == "xgboost":
            params.setdefault("scale_pos_weight",
                              round(1.0 / 0.0339, 2))
        else:
            params.setdefault("class_weight", "balanced")

    model = cls(random_state=config.RANDOM_STATE, **params)

    steps = [
        ("features", FeatureEngineer(feature_set=feature_set)),
        ("guard", NumericGuard(scale=needs_scale)),
        ("resample", make_resampler(imbalance)[1]),
        ("encode", TypeOneHot()),
    ]
    # The final step is either the model itself or a calibrator wrapping it;
    # imblearn requires every intermediate step to implement fit+transform, so
    # the model must sit at the end of the chain.
    if calibrator == "none":
        steps.append(("model", model))
    else:
        _, cal = make_calibrator(calibrator, estimator=model)
        steps.append(("model", cal))
    return ImbPipeline(steps)
