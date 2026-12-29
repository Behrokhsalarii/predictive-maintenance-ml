"""Row-wise feature engineering.

`FeatureEngineer` is a stateless (fit-free) transformer that turns a RAW
ai4i2020 row — UDI, Product ID, Type and the five sensor columns — into the
sanitised modelling matrix. It is the first step of the shipped Pipeline, so a
caller never has to recreate Temp_diff / Power / Overstrain_index by hand
(G9, R10).

Sanitised names: the bracketed units of the raw columns (`Torque [Nm]`, …) are
stripped into the column names at this layer, which is what makes XGBoost 3.x
accept the feature names on a fresh install (the regression fixed in E12/G10).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config

# Ordered output columns of the feature layer (numeric block, then Type kept
# as a native categorical for the resamplers / one-hot encoder downstream).
_NUMERIC_ORDER = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "temp_diff_k",
    "power_w",
    "overstrain_index",
    "torque_per_wear",
    "speed_per_wear",
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Row-wise engineering of raw ai4i2020 rows.

    Parameters
    ----------
    feature_set : str
        One of ``config.FEATURE_SETS`` — selects which engineered columns are
        emitted (used by the E4 ablation ladder).
    """

    def __init__(self, feature_set: str = config.DEFAULT_FEATURE_SET):
        self.feature_set = feature_set

    # -- fit is a no-op: every transformation is row-wise and deterministic --
    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureEngineer expects a raw ai4i2020 DataFrame")
        missing = [c for c in config.RAW_INPUT_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"Raw input missing required columns: {missing}")
        if self.feature_set not in config.FEATURE_SETS:
            raise ValueError(f"Unknown feature_set: {self.feature_set}")
        self.numeric_columns_ = list(config.FEATURE_SETS[self.feature_set])
        self.output_columns_ = self.numeric_columns_ + ["Type"]
        return self

    def transform(self, X):
        df = X.copy()
        # Sanitise raw sensor names into model-safe identifiers.
        df = df.rename(columns=config.FEATURE_NAME_MAPPING)

        air_t = df["air_temperature_k"].astype(float)
        proc_t = df["process_temperature_k"].astype(float)
        speed = df["rotational_speed_rpm"].astype(float)
        torque = df["torque_nm"].astype(float)
        wear = df["tool_wear_min"].astype(float)

        engineered = pd.DataFrame(index=df.index)
        engineered["temp_diff_k"] = proc_t - air_t
        engineered["power_w"] = torque * speed * (2.0 * np.pi / 60.0)
        engineered["overstrain_index"] = wear * torque
        # Ratio extras are safe: tool_wear is 0 only on rows where the ratio is
        # undefined; those rows get NaN and are handled by the imputer guard.
        engineered["torque_per_wear"] = torque / wear.replace(0, np.nan)
        engineered["speed_per_wear"] = speed / wear.replace(0, np.nan)

        combined = pd.concat([df, engineered], axis=1, join="outer")
        numeric = combined[self.numeric_columns_].astype(float)
        cat = df[["Type"]].astype("string")
        out = pd.concat([numeric, cat], axis=1)
        return out[self.output_columns_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.output_columns_, dtype=object)


def groups_of(feature_name: str) -> str:
    """Feature grouping used by the grouped permutation importance (G8).

    For permutation importance the names are the RAW input columns; for SHAP
    they are the feature-layer / one-hot encoded names.
    """
    raw_sensors = tuple(config.FEATURE_NAME_MAPPING.keys())
    sanitised_sensors = tuple(config.FEATURE_NAME_MAPPING.values())
    if feature_name in raw_sensors or feature_name in sanitised_sensors:
        return "raw_sensors"
    if feature_name in config.RULE_VARIABLES:
        return "rule_variables"
    if feature_name in config.RATIO_EXTRAS:
        return "ratio_extras"
    if feature_name == "Type" or feature_name.startswith("Type"):
        return "type_categorical"
    if feature_name in ("UDI", "Product ID"):
        return "identifiers"
    return "other"
