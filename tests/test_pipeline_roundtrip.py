"""E12 / G9 / G10: single-artifact round-trip, misuse fail-safes, SMOTE hygiene."""

import numpy as np
import pandas as pd
import pytest

from predictive_maintenance import artifacts, config, data
from predictive_maintenance.preprocess import build_pipeline


@pytest.fixture(scope="module")
def fitted_artifact(tmp_path_factory, df_raw):
    """Fit a small XGBoost Pipeline on a sequential subset and save it."""
    splits = data.make_splits(df_raw, config.REGIME_SEQUENTIAL)
    train = splits["parts"]["train"].head(2000)
    pipe = build_pipeline("xgboost", imbalance="none",
                          model_params=dict(n_estimators=50, max_depth=4,
                                            learning_rate=0.1))
    pipe.fit(train[config.RAW_INPUT_COLUMNS],
             train["Machine failure"].to_numpy())
    out_dir = tmp_path_factory.mktemp("artifact")
    card = artifacts.build_model_card(
        pipe, splits["stats"],
        {"frozen_threshold": 0.1374, "cost_per_1000_at_frozen": 53.5,
         "flag_rate_at_frozen": 0.021, "policy": config.PRIMARY_POLICY,
         "tuned_on": "validation"},
        {}, {}, calibration_method="none",
        feature_set=config.DEFAULT_FEATURE_SET, imbalance="none")
    paths = artifacts.save_artifact(pipe, card, out_dir=out_dir,
                                     frozen_threshold=0.1374)
    return paths, out_dir


def test_raw_row_roundtrip_reproduces_probabilities(fitted_artifact, df_raw):
    paths, out_dir = fitted_artifact
    pipe, _ = artifacts.load_artifact(out_dir)
    rows = df_raw[config.RAW_INPUT_COLUMNS].head(25)
    rt = artifacts.score_records(pipe, rows)
    direct = pipe.predict_proba(rows)[:, 1]
    assert np.allclose(rt["probability"], direct, atol=0.0)
    assert rt["threshold"] == pytest.approx(0.1374)
    assert rt["decision"].dtype.kind == "i"


def test_missing_column_fails_safe(fitted_artifact, df_raw):
    paths, out_dir = fitted_artifact
    pipe, _ = artifacts.load_artifact(out_dir)
    bad = df_raw[config.RAW_INPUT_COLUMNS].head(5).drop(columns=["Torque [Nm]"])
    with pytest.raises(ValueError, match="missing required columns"):
        artifacts.score_records(pipe, bad)


def test_unseen_type_fails_safe(fitted_artifact, df_raw):
    paths, out_dir = fitted_artifact
    pipe, _ = artifacts.load_artifact(out_dir)
    rows = df_raw[config.RAW_INPUT_COLUMNS].head(5).copy()
    rows["Type"] = "X"  # product type unseen at training time
    rt = artifacts.score_records(pipe, rows)
    assert len(rt["probability"]) == 5
    assert np.isfinite(rt["probability"]).all()


def test_all_missing_sensors_fails_safe(fitted_artifact, df_raw):
    paths, out_dir = fitted_artifact
    pipe, _ = artifacts.load_artifact(out_dir)
    rows = df_raw[config.RAW_INPUT_COLUMNS].head(5).copy()
    sensor_cols = [c for c in config.RAW_INPUT_COLUMNS
                   if c not in ("UDI", "Product ID", "Type")]
    rows[sensor_cols] = np.nan
    rt = artifacts.score_records(pipe, rows)
    assert np.isfinite(rt["probability"]).all()


def test_single_dict_record_scores(fitted_artifact, df_raw):
    paths, out_dir = fitted_artifact
    pipe, _ = artifacts.load_artifact(out_dir)
    record = df_raw[config.RAW_INPUT_COLUMNS].iloc[0].to_dict()
    rt = artifacts.score_records(pipe, record)
    assert len(rt["probability"]) == 1


def test_smote_never_creates_fractional_type(df_raw):
    """G5/R5: SMOTENC interpolates Type by mode — no fractional product types."""
    splits = data.make_splits(df_raw, config.REGIME_SEQUENTIAL)
    train = splits["parts"]["train"].head(2000)
    pipe = build_pipeline("random_forest", imbalance="smote",
                          model_params=dict(n_estimators=50, max_depth=6))
    pipe.fit(train[config.RAW_INPUT_COLUMNS],
             train["Machine failure"].to_numpy())
    step = pipe.named_steps["resample"]
    fe = pipe.named_steps["features"].fit(train[config.RAW_INPUT_COLUMNS])
    guarded = pipe.named_steps["guard"].fit_transform(fe.transform(
        train[config.RAW_INPUT_COLUMNS]))
    X_res, y_res = step.fit_resample(guarded,
                                     train["Machine failure"].to_numpy())
    assert set(X_res["Type"].unique()) <= {"L", "M", "H"}
    assert len(X_res) > len(guarded)  # resampling actually happened
