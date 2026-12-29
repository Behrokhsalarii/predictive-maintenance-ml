"""Feature layer: sanitised names, feature policy, forbidden columns."""

import numpy as np

from predictive_maintenance import config
from predictive_maintenance.features import FeatureEngineer


def test_sanitised_names_are_xgboost_safe(df_raw):
    fe = FeatureEngineer(config.DEFAULT_FEATURE_SET)
    out = fe.fit_transform(df_raw)
    for col in out.columns:
        assert "[" not in col and "]" not in col and " " not in col
        assert col.isidentifier()


def test_forbidden_columns_never_appear(df_raw):
    fe = FeatureEngineer(config.DEFAULT_FEATURE_SET)
    out = fe.fit_transform(df_raw)
    forbidden = ["UDI", "Product ID", "Machine failure", *config.MODE_COLUMNS]
    assert not (set(out.columns) & set(forbidden))


def test_rule_variables_match_physics(df_raw):
    fe = FeatureEngineer(config.DEFAULT_FEATURE_SET).fit(df_raw)
    out = fe.transform(df_raw)
    expected_power = (df_raw["Torque [Nm]"] * df_raw["Rotational speed [rpm]"]
                      * (2 * np.pi / 60.0))
    expected_overstrain = df_raw["Tool wear [min]"] * df_raw["Torque [Nm]"]
    expected_temp_diff = df_raw["Process temperature [K]"] - df_raw["Air temperature [K]"]
    assert np.allclose(out["power_w"], expected_power)
    assert np.allclose(out["overstrain_index"], expected_overstrain)
    assert np.allclose(out["temp_diff_k"], expected_temp_diff)


def test_feature_sets_control_output(df_raw):
    fe_raw = FeatureEngineer("raw").fit(df_raw)
    out_raw = fe_raw.transform(df_raw)
    assert "temp_diff_k" not in out_raw.columns
    assert "power_w" not in out_raw.columns

    fe_all = FeatureEngineer("all+ratio_extras").fit(df_raw)
    out_all = fe_all.transform(df_raw)
    for col in config.FEATURE_SETS["all+ratio_extras"]:
        assert col in out_all.columns


def test_row_wise_determinism(df_raw):
    fe = FeatureEngineer(config.DEFAULT_FEATURE_SET).fit(df_raw)
    a = fe.transform(df_raw)
    b = fe.transform(df_raw)
    assert a.equals(b)


def test_missing_input_column_raises(df_raw):
    fe = FeatureEngineer(config.DEFAULT_FEATURE_SET)
    bad = df_raw.drop(columns=["Torque [Nm]"])
    try:
        fe.fit(bad)
    except ValueError as exc:
        assert "Torque [Nm]" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for missing raw column")
