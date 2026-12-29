"""G3: split regimes — sequential ordering, stratification, prevalence stats."""

import numpy as np

from predictive_maintenance import config, data


def test_sequential_split_respects_udi_order(df_raw):
    splits = data.make_splits(df_raw, config.REGIME_SEQUENTIAL)
    bounds = splits["split_bounds"]
    assert bounds["train_udi"][1] < bounds["validation_udi"][0]
    assert bounds["validation_udi"][1] < bounds["test_udi"][0]
    parts = splits["parts"]
    assert len(parts["train"]) == 6000
    assert len(parts["validation"]) == 2000
    assert len(parts["test"]) == 2000
    # no row is shared between parts
    assert not set(parts["train"].index) & set(parts["test"].index)


def test_random_split_is_stratified(df_raw):
    splits = data.make_splits(df_raw, config.REGIME_RANDOM)
    for name in ("train", "validation", "test"):
        prev = splits["stats"][name]["prevalence"]
        assert abs(prev - df_raw["Machine failure"].mean()) < 0.01


def test_split_stats_report_positives(df_raw):
    splits = data.make_splits(df_raw, config.REGIME_SEQUENTIAL)
    for name in ("train", "validation", "test"):
        s = splits["stats"][name]
        assert s["rows"] > 0
        assert s["positives"] == int(splits["parts"][name]["Machine failure"].sum())
        assert 0.0 <= s["prevalence"] <= 1.0


def test_udi_decile_prevalence_anomaly(df_raw):
    dec = data.udi_decile_prevalence(df_raw)
    assert len(dec) == 10
    # the documented regime break: one decile carries a large share of failures
    assert dec["positives"].max() >= 100
    assert dec["prevalence"].max() > 0.05
    assert dec["prevalence"].min() < 0.03
