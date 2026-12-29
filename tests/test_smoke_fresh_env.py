"""G10 / E12: fresh-install smoke tests.

Regression guard for the historical XGBoost feature-name crash: bracketed
column names such as ``Torque [Nm]`` were rejected by XGBoost 3.x during fit.
The feature layer must sanitise names before any tree model sees them, and
every model family must train end-to-end from a clean import on current
library versions.
"""

import numpy as np

from predictive_maintenance import config, data
from predictive_maintenance.preprocess import build_pipeline


def _subset(df_raw):
    splits = data.make_splits(df_raw, config.REGIME_SEQUENTIAL)
    train = splits["parts"]["train"].head(1500)
    return train[config.RAW_INPUT_COLUMNS], train["Machine failure"].to_numpy()


def test_all_model_families_train_end_to_end(df_raw):
    X, y = _subset(df_raw)
    for name in config.MODEL_NAMES:
        params = dict(n_estimators=50, max_depth=4, learning_rate=0.1) \
            if name in ("xgboost", "lightgbm") else \
            (dict(n_estimators=50, max_depth=6) if name == "random_forest"
             else dict(C=1.0, max_iter=500))
        pipe = build_pipeline(name, imbalance="none", model_params=params)
        pipe.fit(X, y)
        prob = pipe.predict_proba(X)[:, 1]
        assert prob.shape == (len(X),)
        assert np.isfinite(prob).all()
        assert 0.0 <= prob.min() and prob.max() <= 1.0


def test_xgboost_fits_with_bracketed_raw_columns(df_raw):
    """The raw CSV has 'Torque [Nm]'-style names; XGBoost must never see them."""
    X, y = _subset(df_raw)
    assert any("[" in c for c in X.columns)  # raw names are bracketed
    pipe = build_pipeline("xgboost", imbalance="none",
                          model_params=dict(n_estimators=50, max_depth=4,
                                            learning_rate=0.1))
    pipe.fit(X, y)  # must not raise ValueError about feature names


def test_calibrated_pipeline_trains(df_raw):
    X, y = _subset(df_raw)
    pipe = build_pipeline("xgboost", imbalance="none", calibrator="isotonic",
                          model_params=dict(n_estimators=50, max_depth=4,
                                            learning_rate=0.1))
    pipe.fit(X, y)
    prob = pipe.predict_proba(X)[:, 1]
    assert np.isfinite(prob).all()


def test_no_warnings_globally_suppressed():
    # The historical notebook called warnings.filterwarnings("ignore"); the
    # package must not do that anywhere.
    import predictive_maintenance
    import pathlib

    pkg_dir = pathlib.Path(predictive_maintenance.__file__).parent
    for py in pkg_dir.rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert 'filterwarnings("ignore")' not in text
        assert "filterwarnings('ignore')" not in text
