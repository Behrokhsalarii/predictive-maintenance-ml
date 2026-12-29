"""Data loading, contract validation, label/mode audit and split definitions.

Implements Step 1 of the protocol (data contract & provenance) and the split
regimes of G3. The dataset is loaded from the committed, provenance-recorded
copy under ``data/raw`` and verified against its SHA-256 hash.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

EXPECTED_COLUMNS = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

# Physical plausibility ranges used by the contract check (E1).
RANGE_CHECKS = {
    "Air temperature [K]": (270.0, 350.0),
    "Process temperature [K]": (280.0, 360.0),
    "Rotational speed [rpm]": (0.0, 4000.0),
    "Torque [Nm]": (0.0, 200.0),
    "Tool wear [min]": (0.0, 253.0),
}


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def raw_csv_path() -> Path:
    return project_root() / "data" / "raw" / "ai4i2020.csv"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(path: Path | str | None = None) -> pd.DataFrame:
    """Load the raw CSV (UTF-8 BOM tolerated) and verify its SHA-256 hash."""
    path = Path(path) if path is not None else raw_csv_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Run `make fetch` (scripts/fetch_data.py) "
            "to download UCI AI4I 2020."
        )
    digest = sha256_of(path)
    if digest != config.DATA_PROVENANCE["sha256"]:
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: got {digest}, expected "
            f"{config.DATA_PROVENANCE['sha256']}. The file is not the provenance-recorded "
            "UCI AI4I 2020 dataset; refusing to continue."
        )
    df = pd.read_csv(path, encoding="utf-8-sig")
    return df


def validate_contract(df: pd.DataFrame) -> dict:
    """E1: schema, shape, missingness, uniqueness, ranges, Type counts.

    Returns a dict of check results; raises ValueError on any contract breach.
    """
    checks: dict = {}

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    checks["columns"] = {
        "expected": len(EXPECTED_COLUMNS),
        "actual": len(df.columns),
        "missing": missing_cols,
        "extra": extra_cols,
        "ok": not missing_cols and not extra_cols,
    }
    if missing_cols or extra_cols:
        raise ValueError(f"Schema violation: missing={missing_cols}, extra={extra_cols}")

    checks["shape"] = {
        "expected": (config.DATA_PROVENANCE["expected_rows"],
                     config.DATA_PROVENANCE["expected_columns"]),
        "actual": df.shape,
        "ok": df.shape == (config.DATA_PROVENANCE["expected_rows"],
                           config.DATA_PROVENANCE["expected_columns"]),
    }
    if not checks["shape"]["ok"]:
        raise ValueError(f"Shape violation: expected {checks['shape']['expected']}, "
                         f"got {checks['shape']['actual']}")

    checks["missingness"] = {
        "total_missing": int(df.isna().sum().sum()),
        "ok": df.isna().sum().sum() == 0,
    }
    if not checks["missingness"]["ok"]:
        raise ValueError("Contract violation: dataset must have zero missing values")

    checks["udi"] = {
        "unique": int(df["UDI"].is_unique),
        "min": int(df["UDI"].min()),
        "max": int(df["UDI"].max()),
        "ok": df["UDI"].is_unique and df["UDI"].min() == 1 and df["UDI"].max() == 10000,
    }
    if not checks["udi"]["ok"]:
        raise ValueError("Contract violation: UDI must be unique and span 1..10000")

    checks["product_id"] = {
        "unique": int(df["Product ID"].is_unique),
        "ok": df["Product ID"].is_unique,
    }
    if not checks["product_id"]["ok"]:
        raise ValueError("Contract violation: Product ID must be unique")

    type_counts = df["Type"].value_counts().to_dict()
    checks["type_counts"] = {
        "observed": {k: int(type_counts.get(k, 0)) for k in ("L", "M", "H")},
        "expected": {"L": 6000, "M": 2997, "H": 1003},
        "ok": all(type_counts.get(k, 0) == v for k, v in
                  {"L": 6000, "M": 2997, "H": 1003}.items()),
    }
    if not checks["type_counts"]["ok"]:
        raise ValueError(f"Contract violation: unexpected Type counts {type_counts}")

    range_violations = {}
    for col, (lo, hi) in RANGE_CHECKS.items():
        s = df[col]
        n_bad = int(((s < lo) | (s > hi)).sum())
        range_violations[col] = {"range": [lo, hi], "violations": n_bad}
        if n_bad:
            raise ValueError(f"Contract violation: {col} has {n_bad} out-of-range values")
    checks["ranges"] = {"ok": True, "violations": range_violations}

    checks["labels"] = {
        "machine_failure_unique": sorted(df["Machine failure"].unique().tolist()),
        "mode_uniques": {m: sorted(df[m].unique().tolist()) for m in config.MODE_COLUMNS},
        "ok": set(df["Machine failure"].unique()) <= {0, 1}
              and all(set(df[m].unique()) <= {0, 1} for m in config.MODE_COLUMNS),
    }
    if not checks["labels"]["ok"]:
        raise ValueError("Contract violation: label columns must be binary 0/1")

    checks["all_ok"] = True
    return checks


def audit_label_mode_consistency(df: pd.DataFrame) -> dict:
    """E1: quantify and dispose of binary-label vs mode-union disagreements."""
    mode_union = df[config.MODE_COLUMNS].max(axis=1)
    disagree_mask = df["Machine failure"] != mode_union
    mode_pos_bin_neg = int(((mode_union == 1) & (df["Machine failure"] == 0)).sum())
    bin_pos_mode_neg = int(((mode_union == 0) & (df["Machine failure"] == 1)).sum())
    return {
        "n_disagreements": int(disagree_mask.sum()),
        "mode_positive_binary_negative": mode_pos_bin_neg,
        "binary_positive_mode_negative": bin_pos_mode_neg,
        "rows_with_multiple_modes": int(
            df[config.MODE_COLUMNS].sum(axis=1).gt(1).sum()
        ),
        "rows_mode_positive_any": int(mode_union.sum()),
        "disposition": config.LABEL_DEFINITION,
        "disagreement_indices": df.index[disagree_mask].tolist(),
    }


def make_splits(df: pd.DataFrame, regime: str) -> dict:
    """G3 split regimes.

    SEQUENTIAL-BY-UDI: train/val/test are contiguous UDI blocks (production order).
    RANDOM-STRATIFIED: stratified on `Machine failure` with the same seed protocol
    (labelled optimistic/internal sensitivity analysis).
    """
    if regime not in (config.REGIME_SEQUENTIAL, config.REGIME_RANDOM):
        raise ValueError(f"Unknown regime: {regime}")
    fr = config.SPLIT_FRACTIONS
    out: dict = {"regime": regime, "fractions": fr}

    if regime == config.REGIME_SEQUENTIAL:
        ordered = df.sort_values("UDI").reset_index(drop=True)
        n = len(ordered)
        n_train = int(n * fr[0])
        n_val = int(n * fr[1])
        parts = {
            "train": ordered.iloc[:n_train],
            "validation": ordered.iloc[n_train:n_train + n_val],
            "test": ordered.iloc[n_train + n_val:],
        }
        split_bounds = {
            "train_udi": [int(parts["train"]["UDI"].min()), int(parts["train"]["UDI"].max())],
            "validation_udi": [int(parts["validation"]["UDI"].min()),
                               int(parts["validation"]["UDI"].max())],
            "test_udi": [int(parts["test"]["UDI"].min()), int(parts["test"]["UDI"].max())],
        }
        out["split_bounds"] = split_bounds
    else:
        from sklearn.model_selection import train_test_split

        strat = df["Machine failure"]
        train_val, test = train_test_split(
            df, test_size=fr[2], stratify=strat, random_state=config.RANDOM_STATE)
        n_val = int(len(train_val) * (fr[1] / (fr[0] + fr[1])))
        train, validation = train_test_split(
            train_val, test_size=n_val, stratify=train_val["Machine failure"],
            random_state=config.RANDOM_STATE)
        parts = {"train": train, "validation": validation, "test": test}

    stats = {}
    for name, part in parts.items():
        stats[name] = {
            "rows": int(len(part)),
            "positives": int(part["Machine failure"].sum()),
            "prevalence": float(part["Machine failure"].mean()),
            "udi_min": int(part["UDI"].min()),
            "udi_max": int(part["UDI"].max()),
        }
    out["parts"] = parts
    out["stats"] = stats

    # Contract that the sequential split actually respects production order.
    if regime == config.REGIME_SEQUENTIAL:
        assert out["split_bounds"]["train_udi"][1] < out["split_bounds"]["validation_udi"][0]
        assert out["split_bounds"]["validation_udi"][1] < out["split_bounds"]["test_udi"][0]
    return out


def udi_decile_prevalence(df: pd.DataFrame) -> pd.DataFrame:
    """E5: failure prevalence by UDI decile (regime-break diagnostic)."""
    deciles = pd.qcut(df["UDI"], 10, labels=False)
    out = df.assign(_decile=deciles).groupby("_decile")["Machine failure"].agg(
        ["count", "sum", "mean"])
    out.columns = ["rows", "positives", "prevalence"]
    out.index = [f"UDI decile {i + 1} ({i * 1000 + 1}-{i * 1000 + 1000})"
                 for i in out.index]
    return out.reset_index().rename(columns={"index": "decile"})
