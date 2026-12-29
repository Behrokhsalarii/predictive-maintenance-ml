#!/usr/bin/env python3
"""Locked-test evaluation (Step 11, E11, G3, G6).

Loads the shipped artifact and evaluates it ONCE per regime on the frozen
test sets:
  * SEQUENTIAL-BY-UDI (primary, honest regime)
  * RANDOM-STRATIFIED (optimistic sensitivity regime)

Reports binary metrics with bootstrap CIs, per-mode recall with counts,
per-Type metrics with small-n flags, calibration, and cost at the frozen
threshold. The test sets are never tuned on.

Usage:  python scripts/evaluate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from predictive_maintenance import artifacts, config, data, evaluate  # noqa: E402


def locked_test(pipeline, threshold: float, regime: str,
                splits: dict, card: dict) -> dict:
    part = splits["parts"]["test"]
    X = part[config.RAW_INPUT_COLUMNS]
    y = part["Machine failure"].to_numpy()
    prob = pipeline.predict_proba(X)[:, 1]
    y_pred = (prob >= threshold).astype(int)

    bundle = {
        "binary_at_frozen_threshold": evaluate.binary_metrics(y, prob, threshold),
        "ci": {
            "pr_auc": evaluate.bootstrap_metric(y, prob, evaluate.average_precision_score),
            "roc_auc": evaluate.bootstrap_metric(y, prob, evaluate.roc_auc_score),
            "recall": evaluate.bootstrap_metric(y, y_pred,
                                                lambda a, b: evaluate.recall_score(a, b,
                                                                                  zero_division=0)),
            "precision": evaluate.bootstrap_metric(y, y_pred,
                                                   lambda a, b: evaluate.precision_score(a, b,
                                                                                         zero_division=0)),
        },
        "per_mode_recall": evaluate.per_mode_recall(part[config.MODE_COLUMNS], y_pred),
        "per_type": evaluate.per_type_metrics(part, y_pred, prob, threshold),
        "calibration": evaluate.calibration_diagnostics(y, prob),
        "reliability": evaluate.reliability_curve(y, prob),
        # Cost is evaluated AT the frozen threshold — never re-optimised on test.
        "cost_at_frozen": evaluate.cost_at_threshold(
            y, prob, threshold, config.PRIMARY_POLICY["fn_fp_ratio"],
            config.PRIMARY_POLICY["c_fp"]),
    }
    return {"regime": regime, "split_stats": splits["stats"],
            "frozen_threshold": threshold, **bundle}


def main() -> int:
    pipeline, card = artifacts.load_artifact()
    threshold = card["artifact"]["frozen_threshold"]
    df = data.load_raw()

    results: dict = {"frozen_threshold": threshold,
                     "primary_policy": config.PRIMARY_POLICY}
    regimes = [config.REGIME_SEQUENTIAL, config.REGIME_RANDOM]
    for regime in regimes:
        splits = data.make_splits(df, regime)
        print(f"[locked test] {regime} "
              f"(test: {splits['stats']['test']['rows']} rows, "
              f"{splits['stats']['test']['positives']} positives)", flush=True)
        results[regime] = locked_test(pipeline, threshold, regime, splits, card)

    # validation-vs-test delta commentary inputs
    metrics_path = ROOT / "artifacts" / "metrics" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics["locked_test"] = results
    metrics_path.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    seq = results[config.REGIME_SEQUENTIAL]
    rnd = results[config.REGIME_RANDOM]
    print("\n=== Locked-test headline (primary regime: SEQUENTIAL-BY-UDI) ===")
    b = seq["binary_at_frozen_threshold"]
    print(f"  PR-AUC {b['pr_auc']:.4f} | ROC-AUC {b['roc_auc']:.4f} | "
          f"Recall {b['recall']:.3f} ({b['confusion']['TP']}/{b['n_positives']}) | "
          f"Precision {b['precision']:.3f}")
    for mode, m in seq["per_mode_recall"].items():
        print(f"  {mode}: recall {m['recall'] if m['recall'] is not None else float('nan'):.3f} "
              f"({m['caught']}/{m['n']})")
    print(f"\n=== Sensitivity regime (RANDOM-STRATIFIED) ===")
    b2 = rnd["binary_at_frozen_threshold"]
    print(f"  PR-AUC {b2['pr_auc']:.4f} | ROC-AUC {b2['roc_auc']:.4f} | "
          f"Recall {b2['recall']:.3f} | Precision {b2['precision']:.3f}")
    print(f"\nResults appended to {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
