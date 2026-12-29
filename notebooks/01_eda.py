# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---
"""01_eda — Exploratory data analysis with regime and per-mode honesty.

Executed outputs are committed. This notebook covers E1 (contract,
label/mode consistency) and the E5 regime diagnostics (UDI deciles, per-mode
feature distributions).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd().resolve()
for _cand in [Path.cwd(), *Path.cwd().parents]:
    if (_cand / "src" / "predictive_maintenance" / "__init__.py").exists():
        ROOT = _cand.resolve()
        break
sys.path.insert(0, str(ROOT / "src"))

from predictive_maintenance import config, data  # noqa: E402

plt.rcParams["figure.dpi"] = 110

# ---------------------------------------------------------------------------
# Load + data contract (E1)
# ---------------------------------------------------------------------------
df = data.load_raw()
print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns "
      f"(SHA-256 verified against provenance).")

checks = data.validate_contract(df)
print("\nData contract checks:")
for name in ("shape", "missingness", "udi", "product_id", "type_counts", "ranges", "labels"):
    print(f"  {name:14s}: {checks[name]}")

audit = data.audit_label_mode_consistency(df)
print("\nLabel vs mode-union consistency:")
print(f"  disagreements:            {audit['n_disagreements']}")
print(f"  mode+/binary-:            {audit['mode_positive_binary_negative']}")
print(f"  binary+/mode-:            {audit['binary_positive_mode_negative']}")
print(f"  rows with multiple modes: {audit['rows_with_multiple_modes']}")
print(f"  disposition: {audit['disposition'][:120]} ...")

# ---------------------------------------------------------------------------
# Class / mode distributions
# ---------------------------------------------------------------------------
print("\nFailure mode counts:")
print(df[config.MODE_COLUMNS].sum().to_string())
print(f"\nMachine failure prevalence: {df['Machine failure'].mean():.4f} "
      f"({df['Machine failure'].sum()} positives)")

# ---------------------------------------------------------------------------
# E5: UDI regime diagnostics (the sequential-regime justification)
# ---------------------------------------------------------------------------
dec = data.udi_decile_prevalence(df)
print("\nFailure prevalence by UDI decile:")
print(dec.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 3.5))
colors = ["#d62728" if p > 0.05 else "#1f77b4" for p in dec["prevalence"]]
ax.bar(range(len(dec)), dec["prevalence"], color=colors)
ax.set_xticks(range(len(dec)))
ax.set_xticklabels([d.split(" ")[1] for d in dec["decile"]], rotation=45)
ax.set_ylabel("failure prevalence")
ax.set_title("Failure prevalence by UDI decile — the regime break "
             "(decile 5 carries ~13% of failures)")
ax.axhline(df["Machine failure"].mean(), ls="--", c="grey", lw=1,
           label="overall prevalence")
ax.legend()
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------------
# Per-mode feature distributions (the rule structure is visible in the data)
# ---------------------------------------------------------------------------
from predictive_maintenance.features import FeatureEngineer  # noqa: E402

fe = FeatureEngineer(config.DEFAULT_FEATURE_SET)
feat = fe.fit_transform(df)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
specs = [("temp_diff_k", "HDF"), ("power_w", "PWF"), ("overstrain_index", "OSF")]
for ax, (col, mode) in zip(axes, specs):
    for flag, color, lab in [(0, "#1f77b4", "no mode"), (1, "#d62728", mode)]:
        vals = feat.loc[df[mode] == flag, col]
        ax.hist(vals, bins=40, alpha=0.55, color=color, label=lab)
    ax.set_title(f"{col} by {mode} flag")
    ax.set_xlabel(col)
    ax.legend()
plt.tight_layout()
plt.show()

# Tool wear vs TWF: the stochastic threshold and the irreducible ceiling
fig, ax = plt.subplots(figsize=(7, 3.5))
wear = feat["tool_wear_min"]
ax.scatter(wear[df["TWF"] == 1], np.random.default_rng(0).normal(0, 0.5, int(df["TWF"].sum())),
           s=8, c="#d62728", label="TWF=1", alpha=0.7)
ax.scatter(wear[df["TWF"] == 0], np.random.default_rng(1).normal(0, 0.5, int((df["TWF"] == 0).sum())),
           s=3, c="#1f77b4", label="TWF=0", alpha=0.4)
ax.axvline(200, ls="--", c="black", lw=1, label="documented wear threshold (200 min)")
ax.set_xlabel("tool wear [min]")
ax.set_yticks([])
ax.set_title("TWF fires stochastically above 200 min wear — irreducible ceiling")
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()

# Type x failure rate
print("\nFailure rate by product type:")
print(df.groupby("Type")["Machine failure"].agg(["count", "sum", "mean"]).to_string())

print("\nEDA complete. Key findings:")
print("1. Zero missingness; UDI is a strict 1..10000 sequence (production order).")
print("2. 27 label/mode disagreements — quantified, dispositioned, never hidden.")
print("3. Failure prevalence is regime-dependent (UDI decile 5 ~13% vs ~2% elsewhere) "
      "=> sequential evaluation is mandatory as the primary regime.")
print("4. Per-mode feature distributions expose the deterministic simulator rules "
      "(HDF/PWF/OSF) and the stochastic TWF threshold.")
