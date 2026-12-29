#!/usr/bin/env python3
"""Fetch the UCI AI4I 2020 dataset into data/raw and verify its SHA-256.

Downloads the official ZIP, extracts ai4i2020.csv, verifies the hash recorded
in src/predictive_maintenance/config.py and writes data/raw/provenance.md.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from datetime import date, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

PROVENANCE = {
    "name": "AI4I 2020 Predictive Maintenance Dataset",
    "source": "UCI Machine Learning Repository",
    "url": "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset",
    "download_url": (
        "https://archive.ics.uci.edu/static/public/601/"
        "ai4i+2020+predictive+maintenance+dataset.zip"
    ),
    "license": "CC BY 4.0 (S. Matzka, 2020)",
    "sha256": "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e",
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    zip_path = RAW / "ai4i2020.zip"
    csv_path = RAW / "ai4i2020.csv"
    print(f"Downloading {PROVENANCE['download_url']}")
    urllib.request.urlretrieve(PROVENANCE["download_url"], zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(RAW)
    digest = sha256_of(csv_path)
    if digest != PROVENANCE["sha256"]:
        print(f"ERROR: SHA-256 mismatch: got {digest}, expected {PROVENANCE['sha256']}")
        return 1
    print(f"SHA-256 verified: {digest}")

    prov_path = RAW / "provenance.md"
    prov_path.write_text(
        f"""# Dataset provenance — AI4I 2020 Predictive Maintenance Dataset

- **Name:** {PROVENANCE['name']}
- **Source:** {PROVENANCE['source']}
- **Page:** {PROVENANCE['url']}
- **Download (official ZIP):** {PROVENANCE['download_url']}
- **Licence:** {PROVENANCE['license']}
- **Retrieved:** {date.today().isoformat()}
- **SHA-256:** `{PROVENANCE['sha256']}`
- **Shape:** 10,000 rows x 14 columns (zero missing values)

Attribution: S. Matzka, *AI4I 2020 Predictive Maintenance Dataset*, UCI Machine
Learning Repository, 2020. CC BY 4.0.
""",
        encoding="utf-8",
    )
    print(f"provenance written to {prov_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
