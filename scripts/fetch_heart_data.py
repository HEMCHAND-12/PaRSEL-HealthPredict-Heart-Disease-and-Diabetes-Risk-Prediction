"""Fetch original UCI clinical heart data, with immutable source provenance.

This is a separate coronary-disease benchmark, not the unidentified 50,000-row
Table 12 snapshot and not an external test of the eleven-input cardio model.
"""
from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

from scripts.run_queue import durable_marker, now

ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/static/public/45/heart%2Bdisease.zip"
PAGE = "https://archive.ics.uci.edu/dataset/45/heart+disease"
FILES = {"processed.cleveland.data": "development", "processed.hungarian.data": "external"}
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
           "exang", "oldpeak", "slope", "ca", "thal", "num"]
FEATURES = COLUMNS[:10]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def validate_table(raw):
    import csv

    import numpy as np
    import pandas as pd
    records = list(csv.reader(io.StringIO(raw.decode()), strict=True))
    if not records or any(len(row) != len(COLUMNS) for row in records):
        raise ValueError("Invalid native UCI column count")
    frame = pd.read_csv(io.BytesIO(raw), header=None, names=COLUMNS, na_values="?")
    if frame.empty or frame.shape[1] != 14:
        raise ValueError("Invalid native UCI table")
    frame = frame.apply(pd.to_numeric, errors="raise")
    if frame.num.isna().any() or not set(frame.num.unique()) <= {0, 1, 2, 3, 4}:
        raise ValueError("Unexpected angiographic target coding")
    if np.isinf(frame.to_numpy()).any():
        raise ValueError("Infinite native values")
    return frame


def fetch(root=ROOT):
    folder = root / "data" / "uci_heart"
    provenance = folder / "provenance.json"
    if provenance.exists():
        record = json.loads(provenance.read_text())
        for name, item in record["files"].items():
            if sha256((folder / name).read_bytes()) != item["sha256"]:
                raise ValueError("Native data/provenance mismatch; refusing replacement")
        return record
    request = urllib.request.Request(URL, headers={"User-Agent": "PaRSEL-reproduction/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        raw_zip = response.read(5_000_001)
    if len(raw_zip) > 5_000_000:
        raise ValueError("UCI download exceeded size cap")
    extracted = {}
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as archive:
        for name in FILES:
            if archive.getinfo(name).file_size > 1_000_000:
                raise ValueError("UCI member exceeded size cap")
            raw = archive.read(name)
            table = validate_table(raw)
            extracted[name] = (raw, len(table))
    folder.mkdir(parents=True, exist_ok=True)
    for name, (raw, _) in extracted.items():
        path = folder / name
        if path.exists():
            if path.read_bytes() != raw:
                raise ValueError("Native source already exists with different bytes")
        else:
            with path.open("xb") as stream:
                stream.write(raw)
    record = {
        "dataset_id": "uci_heart_cleveland_hungary_shared10_v1", "retrieved_at": now(),
        "source_url": PAGE, "download_url": URL, "archive_sha256": sha256(raw_zip),
        "doi": "10.24432/C52P4X", "license": "CC BY 4.0",
        "citation": "Janosi, Steinbrunn, Pfisterer & Detrano (1989), Heart Disease, UCI ML Repository",
        "files": {name: {"sha256": sha256(raw), "rows": count, "role": FILES[name]}
                  for name, (raw, count) in extracted.items()},
        "features": FEATURES, "target": "num > 0 (angiographic coronary disease)",
        "scope": "Separate clinical-feature extension; not Table 12 replication or validation of the cardio app",
        "selection_basis": "Original institutional source, documented variables and separate hospital cohorts; chosen before model scores",
        "excluded_predictors": {"ca": "angiographic vessel measurement", "thal": "specialised test not shared reliably across cohorts",
                                "slope": "restricted to a predefined ten-feature panel shared with the Hungarian source"},
        "split": "Cleveland development; Hungary external. Remove any exact shared-predictor duplicates from development only, without consulting external labels.",
        "limitations": "Small historical clinical cohorts, missing measurements and hospital/domain shift. Patient IDs are unavailable; duplicate-predictor grouping cannot guarantee patient-level disjointness.",
        "paper_table12_snapshot": "unverified: exact 50,000-row source and author code not located",
    }
    if not durable_marker(provenance, record):
        raise ValueError("Concurrent provenance creation; inspect files before continuing")
    return record


if __name__ == "__main__":
    print(json.dumps(fetch(), indent=2))
