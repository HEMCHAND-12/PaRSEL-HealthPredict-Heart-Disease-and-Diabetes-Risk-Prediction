from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import pandas as pd

from scripts.heart_clean_v1 import SPLIT_PATH, assert_group_safe, clean_with_waterfall


def test_clean_v1_waterfall_is_ordered_and_nonincreasing() -> None:
    frame = pd.DataFrame({
        "id": [1, 2, 3], "age": [10_000, 10_000, 10_000], "gender": [1, 1, 1],
        "height": [170, 170, 90], "weight": [70, 70, 70], "ap_hi": [120, 120, 120],
        "ap_lo": [80, 80, 80], "cholesterol": [1, 1, 1], "gluc": [1, 1, 1],
        "smoke": [0, 0, 0], "alco": [0, 0, 0], "active": [1, 1, 1], "cardio": [0, 0, 1],
    })
    cleaned, waterfall = clean_with_waterfall(frame)
    assert [row["rule"] for row in waterfall] == [f"R{i}" for i in range(1, 9)]
    assert len(cleaned) == 1
    assert all(a["rows_remaining"] >= b["rows_remaining"] for a, b in pairwise(waterfall))


def test_saved_clean_v1_group_split_has_zero_shared_predictors() -> None:
    split = pd.read_csv(SPLIT_PATH)
    raw = pd.read_csv("data/cardio_train.csv", sep=";")
    train = raw.iloc[split.partition.eq("train").to_numpy()]
    test = raw.iloc[split.partition.eq("test").to_numpy()]
    assert_group_safe(train, test)
    manifest = json.loads(Path("splits/heart_clean_v1_group_split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "clean_v1"
