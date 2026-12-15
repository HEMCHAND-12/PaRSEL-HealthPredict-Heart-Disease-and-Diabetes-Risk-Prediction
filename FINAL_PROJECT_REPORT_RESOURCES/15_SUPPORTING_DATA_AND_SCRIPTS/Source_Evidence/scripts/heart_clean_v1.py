"""Versioned, group-safe HEART cleaning evaluation.

This module deliberately writes only new clean_v1 artefacts.  It never
modifies the original heart ledger, saved production model, or figures.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from scripts.hard_timeout import failure_reason, run_with_hard_timeout
from scripts.heart_track import (
    FEATURES,
    TARGET,
    THRESHOLDS,
    _fit_final,
    _metrics,
    _probability_scores,
    select_thresholds,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "cardio_train.csv"
RULES = ROOT / "results" / "cleaning_rules_v1.json"
LEDGER = ROOT / "results" / "heart_clean_v1.csv"
SUMMARY = ROOT / "results" / "heart_clean_v1_summary.json"
SPLIT_PATH = ROOT / "splits" / "heart_clean_v1_group_split.csv"
MANIFEST_PATH = ROOT / "splits" / "heart_clean_v1_group_split_manifest.json"
SEED = 42
VERSION = "clean_v1"
CONFIGS = (
    ("LogitBoost_surrogate", "RFE"),
    ("XGBoost", "none"),
    ("PaRSEL", "LDA"),
    ("PaRSEL", "RFE"),
)
VERSIONS = ("raw_raw", "clean_clean", "clean_rawtest")


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def load_raw() -> pd.DataFrame:
    frame = pd.read_csv(SOURCE, sep=";")
    expected = {"id", *FEATURES, TARGET}
    if set(frame.columns) != expected:
        raise ValueError(f"Unexpected HEART source columns: {list(frame.columns)}")
    return frame


def _rule_masks(frame: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    bmi = frame["weight"] / (frame["height"] / 100) ** 2
    duplicate = frame.duplicated(subset=[*FEATURES, TARGET], keep="first")
    return [
        ("R1", frame[["id", *FEATURES, TARGET]].isna().any(axis=1)),
        ("R2", duplicate),
        ("R3", ~frame["ap_hi"].between(70, 250)),
        ("R4", ~frame["ap_lo"].between(40, 150)),
        ("R5", ~(frame["ap_hi"] > frame["ap_lo"])),
        ("R6", ~frame["height"].between(120, 220)),
        ("R7", ~frame["weight"].between(30, 200)),
        ("R8", ~bmi.between(12, 60)),
    ]


def clean_with_waterfall(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, int | str]]]:
    active = pd.Series(True, index=raw.index)
    rows: list[dict[str, int | str]] = []
    for rule, violation in _rule_masks(raw):
        removed = int((active & violation).sum())
        active &= ~violation
        rows.append({
            "rule": rule,
            "rows_removed_by_rule": removed,
            "rows_removed_by_rule_alone": int(violation.sum()),
            "rows_remaining": int(active.sum()),
        })
    return raw.loc[active].copy(), rows


def group_codes(frame: pd.DataFrame) -> np.ndarray:
    """Stable integer groups: identical 11-input predictor vectors share one code."""
    return pd.factorize(pd.MultiIndex.from_frame(frame.loc[:, FEATURES]), sort=False)[0]


def _fold_indices(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    groups = group_codes(frame)
    train_idx, test_idx = next(splitter.split(frame, frame[TARGET], groups))
    return train_idx, test_idx


def make_group_split(raw: pd.DataFrame) -> pd.DataFrame:
    """Assign every raw source row once, then reuse that group partition for A/B/C."""
    _train_idx, test_idx = _fold_indices(raw)
    partition = np.full(len(raw), "train", dtype=object)
    partition[test_idx] = "test"
    cleaned, _ = clean_with_waterfall(raw)
    kept = raw.index.isin(cleaned.index)
    split = pd.DataFrame({
        "raw_index": raw.index.to_numpy(),
        "partition": partition,
        "clean_v1_keep": kept.astype(int),
    })
    # The split is calculated on raw predictor groups, before cleaning; thus
    # clean B and raw C inherit the same held-out groups.
    return split


def assert_group_safe(train: pd.DataFrame, test: pd.DataFrame) -> None:
    # Codes are local to a frame, so compare actual predictor tuples instead.
    train_keys = set(map(tuple, train.loc[:, FEATURES].itertuples(index=False, name=None)))
    test_keys = set(map(tuple, test.loc[:, FEATURES].itertuples(index=False, name=None)))
    if train_keys & test_keys:
        raise AssertionError(f"shared predictor combinations: {len(train_keys & test_keys)}")


def _derived(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["age"] = out["age"].astype(float) / 365.25
    return out


def _counts(frame: pd.DataFrame) -> dict[str, Any]:
    counts = frame[TARGET].value_counts().sort_index()
    total = len(frame)
    return {
        "rows": total,
        "negative": int(counts.get(0, 0)),
        "positive": int(counts.get(1, 0)),
        "negative_pct": float(counts.get(0, 0) / total) if total else float("nan"),
        "positive_pct": float(counts.get(1, 0) / total) if total else float("nan"),
    }


def datasets(raw: pd.DataFrame, split: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    raw = raw.set_index(raw.index, drop=False)
    train_mask = split.partition.eq("train").to_numpy()
    test_mask = ~train_mask
    clean_mask = split.clean_v1_keep.astype(bool).to_numpy()
    raw_train, raw_test = raw.iloc[train_mask], raw.iloc[test_mask]
    clean_train = raw.iloc[train_mask & clean_mask]
    clean_test = raw.iloc[test_mask & clean_mask]
    assert_group_safe(raw_train, raw_test)
    assert_group_safe(clean_train, clean_test)
    # C uses the raw rows from B's held-out raw predictor groups. This includes
    # the rows dropped by R1--R8 that belong to those groups.
    assert_group_safe(clean_train, raw_test)
    return {
        "raw_raw": (_derived(raw_train), _derived(raw_test)),
        "clean_clean": (_derived(clean_train), _derived(clean_test)),
        "clean_rawtest": (_derived(clean_train), _derived(raw_test)),
    }


def _inner_group_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fit_idx, validation_idx = _fold_indices(train)
    fit, validation = train.iloc[fit_idx], train.iloc[validation_idx]
    assert_group_safe(fit, validation)
    return fit, validation


def _scores(model_name: str, preprocessor: Any, reducer_obj: Any, model: Any, frame: pd.DataFrame) -> np.ndarray:
    if model_name == "PaRSEL":
        return model.predict_proba(frame[FEATURES])[:, 1]
    values = preprocessor.transform(frame[FEATURES])
    if reducer_obj is not None:
        values = reducer_obj.transform(values)
    return _probability_scores(model, values)


def _fit_scores(train: pd.DataFrame, test: pd.DataFrame, model_name: str, reducer_name: str):
    preprocessor, reducer_obj, model = _fit_final(train[FEATURES], train[TARGET], model_name, reducer_name)
    return _scores(model_name, preprocessor, reducer_obj, model, test)


LEDGER_COLUMNS = [
    "run_id", "run_key", "timestamp_utc", "rules_version", "rules_sha256", "dataset_version",
    "record_type", "model", "reducer", "threshold_name", "threshold", "train_rows", "test_rows",
    "accuracy", "precision", "recall", "f1", "specificity", "balanced_accuracy", "roc_auc", "pr_auc",
    "brier_score", "tn", "fp", "fn", "tp", "fit_seconds", "status", "error",
]


def _existing_keys() -> set[str]:
    if not LEDGER.exists():
        return set()
    return {row["run_key"] for row in csv.DictReader(LEDGER.open(newline="", encoding="utf-8"))}


def append(row: dict[str, Any]) -> None:
    if row["run_key"] in _existing_keys():
        raise ValueError(f"Duplicate clean_v1 run key: {row['run_key']}")
    exists = LEDGER.exists() and LEDGER.stat().st_size > 0
    with LEDGER.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEDGER_COLUMNS, lineterminator="\n")
        if not exists:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in LEDGER_COLUMNS})


def run_evaluations(
    raw: pd.DataFrame,
    split: pd.DataFrame,
    rules_sha256: str,
    only_version: str | None = None,
    only_model: str | None = None,
    only_reducer: str | None = None,
) -> None:
    all_sets = datasets(raw, split)
    existing = _existing_keys()
    for version in VERSIONS:
        if only_version is not None and version != only_version:
            continue
        train, test = all_sets[version]
        fit, validation = _inner_group_split(train)
        for model_name, reducer_name in CONFIGS:
            if only_model is not None and model_name != only_model:
                continue
            if only_reducer is not None and reducer_name != only_reducer:
                continue
            attempt_key = f"HEART:CLEAN:{version}:{model_name}:{reducer_name}:attempt:{VERSION}"
            result_prefix = f"HEART:CLEAN:{version}:{model_name}:{reducer_name}"
            if any(key.startswith(result_prefix) and key.endswith(VERSION) for key in existing):
                continue
            started = time.perf_counter()
            base = {
                "run_id": uuid.uuid4().hex[:12], "timestamp_utc": _utc_now(),
                "rules_version": VERSION, "rules_sha256": rules_sha256, "dataset_version": version,
                "model": model_name, "reducer": reducer_name, "train_rows": len(train), "test_rows": len(test),
            }
            try:
                print(f"{version} {model_name}+{reducer_name}: validation fit", flush=True)
                val_scores = run_with_hard_timeout(
                    _fit_scores, fit, validation, model_name, reducer_name, timeout_seconds=600,
                )
                thresholds = select_thresholds(validation[TARGET].to_numpy(dtype=int), val_scores)
                print(f"{version} {model_name}+{reducer_name}: full fit and one test score", flush=True)
                test_scores = run_with_hard_timeout(
                    _fit_scores, train, test, model_name, reducer_name, timeout_seconds=600,
                )
            except (RuntimeError, ValueError, TypeError, ArithmeticError, MemoryError, TimeoutError, OSError, ImportError) as exc:
                append({**base, "run_key": attempt_key, "record_type": "test_attempt", "status": "failed",
                        "fit_seconds": time.perf_counter() - started, "error": failure_reason(exc)})
                existing.add(attempt_key)
                print(f"{version} {model_name}+{reducer_name}: failed: {failure_reason(exc)}", flush=True)
                continue
            append({**base, "run_key": attempt_key, "record_type": "test_attempt", "status": "ok",
                    "fit_seconds": time.perf_counter() - started,
                    "error": "Test scored once after validation-selected thresholds were frozen."})
            existing.add(attempt_key)
            for threshold_name in THRESHOLDS:
                metrics = _metrics(test[TARGET].to_numpy(dtype=int), test_scores, thresholds[threshold_name])
                key = f"{result_prefix}:{threshold_name}:{VERSION}"
                append({**base, "run_id": uuid.uuid4().hex[:12], "run_key": key, "record_type": "test_evaluation",
                        "threshold_name": threshold_name, "threshold": thresholds[threshold_name],
                        "fit_seconds": time.perf_counter() - started, "status": "ok", **metrics})
                existing.add(key)
            print(f"{version} {model_name}+{reducer_name}: recorded", flush=True)




def write_summary(raw: pd.DataFrame, split: pd.DataFrame, rules_sha256: str) -> dict[str, Any]:
    clean, waterfall = clean_with_waterfall(raw)
    all_sets = datasets(raw, split)
    set_summary = {
        key: {"train": _counts(train), "test": _counts(test)}
        for key, (train, test) in all_sets.items()
    }
    summary = {
        "version": VERSION,
        "rules_sha256": rules_sha256,
        "source_rows": len(raw),
        "waterfall": waterfall,
        "clean_final": _counts(clean),
        "splits": set_summary,
        "clean_rawtest_definition": (
            "Training rows are clean_v1-kept rows in the group-safe training partition. "
            "Test rows are every raw row in the same held-out predictor groups as clean_clean, "
            "including rows removed by R1-R8 within those held-out groups."
        ),
    }
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_split(raw: pd.DataFrame) -> pd.DataFrame:
    split = make_group_split(raw)
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(SPLIT_PATH, index=False)
    manifest = {
        "version": VERSION, "seed": SEED, "ratio": "80/20 via StratifiedGroupKFold(n_splits=5)",
        "source_sha256": _hash(SOURCE), "rules_sha256": _hash(RULES),
        "raw_train_rows": int(split.partition.eq("train").sum()),
        "raw_test_rows": int(split.partition.eq("test").sum()),
        "clean_train_rows": int((split.partition.eq("train") & split.clean_v1_keep.eq(1)).sum()),
        "clean_test_rows": int((split.partition.eq("test") & split.clean_v1_keep.eq(1)).sum()),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return split


def load_or_build_split(raw: pd.DataFrame, rules_sha256: str) -> pd.DataFrame:
    """Reuse the immutable clean_v1 assignment after validating its provenance."""
    if SPLIT_PATH.exists() and MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if manifest.get("source_sha256") == _hash(SOURCE) and manifest.get("rules_sha256") == rules_sha256:
            split = pd.read_csv(SPLIT_PATH)
            if len(split) == len(raw) and set(split.columns) == {"raw_index", "partition", "clean_v1_keep"}:
                return split
    return build_split(raw)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("split", "run", "summary"), nargs="?", default="run")
    parser.add_argument("--version", choices=VERSIONS)
    parser.add_argument("--model", choices=tuple(model for model, _ in CONFIGS))
    parser.add_argument("--reducer", choices=tuple(reducer for _, reducer in CONFIGS))
    args = parser.parse_args()
    raw = load_raw()
    rules_sha256 = _hash(RULES)
    split = load_or_build_split(raw, rules_sha256)
    summary = write_summary(raw, split, rules_sha256)
    if args.command == "run":
        run_evaluations(raw, split, rules_sha256, args.version, args.model, args.reducer)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
