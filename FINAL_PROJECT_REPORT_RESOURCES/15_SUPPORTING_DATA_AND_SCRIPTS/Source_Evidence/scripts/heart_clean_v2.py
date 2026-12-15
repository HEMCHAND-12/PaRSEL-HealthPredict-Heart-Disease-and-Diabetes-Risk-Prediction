"""One-shot, group-safe rerun of the pre-registered HEART clean_v1 rules.

This is an evaluation-protocol repair for clean_v1.  It reuses the immutable
rules and raw-group assignment, but writes only clean_v2 artefacts.  Each
configuration receives an append-only attempt marker *before* any fitting. A
marker blocks every later submission of that configuration, including after an
interruption, so no configuration can silently receive a second test score.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.hard_timeout import failure_reason, run_with_hard_timeout
from scripts.heart_clean_v1 import (
    CONFIGS,
    LEDGER_COLUMNS,
    RULES,
    SOURCE,
    THRESHOLDS,
    VERSIONS,
    _fit_scores,
    _inner_group_split,
    _metrics,
    datasets,
    load_or_build_split,
    load_raw,
    select_thresholds,
)

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "results" / "heart_clean_v2.csv"
SUMMARY = ROOT / "results" / "heart_clean_v2_summary.json"
VERSION = "clean_v2"


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _keys() -> set[str]:
    if not LEDGER.exists():
        return set()
    with LEDGER.open(newline="", encoding="utf-8") as handle:
        return {row["run_key"] for row in csv.DictReader(handle)}


def _append(row: dict[str, Any]) -> None:
    if row["run_key"] in _keys():
        raise ValueError(f"Duplicate clean_v2 run key: {row['run_key']}")
    exists = LEDGER.exists() and LEDGER.stat().st_size > 0
    with LEDGER.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEDGER_COLUMNS, lineterminator="\n")
        if not exists:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in LEDGER_COLUMNS})
        handle.flush()
        os.fsync(handle.fileno())


def _base(
    version: str, model: str, reducer: str, train_rows: int, test_rows: int, rules_hash: str
) -> dict[str, Any]:
    return {
        "run_id": uuid.uuid4().hex[:12],
        "timestamp_utc": _timestamp(),
        "rules_version": "clean_v1_rules_reused",
        "rules_sha256": rules_hash,
        "dataset_version": version,
        "model": model,
        "reducer": reducer,
        "train_rows": train_rows,
        "test_rows": test_rows,
    }


def run(
    only_version: str | None, only_model: str | None, only_reducer: str | None,
    run_version: str = VERSION, stack_timeout: int = 600,
) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_version):
        raise ValueError("run_version must contain only letters, numbers, underscores or hyphens")
    raw = load_raw()
    rules_hash = _hash(RULES)
    split = load_or_build_split(raw, rules_hash)
    all_sets = datasets(raw, split)
    for version in VERSIONS:
        if only_version and version != only_version:
            continue
        train, test = all_sets[version]
        fit, validation = _inner_group_split(train)
        for model, reducer in CONFIGS:
            if only_model and model != only_model:
                continue
            if only_reducer and reducer != only_reducer:
                continue
            prefix = f"HEART:CLEAN:{version}:{model}:{reducer}"
            attempt_key = f"{prefix}:attempt:{run_version}"
            if run_version != VERSION and LEDGER.exists():
                with LEDGER.open(newline="", encoding="utf-8") as stream:
                    already_scored = any(
                        row["run_key"].startswith(prefix + ":")
                        and row.get("record_type") == "test_evaluation"
                        and row.get("status") == "ok"
                        for row in csv.DictReader(stream)
                    )
                if already_scored:
                    print(f"{version} {model}+{reducer}: already scored under an earlier version; skipped", flush=True)
                    continue
            if attempt_key in _keys():
                print(f"{version} {model}+{reducer}: prior attempt marker exists; skipped", flush=True)
                continue
            base = _base(version, model, reducer, len(train), len(test), rules_hash)
            timeout = stack_timeout if model == "PaRSEL" else 600
            # This durable marker precedes all work, including validation.
            _append({
                **base,
                "run_key": attempt_key,
                "record_type": "test_attempt_started",
                "status": "started",
                "error": f"Attempt persisted before fitting; no retry under this version. Per-fit timeout={timeout}s.",
            })
            started = time.perf_counter()
            try:
                print(f"{version} {model}+{reducer}: validation", flush=True)
                validation_scores = run_with_hard_timeout(
                    _fit_scores, fit, validation, model, reducer, timeout_seconds=timeout,
                )
                thresholds = select_thresholds(validation["cardio"].to_numpy(dtype=int), validation_scores)
                print(f"{version} {model}+{reducer}: full fit and one test score", flush=True)
                test_scores = run_with_hard_timeout(
                    _fit_scores, train, test, model, reducer, timeout_seconds=timeout,
                )
            except (RuntimeError, ValueError, TypeError, ArithmeticError, MemoryError, TimeoutError, OSError, ImportError) as error:
                _append({
                    **base,
                    "run_id": uuid.uuid4().hex[:12],
                    "run_key": f"{prefix}:failure:{run_version}",
                    "record_type": "test_attempt_terminal",
                    "status": "failed",
                    "fit_seconds": time.perf_counter() - started,
                    "error": failure_reason(error),
                })
                print(f"{version} {model}+{reducer}: failed: {failure_reason(error)}", flush=True)
                continue
            for point in THRESHOLDS:
                _append({
                    **base,
                    "run_id": uuid.uuid4().hex[:12],
                    "run_key": f"{prefix}:{point}:{run_version}",
                    "record_type": "test_evaluation",
                    "threshold_name": point,
                    "threshold": thresholds[point],
                    "fit_seconds": time.perf_counter() - started,
                    "status": "ok",
                    **_metrics(test["cardio"].to_numpy(dtype=int), test_scores, thresholds[point]),
                })
            print(f"{version} {model}+{reducer}: recorded", flush=True)
    summary = {
        "version": run_version,
        "source_sha256": _hash(SOURCE),
        "rules_sha256": rules_hash,
        "split": "Reuses clean_v1 group-safe raw partition; no shared predictor tuples.",
        "attempt_policy": "Attempt marker is appended before validation fitting. Existing marker blocks rerun.",
    }
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=VERSIONS)
    parser.add_argument("--model", choices=tuple(model for model, _ in CONFIGS))
    parser.add_argument("--reducer", choices=tuple(reducer for _, reducer in CONFIGS))
    parser.add_argument("--run-version", default=VERSION, help="New explicit version for an interrupted configuration")
    parser.add_argument("--stack-timeout", type=int, choices=(600, 1800), default=600)
    args = parser.parse_args()
    run(args.version, args.model, args.reducer, args.run_version, args.stack_timeout)


if __name__ == "__main__":
    main()
