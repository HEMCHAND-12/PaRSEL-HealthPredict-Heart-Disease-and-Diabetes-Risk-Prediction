"""Plan new component evaluations; fitting requires an explicit --execute flag.

New append-only ledger and keys, grouped outer/OOF splits, fixed model defaults,
no tuning, and a durable pre-fit attempt marker. Never invoked by unit tests on
project data. Synthetic unit checks are not benchmark results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

from scripts.components import SAMPLERS, sampler_provenance
from scripts.hard_timeout import failure_reason, run_with_hard_timeout
from scripts.paper_protocol_replication import (
    _fit_score,
    _indices,
    _overlap_count,
    load_diabetes,
    load_heart,
)

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "results" / "component_experiments.csv"
ATTEMPTS = ROOT / "results" / "component_attempts"
BASES = ["PAC", "Ridge", "SGD", "XGBoost"]
FIELDS = ["run_key", "timestamp_utc", "track", "suite", "version", "source_sha256", "code_sha256",
          "model", "sampler", "sampler_implementation", "meta", "bases", "reducer", "seed", "timeout_seconds", "status", "error",
          "split_protocol", "test_predictor_overlap_rows",
          "train_rows", "test_rows", "encoded_feature_count", "reduced_feature_count", "class_counts_before",
          "class_counts_after", "accuracy", "precision", "recall", "f1_binary", "f1_weighted", "roc_auc",
          "tn", "fp", "fn", "tp", "fit_seconds"]


def configurations(suite):
    if suite == "prowras-lda":
        return [("PaRSEL", "ProWRAS_reimplementation", "LDA", "LogitBoost_surrogate", BASES)]
    if suite == "true-logitboost":
        return [("PaRSEL", "ProWRAS_reimplementation", "LDA", meta, BASES)
                for meta in ("LogitBoost_surrogate", "LogitBoost_true")]
    if suite == "e3":
        return [("PaRSEL", "ROS", "none", "LogitBoost_surrogate", BASES + ["LightGBM", "CatBoost"])]
    if suite == "full-grid":
        return [(model, sampler, reducer, "LogitBoost_surrogate", BASES)
                for sampler, reducer, model in product(SAMPLERS, ("none", "RFE", "LDA", "FA"), (*BASES, "PaRSEL"))]
    raise ValueError(suite)


def code_digest():
    paths = ("components.py", "component_experiments.py", "sampler_reimplementations.py", "logitboost.py",
             "run_experiments.py", "paper_protocol_replication.py", "hard_timeout.py", "heart_track.py")
    return hashlib.sha256(b"".join((ROOT / "scripts" / p).read_bytes() for p in paths)).hexdigest()


def append(row):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def claim(row):
    ATTEMPTS.mkdir(parents=True, exist_ok=True)
    marker = ATTEMPTS / (hashlib.sha256(row["run_key"].encode()).hexdigest() + ".json")
    try:
        with marker.open("x") as stream:
            json.dump(row, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        return False
    directory = os.open(ATTEMPTS, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("prowras-lda", "true-logitboost", "e3", "full-grid"), required=True)
    parser.add_argument("--track", choices=("diabetes", "heart", "both"), default="both")
    parser.add_argument("--version", default="components_v1")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.version):
        parser.error("--version must use only letters, numbers, underscores and hyphens")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    tracks = ("diabetes", "heart") if args.track == "both" else (args.track,)
    plan = [(track, config) for track in tracks for config in configurations(args.suite)]
    if not args.execute:
        for track, config in plan:
            print(json.dumps({"track": track, "model": config[0], "sampler": config[1],
                              "sampler_implementation": sampler_provenance(config[1]),
                              "reducer": config[2], "meta": config[3], "bases": config[4]}))
        print(f"Plan only: {len(plan)} configurations. No data loaded or fits started.")
        return
    existing = []
    if LEDGER.exists():
        with LEDGER.open(newline="") as stream:
            existing = list(csv.DictReader(stream))
    written = 0
    for track in tracks:
        frame, features, target = load_diabetes() if track == "diabetes" else load_heart(False)
        X, y = frame[features], frame[target].to_numpy(dtype=int)
        train, test = _indices(y, X, 42, "fully_group_safe")
        source = ROOT / "data" / ("cardio_train.csv" if track == "heart" else "diabetes_prediction_dataset.csv")
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        for model, sampler, reducer, meta, bases in configurations(args.suite):
            # suite is not part of identity: the surrogate ProWRAS/LDA comparator
            # is shared by the first two suites and must never be scored twice.
            identity = f"COMPONENT:{track}:{source_hash}:{model}:{sampler}:{reducer}:{meta}:{','.join(bases)}:seed42"
            key = f"{identity}:{args.version}"
            if any(r["run_key"] == key for r in existing):
                continue
            if any(r["run_key"].rsplit(":", 1)[0] == identity and r["status"] == "ok"
                   for r in existing):
                continue
            row = {"run_key": key, "timestamp_utc": datetime.now(UTC).isoformat(), "track": track,
                       "suite": args.suite, "version": args.version, "source_sha256": source_hash, "code_sha256": code_digest(),
                       "model": model, "sampler": sampler, "reducer": reducer, "meta": meta, "bases": json.dumps(bases),
                       "sampler_implementation": sampler_provenance(sampler),
                       "split_protocol": "fully_group_safe", "test_predictor_overlap_rows": _overlap_count(X, train, test),
                       "seed": 42, "timeout_seconds": 1800 if model == "PaRSEL" else 600, "status": "started", "error": ""}
            if row["test_predictor_overlap_rows"]:
                raise ValueError("Grouped component split has overlapping predictors")
            if not claim(row):
                print(f"Blocked existing attempt: {key}", flush=True)
                continue
            started = time.perf_counter()
            try:
                metrics = run_with_hard_timeout(_fit_score, track, X, y, 42, train, test,
                          "fully_group_safe", reducer, sampler, model, True, meta, bases,
                          timeout_seconds=row["timeout_seconds"])
                row.update(metrics)
                for field in ("class_counts_before", "class_counts_after"):
                    row[field] = json.dumps(row[field])
                row["status"] = "ok"
            except Exception as error:  # noqa: BLE001 — append the terminal failure without retry
                row.update(status="failed", error=failure_reason(error), fit_seconds=time.perf_counter() - started)
            append(row)
            existing.append(row)
            written += 1
            print(f"{row['status']}: {key}", flush=True)
            if args.limit and written >= args.limit:
                return


if __name__ == "__main__":
    main()
