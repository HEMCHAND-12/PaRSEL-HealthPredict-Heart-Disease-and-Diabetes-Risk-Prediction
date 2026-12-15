"""Fixed training-only comparison using method-author ProWRAS and LoRAS sources.

This compares sampler implementations on the available cardio training split.
It does not recreate the paper's unidentified 50,000-row Table 12 dataset and
never reads or scores the fixed cardio test split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import reference_samplers, run_queue
from scripts.hard_timeout import ExperimentTimeout, failure_reason, run_with_hard_timeout

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "heart_author_sampler_cv_v1.json"
DATA = "splits/heart_cardio_train.csv"
SAMPLER_CONFIG = "configs/reference_sampler_sources_v1.json"
LEDGER = "results/heart_author_sampler_cv.csv"
FIELDS = ("run_key", "search_key", "candidate", "fold", "status", "error", "config_sha256",
          "code_sha256", "train_rows", "valid_rows", "correct", "accuracy", "roc_auc", "f1",
          "fit_seconds", "timeout_seconds", "sampling_audit", "timestamp")
CODE = (
    "heart_author_sampler_cv.py", "reference_samplers.py", "heart_models_v2.py",
    "heart_extension_model.py", "heart_track.py", "components.py", "run_experiments.py",
    "logitboost.py", "training_search.py", "hard_timeout.py", "run_queue.py",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_config(path=CONFIG):
    raw = Path(path).read_bytes()
    config = json.loads(raw)
    if (config.get("id") != "heart_author_sampler_cv_v1" or config["seed"] != 42
            or config["folds"] != 3 or config["threshold"] != 0.5
            or config["timeout_seconds"] != 1800 or config["memory_limit_mb"] != 2048
            or len(config["candidates"]) != 4
            or len({candidate["id"] for candidate in config["candidates"]}) != 4
            or any(candidate.get("model") != "PaRSEL" or candidate.get("reducer") != "LDA"
                   for candidate in config["candidates"])):
        raise ValueError("Invalid frozen author-sampler training-CV configuration")
    return config, digest(raw)


def code_digest(root=ROOT):
    scripts = root / "scripts"
    return digest(b"".join(name.encode() + (scripts / name).read_bytes() for name in CODE))


def freeze(root=ROOT, config_path=CONFIG, create_manifest=True):
    config, config_hash = load_config(config_path)
    source_config = root / SAMPLER_CONFIG
    if digest(source_config.read_bytes()) != config["sampler_config_sha256"]:
        raise ValueError("Pinned sampler source manifest changed")
    sampler_descriptor = reference_samplers.descriptor(root)
    sampler_hashes = {}
    for name in ("prowras", "loras"):
        _, entry, source = reference_samplers.verified_source(name, root)
        for item in entry["files"].values():
            sampler_hashes[str(Path(sampler_descriptor["cache_directory"]) / item["cache_name"])] = item["sha256"]
        if source is None:
            raise ValueError(f"Pinned {name} implementation source missing")
    frozen = {
        "config": config,
        "config_sha256": config_hash,
        "data_sha256": {path: digest((root / path).read_bytes()) for path in (DATA, "splits/heart_cardio_manifest.json")},
        "sampler_source_sha256": sampler_hashes,
        "code_sha256": code_digest(root),
        "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "xgboost")},
        "evaluation": "Fixed 3-fold grouped CV on heart_cardio_train.csv only; no original test partition read or scored",
    }
    search_key = f"HEART_AUTHOR_SAMPLER_CV:{config['id']}:{config_hash}"
    manifest = root / "results" / "heart_author_sampler_manifests" / f"{config_hash}.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != frozen:
            raise ValueError("Frozen data/code/environment changed; create a reviewed new config version")
    elif create_manifest and not run_queue.durable_marker(manifest, frozen):
        raise ValueError("Concurrent frozen manifest creation")
    return config, frozen, search_key


def verify_frozen(root, config_path, frozen):
    config, _ = load_config(config_path)
    if config["sampler_config_sha256"] != digest((root / SAMPLER_CONFIG).read_bytes()):
        raise ValueError("Pinned sampler source manifest changed during fitting")
    if code_digest(root) != frozen["code_sha256"]:
        raise ValueError("Experiment code changed during fitting")
    for path, value in frozen["data_sha256"].items():
        if digest((root / path).read_bytes()) != value:
            raise ValueError("Training split/provenance changed during fitting")
    for path, value in frozen["sampler_source_sha256"].items():
        if digest((root / path).read_bytes()) != value:
            raise ValueError("Pinned sampler source changed during fitting")


def candidate_model(candidate, seed, stack_folds):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    from scripts.heart_models_v2 import V2HeartModel, V2Preprocessor
    class AuthorSourceHeartModel(V2HeartModel):
        def _prepare(self, frame, labels):
            sampler_name = self.candidate.get("sampler", "none")
            if sampler_name == "ProWRAS_reimplementation":
                return super()._prepare(frame, labels)
            prep = V2Preprocessor(self.track).fit(frame)
            values = prep.transform(frame)
            reducer = LinearDiscriminantAnalysis(n_components=1).fit(values, labels)
            values = reducer.transform(values)
            if sampler_name != "none":
                source_name = {"ProWRAS_author_source": "prowras", "LoRAS_author_source": "loras"}[sampler_name]
                sampler = reference_samplers.AuthorSourceSampler(
                    name=source_name, scheme=self.candidate.get("scheme", "LLV"), random_state=self.seed)
                values, labels = sampler.fit_resample(values, labels)
                self.sampling_audit_.append(sampler.audit_)
            return (prep, reducer), values, labels

    return AuthorSourceHeartModel("cardio_training", candidate, seed, stack_folds)


def fit_fold(root, candidate, fit_indices, valid_indices, config):
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    from scripts.heart_track import FEATURES
    frame = pd.read_csv(root / DATA)
    X = frame[FEATURES].copy()
    y = frame.cardio.to_numpy(dtype=int)
    fit_indices, valid_indices = np.asarray(fit_indices), np.asarray(valid_indices)
    # The inner stack uses group-safe folds over this outer training fold.
    estimator = candidate_model(candidate, config["seed"], config["stack_oof_folds"])
    estimator.fit(X.iloc[fit_indices], y[fit_indices])
    score = estimator.predict_proba(X.iloc[valid_indices])[:, 1]
    prediction = score >= config["threshold"]
    return {
        "train_rows": len(fit_indices), "valid_rows": len(valid_indices),
        "correct": int(np.sum(prediction == y[valid_indices])),
        "accuracy": float(accuracy_score(y[valid_indices], prediction)),
        "roc_auc": float(roc_auc_score(y[valid_indices], score)),
        "f1": float(f1_score(y[valid_indices], prediction, zero_division=0)),
        "sampling_audit": json.dumps(estimator.sampling_audit_, sort_keys=True),
    }


def read_records(root=ROOT):
    path = root / LEDGER
    if not path.exists():
        return []
    data = path.read_bytes()
    parsed = list(csv.reader(data.decode().splitlines()))
    if not data.endswith(b"\n") or not parsed or tuple(parsed[0]) != FIELDS or any(len(row) != len(FIELDS) for row in parsed[1:]):
        raise ValueError("Corrupt author-sampler ledger; no fitting permitted")
    records = run_queue.rows(path)
    keys = Counter(row["run_key"] for row in records)
    if any(count != 1 for count in keys.values()):
        raise ValueError("Duplicate author-sampler configuration key")
    return records


def marker_path(root, run_key):
    return root / "results" / "heart_author_sampler_attempts" / f"{digest(run_key.encode())}.json"


def state(root=ROOT, config_path=CONFIG, create_manifest=False):
    config, frozen, search_key = freeze(root, config_path, create_manifest)
    rows = {row["run_key"]: row for row in read_records(root)}
    pending, blocked, done = [], [], []
    for candidate in config["candidates"]:
        for fold in range(config["folds"]):
            key = f"{search_key}:{candidate['id']}:fold{fold}"
            if key in rows:
                done.append((key, rows[key]["status"]))
            elif marker_path(root, key).exists():
                blocked.append(key)
            else:
                pending.append(key)
    return config, frozen, search_key, pending, blocked, done


def run(root=ROOT, config_path=CONFIG, stop_on_error=False):
    from scripts.training_search import grouped_folds

    config, frozen, search_key, _, blocked, _ = state(root, config_path, create_manifest=True)
    if blocked:
        print(f"BLOCKED {len(blocked)} prior interrupted attempts; use a reviewed new config version")
    source = pd.read_csv(root / DATA)
    from scripts.heart_track import FEATURES
    X = source[FEATURES].copy()
    y = source.cardio.to_numpy(dtype=int)
    partitions = grouped_folds(X, y, config["folds"], config["seed"])
    log_path = root / "logs" / "heart_author_sampler_cv.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    records = {row["run_key"]: row for row in read_records(root)}
    failures = 0
    with run_queue.QueueLock(root / "logs" / "queue.lock"):
        for candidate in config["candidates"]:
            for fold, (fit_idx, valid_idx) in enumerate(partitions):
                key = f"{search_key}:{candidate['id']}:fold{fold}"
                if key in records:
                    continue
                verify_frozen(root, config_path, frozen)
                attempt = {"run_key": key, "search_key": search_key, "candidate": candidate["id"],
                           "fold": fold, "config_sha256": frozen["config_sha256"],
                           "timeout_seconds": config["timeout_seconds"], "timestamp": run_queue.now()}
                if not run_queue.durable_marker(marker_path(root, key), attempt):
                    print(f"BLOCKED raced attempt: {key}", flush=True)
                    failures += 1
                    continue
                started = time.monotonic()
                line = f"START {key} timeout={config['timeout_seconds']}s"
                print(line, flush=True)
                try:
                    result = run_with_hard_timeout(
                        fit_fold, root, candidate, fit_idx, valid_idx, config,
                        timeout_seconds=config["timeout_seconds"], memory_limit_mb=config["memory_limit_mb"])
                    row = {**attempt, **result, "status": "ok", "error": "",
                           "code_sha256": frozen["code_sha256"], "fit_seconds": time.monotonic() - started}
                except KeyboardInterrupt:
                    print(f"INTERRUPTED {key}; marker preserved; use a reviewed new config version", flush=True)
                    raise
                except Exception as error:  # noqa: BLE001 — record terminal evidence, never retry
                    row = {**attempt, "train_rows": "", "valid_rows": "", "correct": "", "accuracy": "",
                           "roc_auc": "", "f1": "", "sampling_audit": "", "status":
                           "timeout" if isinstance(error, ExperimentTimeout) else "failed",
                           "error": failure_reason(error), "code_sha256": frozen["code_sha256"],
                           "fit_seconds": time.monotonic() - started}
                    failures += 1
                row["timeout_seconds"] = config["timeout_seconds"]
                row["timestamp"] = run_queue.now()
                run_queue.append_csv(root / LEDGER, FIELDS, row)
                with log_path.open("a") as stream:
                    stream.write(f"{run_queue.now()} END {key} {row['status']} fit_seconds={row['fit_seconds']}\n")
                print(f"END {key} {row['status']} fit_seconds={row['fit_seconds']:.3f}", flush=True)
                records[key] = row
                verify_frozen(root, config_path, frozen)
                if failures and stop_on_error:
                    return 1
    return 1 if failures or blocked else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    args = parser.parse_args()
    config, _, search_key, pending, blocked, done = state()
    if args.dry_run:
        print(f"{config['id']} | {search_key}")
        print(f"Dataset: {DATA}; folds={config['folds']} grouped; seed={config['seed']}; threshold={config['threshold']}")
        print("Original cardio test partition: not read or scored")
        for candidate in config["candidates"]:
            print(f"{candidate['id']}: PaRSEL + LDA + sampler={candidate['sampler']}")
        print(f"pending={len(pending)} blocked={len(blocked)} done={len(done)}; duration=unknown")
    elif args.status:
        print(f"{config['id']}: done={len(done)} pending={len(pending)} blocked={len(blocked)}")
    else:
        return run(stop_on_error=args.stop_on_error)
    return 2 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
