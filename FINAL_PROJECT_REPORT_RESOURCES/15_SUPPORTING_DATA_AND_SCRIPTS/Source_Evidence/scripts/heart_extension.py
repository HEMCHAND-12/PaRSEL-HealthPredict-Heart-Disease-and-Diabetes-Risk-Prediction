"""Frozen nested training CV and once-only UCI cross-hospital validation.

The existing cardio test set is never scored here. The UCI clinical model is a
separate extension and cannot be substituted into the eleven-input app.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import os
import re
import shutil
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from scripts import fetch_heart_data, run_queue
from scripts.hard_timeout import ExperimentTimeout, failure_reason, run_with_hard_timeout

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "heart_extension_v1.json"
FIELDS = ("run_key", "search_key", "track", "phase", "scope", "candidate", "fold", "status", "error",
          "config_sha256", "code_sha256", "selection_metric", "selection_cv_mean", "selection_run_keys",
          "fit_seconds", "timeout_seconds", "train_rows", "test_rows", "correct", "accuracy", "roc_auc",
          "precision", "recall", "f1", "pr_auc", "threshold", "sampling_audit", "artifact", "artifact_sha256",
          "predictions", "predictions_sha256", "evaluation_label", "timestamp")
CODE = ("heart_extension.py", "heart_extension_model.py", "fetch_heart_data.py", "training_search.py",
        "run_queue.py", "components.py", "sampler_reimplementations.py", "logitboost.py",
        "run_experiments.py", "heart_track.py", "paper_protocol_replication.py", "hard_timeout.py", "heart_models_v2.py")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def code_digest():
    return digest(b"".join(name.encode() + (ROOT / "scripts" / name).read_bytes() for name in CODE))


def load_config(path=CONFIG):
    raw = Path(path).read_bytes()
    config = json.loads(raw)
    candidates = config["candidates"]
    budget = config["budget"]
    allowed_models = {"PaRSEL", "LightGBM", "CatBoost", "LogisticRegression"}
    if config.get("estimator_version") == "heart_models_v2":
        allowed_models |= {"CatBoost_native", "HistGradientBoosting", "XGBoost"}
        if config.get("external_sites") != ["processed.switzerland.data", "processed.va.data"]:
            raise ValueError("Version 2 must preserve its two fixed fresh cohorts; Hungary stays closed")
    n, outer, inner = len(candidates), config["outer_cv_folds"], config["inner_cv_folds"]
    if (config["selection_metric"] != "accuracy" or config["threshold"] != .5
            or config["tie_break"] != "candidate_order" or min(outer, inner, config["stack_oof_folds"]) < 2
            or not candidates or len({c["id"] for c in candidates}) != n
            or budget["cv_fits_per_track"] != outer * (inner * n + 1) + inner * n
            or budget["max_final_fits_per_track"] != 2 or budget["standalone_timeout_seconds"] != 600
            or budget["stack_timeout_seconds"] != 1800 or budget["memory_limit_mb"] != 2048
            or budget["max_fit_seconds_per_track"] <= 0
            or any(c["model"] not in allowed_models for c in candidates)
            or any(c.get("reducer", "none") not in {"none", "LDA"} for c in candidates)
            or any(c.get("sampler", "none") not in {"none", "ProWRAS_reimplementation"} for c in candidates)
            or config["external_reference_candidate"] not in {c["id"] for c in candidates}):
        raise ValueError("Invalid frozen search space or budget")
    return config, digest(raw)


def freeze(root, config_path=CONFIG):
    config, config_hash = load_config(config_path)
    actual = {name: digest((root / name).read_bytes()) for name in config["sources"]}
    if actual != config["sources"]:
        raise ValueError("Native source hashes differ from the frozen config")
    frozen = {"config": config, "config_sha256": config_hash, "sources": actual, "code_sha256": code_digest(),
              "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "imbalanced-learn",
                                                            "xgboost", "lightgbm", "catboost")}}
    search_key = f"HEART_EXTENSION:{config['id']}:{config_hash}"
    path = root / "results" / "heart_extension_manifests" / f"{config_hash}.json"
    if path.exists():
        if json.loads(path.read_text()) != frozen:
            raise ValueError("Frozen source/code/environment changed; new reviewed version required")
    elif not run_queue.durable_marker(path, frozen):
        raise ValueError("Concurrent manifest creation")
    return config, frozen, search_key


def verify_frozen(root, config_path, frozen):
    if load_config(config_path)[1] != frozen["config_sha256"] or code_digest() != frozen["code_sha256"]:
        raise ValueError("Code or config changed during fitting")
    if any(digest((root / path).read_bytes()) != value for path, value in frozen["sources"].items()):
        raise ValueError("Source changed during fitting")


def clinical_features(path):
    import pandas as pd
    return pd.read_csv(path, header=None, names=fetch_heart_data.COLUMNS, na_values="?",
                       usecols=fetch_heart_data.FEATURES).astype(float)


def load_development(root, track, config):
    if track == "uci_heart" and config.get("estimator_version") == "heart_models_v2":
        from scripts.heart_models_v2 import development
        return development(root, config)
    import numpy as np
    import pandas as pd

    from scripts.training_search import grouped_folds
    if track == "cardio_training":
        from scripts.heart_track import FEATURES
        source = pd.read_csv(root / "data" / "cardio_train.csv", sep=";")
        X = source[FEATURES].copy()
        X["age"] = X.age / 365.25
        y = source.cardio.to_numpy(dtype=int)
        fit, _ = grouped_folds(X, y, 5, config["seed"])[0]
        return X.iloc[fit].reset_index(drop=True), y[fit], {
            "source_rows": len(source), "development_rows": len(fit),
            "evaluation": "Nested CV on the existing training partition only; original test not rescored",
            "partition_sha256": digest(np.asarray(fit, dtype="<i8").tobytes())}
    folder = root / "data" / "uci_heart"
    X = clinical_features(folder / "processed.cleveland.data")
    # The external target column is not read during planning or selection.
    external = clinical_features(folder / "processed.hungarian.data")
    keys = pd.util.hash_pandas_object(X, index=False)
    external_keys = set(pd.util.hash_pandas_object(external, index=False))
    keep = ~keys.isin(external_keys)
    target = pd.read_csv(folder / "processed.cleveland.data", header=None, names=fetch_heart_data.COLUMNS,
                         na_values="?", usecols=["num"]).num
    if target.isna().any() or not set(target.unique()) <= {0, 1, 2, 3, 4}:
        raise ValueError("Invalid development target")
    y = (target.to_numpy() > 0).astype(int)
    return X.loc[keep].reset_index(drop=True), y[keep], {
        "source_rows": len(X), "development_rows": int(keep.sum()), "external_rows": len(external),
        "development_rows_removed_for_shared_predictors": int((~keep).sum()), "predictor_overlap_rows_after": 0,
        "evaluation": "Separate UCI clinical model: Cleveland development, Hungary external; not a Table 12 reproduction"}


def candidate_model(track, candidate, config):
    if config.get("estimator_version") == "heart_models_v2":
        from scripts.heart_models_v2 import V2HeartModel
        return V2HeartModel(track, candidate, config["seed"], config["stack_oof_folds"])
    from scripts.heart_extension_model import HeartExtensionModel
    return HeartExtensionModel(track, candidate, config["seed"], config["stack_oof_folds"])


def scored(labels, score):
    import numpy as np

    from scripts.training_search import metrics
    return {**metrics(labels, score, .5), "test_rows": len(labels),
            "correct": int(np.sum((score >= .5) == labels))}


def cv_task(track, X, y, fit, valid, candidate, config):
    estimator = candidate_model(track, candidate, config).fit(X.iloc[fit], y[fit])
    score = estimator.predict_proba(X.iloc[valid])[:, 1]
    return {**scored(y[valid], score), "train_rows": len(fit),
            "sampling_audit": json.dumps(estimator.sampling_audit_, sort_keys=True)}


def final_task(root, track, X, y, candidate, config, key):
    if track == "uci_heart" and config.get("estimator_version") == "heart_models_v2":
        from scripts.heart_models_v2 import final_assessment
        return final_assessment(root, X, y, candidate, config, key)
    import csv

    import joblib
    import pandas as pd

    estimator = candidate_model(track, candidate, config).fit(X, y)
    folder = root / "models" / "heart_extensions"
    folder.mkdir(parents=True, exist_ok=True)
    artifact = folder / f"{digest(key.encode())}.joblib"
    with artifact.open("xb") as stream:
        joblib.dump(estimator, stream, compress=3)
    result = {"train_rows": len(X), "artifact": str(artifact.relative_to(root)),
              "artifact_sha256": digest(artifact.read_bytes()),
              "sampling_audit": json.dumps(estimator.sampling_audit_, sort_keys=True)}
    if track == "cardio_training":
        return {**result, "evaluation_label": "Training-only selected refit; no held-out accuracy measured"}
    path = root / "data" / "uci_heart" / "processed.hungarian.data"
    external = clinical_features(path)
    score = estimator.predict_proba(external)[:, 1]
    # Only this once-only, pre-marked final task reads external labels.
    native = pd.read_csv(path, header=None, names=fetch_heart_data.COLUMNS, na_values="?", usecols=["num"]).num
    if native.isna().any() or not set(native.unique()) <= {0, 1, 2, 3, 4}:
        raise ValueError("Invalid external target")
    labels = (native.to_numpy() > 0).astype(int)
    prediction = root / "results" / "heart_extension_predictions" / f"{digest(key.encode())}.csv"
    prediction.parent.mkdir(parents=True, exist_ok=True)
    with prediction.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("native_row", "target", "score", "prediction"))
        writer.writerows((i, int(label), float(value), int(value >= .5)) for i, (label, value) in enumerate(zip(labels, score, strict=True)))
    return {**result, **scored(labels, score), "predictions": str(prediction.relative_to(root)),
            "predictions_sha256": digest(prediction.read_bytes()),
            "evaluation_label": "Once-only UCI Hungary external assessment; different predictors and outcome from cardio app"}


def read_records(root):
    path = root / "results" / "heart_extension.csv"
    if path.exists():
        import csv
        data = path.read_bytes()
        parsed = list(csv.reader(io.StringIO(data.decode()), strict=True))
        if not data.endswith(b"\n") or not parsed or tuple(parsed[0]) != FIELDS or any(len(r) != len(FIELDS) for r in parsed[1:]):
            raise ValueError("Corrupt extension ledger; no fitting permitted")
    records = run_queue.rows(path)
    counts = Counter(r["run_key"] for r in records)
    if any(n != 1 for n in counts.values()):
        raise ValueError("Duplicate extension configuration key")
    return records


def attempt_path(root, key):
    return root / "results" / "heart_extension_attempts" / f"{digest(key.encode())}.json"


def checkpoint(root, key):
    matches = [row for row in read_records(root) if row["run_key"] == key]
    if matches:
        return matches[0]
    if attempt_path(root, key).exists():
        raise RuntimeError(f"Interrupted attempt blocks {key}; preserve evidence and use a reviewed new version")
    return None


def final_key(frozen, track, candidate, config):
    """A changed candidate bank cannot authorise rescoring the same final model."""
    sources = {path: value for path, value in frozen["sources"].items()
               if (path == "data/cardio_train.csv" if track == "cardio_training"
                   else path.startswith("data/uci_heart/") and not path.endswith(".json"))}
    identity = {"track": track, "candidate": {k: v for k, v in candidate.items() if k != "id"}, "sources": sources, "seed": config["seed"],
                "threshold": config["threshold"], "stack_oof_folds": config["stack_oof_folds"],
                "preprocessing": config["preprocessing"], "estimator_version": config["estimator_version"]}
    return f"HEART_EXTENSION_FINAL:{track}:{digest(json.dumps(identity, sort_keys=True).encode())}:assessment_v1"


def execute(root, config_path, config, frozen, search_key, track, phase, scope, candidate, fold,
            function, args, selection=None):
    key = (final_key(frozen, track, candidate, config) if phase == "final"
           else f"{search_key}:{track}:{phase}:{scope}:{candidate['id']}:fold{fold}")
    old = checkpoint(root, key)
    if old:
        return old
    verify_frozen(root, config_path, frozen)
    spent = sum(float(r["fit_seconds"]) for r in read_records(root) if r["search_key"] == search_key and r["track"] == track)
    if spent >= config["budget"]["max_fit_seconds_per_track"]:
        raise RuntimeError("Frozen per-track total fit budget exhausted; no further fits started")
    if shutil.disk_usage(root).free < 1024**3:
        raise RuntimeError("Less than 1 GiB free; no fitting started")
    timeout = config["budget"]["stack_timeout_seconds" if candidate["model"] == "PaRSEL" else "standalone_timeout_seconds"]
    row = {"run_key": key, "search_key": search_key, "track": track, "phase": phase, "scope": scope, "candidate": candidate["id"],
           "fold": fold, "status": "started", "error": "", "config_sha256": frozen["config_sha256"], "code_sha256": frozen["code_sha256"],
           "selection_metric": "accuracy", "threshold": .5, "timeout_seconds": timeout, "timestamp": run_queue.now()}
    if selection:
        row.update(selection_cv_mean=selection[0], selection_run_keys=json.dumps([r["run_key"] for r in selection[2]]))
    if not run_queue.durable_marker(attempt_path(root, key), row):
        raise RuntimeError("Attempt already claimed; refusing repeat")
    started = time.monotonic()
    print(f"START {track} {phase}/{scope} {candidate['id']} fold={fold} cap={timeout}s", flush=True)
    try:
        call_args = (*args, key) if phase == "final" else args
        row.update(run_with_hard_timeout(function, *call_args, timeout_seconds=timeout,
                                         memory_limit_mb=config["budget"]["memory_limit_mb"]), status="ok")
    except Exception as error:  # noqa: BLE001 — terminal evidence, never an automatic retry
        row.update(status="timeout" if isinstance(error, ExperimentTimeout) else "failed", error=failure_reason(error))
    row["fit_seconds"] = time.monotonic() - started
    run_queue.append_csv(root / "results" / "heart_extension.csv", FIELDS, row)
    print(f"END {track} {phase}/{scope} {candidate['id']} {row['status']} fit_seconds={row['fit_seconds']:.3f}", flush=True)
    return row


def select(config, records):
    import math
    eligible = []
    for candidate in config["candidates"]:
        cells = [r for r in records if r["candidate"] == candidate["id"] and r.get("phase", "training_cv") == "training_cv"]
        folds = {int(r["fold"]) for r in cells}
        if (len(cells) == config["inner_cv_folds"] and folds == set(range(config["inner_cv_folds"]))
                and all(r["status"] == "ok" and math.isfinite(float(r["accuracy"])) for r in cells)):
            eligible.append((sum(float(r["accuracy"]) for r in cells) / len(cells), candidate, cells))
    if not eligible:
        raise RuntimeError("No candidate has all successful training CV folds")
    return max(eligible, key=lambda item: item[0])


def experiment_folds(X, y, count, seed, config):
    if config.get("estimator_version") == "heart_models_v2":
        from scripts.heart_models_v2 import folds
        return folds(X, y, count, seed)
    from scripts.training_search import grouped_folds
    return grouped_folds(X, y, count, seed)


def search_cv(root, config_path, config, frozen, search_key, track, X, y, scope, seed):
    records = []
    partitions = experiment_folds(X, y, config["inner_cv_folds"], seed, config)
    for candidate in config["candidates"]:
        for fold, (fit, valid) in enumerate(partitions):
            records.append(execute(root, config_path, config, frozen, search_key, track, "training_cv", scope,
                                   candidate, fold, cv_task, (track, X, y, fit, valid, candidate, config)))
    return select(config, records)


def run_track(root, config_path, config, frozen, search_key, track):
    X, y, metadata = load_development(root, track, config)
    receipt = root / "results" / "heart_extension_partitions" / f"{frozen['config_sha256']}_{track}.json"
    if receipt.exists():
        if json.loads(receipt.read_text()) != metadata:
            raise ValueError("Development partition changed")
    else:
        run_queue.durable_marker(receipt, metadata)
    for fold, (fit, valid) in enumerate(experiment_folds(X, y, config["outer_cv_folds"], config["seed"], config)):
        selection = search_cv(root, config_path, config, frozen, search_key, track, X.iloc[fit].reset_index(drop=True),
                              y[fit], f"outer{fold}", config["seed"] + 1000 + fold)
        winner = selection[1]
        execute(root, config_path, config, frozen, search_key, track, "nested_assessment", f"outer{fold}", winner, fold,
                cv_task, (track, X, y, fit, valid, winner, config), selection)
    selection = search_cv(root, config_path, config, frozen, search_key, track, X, y, "full_development", config["seed"])
    frozen_choice = {"search_key": search_key, "track": track, "candidate": selection[1],
                     "selection_cv_mean": selection[0], "cv_run_keys": [r["run_key"] for r in selection[2]],
                     "external_results_consulted": False, "selection_metric": "training CV accuracy", "threshold": .5}
    choice = root / "results" / "heart_extension_selections" / f"{frozen['config_sha256']}_{track}.json"
    if choice.exists():
        if json.loads(choice.read_text()) != frozen_choice:
            raise ValueError("Frozen training-only selection changed")
    else:
        run_queue.durable_marker(choice, frozen_choice)
    # Predeclared paper LDA reference is assessed as a separate configuration.
    # Never choose between these candidates using their external scores.
    candidates = [selection[1]]
    if track == "uci_heart":
        reference = next(c for c in config["candidates"] if c["id"] == config["external_reference_candidate"])
        if reference["id"] != selection[1]["id"]:
            candidates.append(reference)
    for candidate in candidates:
        execute(root, config_path, config, frozen, search_key, track, "final", "frozen_configuration", candidate, 0,
                final_task, (root, track, X, y, candidate, config), selection if candidate == selection[1] else None)


def completed_records(root, config, config_hash, track):
    """Recognise complete evidence without loading libraries or rebuilding folds.

    Historical code/environment receipts stay immutable. Partial runs still go
    through freeze(), which rejects any source, code or environment drift.
    """
    path = root / "results" / "heart_extension_manifests" / f"{config_hash}.json"
    if not path.exists():
        return None
    frozen = json.loads(path.read_text())
    if frozen["config"] != config or frozen["config_sha256"] != config_hash:
        raise ValueError("Completed evidence has a different frozen config")
    search_key = f"HEART_EXTENSION:{config['id']}:{config_hash}"
    records = read_records(root)
    by_key = {row["run_key"]: row for row in records}
    required = []
    scopes = [f"outer{i}" for i in range(config["outer_cv_folds"])] + ["full_development"]
    selections = {}
    for scope in scopes:
        keys = [f"{search_key}:{track}:training_cv:{scope}:{candidate['id']}:fold{fold}"
                for candidate in config["candidates"] for fold in range(config["inner_cv_folds"])]
        if any(key not in by_key for key in keys):
            return None
        required.extend(keys)
        selections[scope] = select(config, [by_key[key] for key in keys])[1]
    for fold in range(config["outer_cv_folds"]):
        candidate = selections[f"outer{fold}"]
        required.append(f"{search_key}:{track}:nested_assessment:outer{fold}:{candidate['id']}:fold{fold}")
    candidates = [selections["full_development"]]
    reference = next(c for c in config["candidates"] if c["id"] == config["external_reference_candidate"])
    if track == "uci_heart" and reference["id"] != candidates[0]["id"]:
        candidates.append(reference)
    required.extend(final_key(frozen, track, candidate, config) for candidate in candidates)
    if any(key not in by_key or by_key[key]["status"] not in {"ok", "failed", "timeout"} for key in required):
        return None
    return [by_key[key] for key in required]


def status(root=ROOT, search_key=None):
    all_records = read_records(root)
    terminal_keys = {r["run_key"] for r in all_records}
    records = [r for r in all_records if search_key is None or r["search_key"] == search_key]
    blocked = []
    for path in (root / "results" / "heart_extension_attempts").glob("*.json"):
        try:
            marker = json.loads(path.read_text())
            key = marker["run_key"]
        except (ValueError, KeyError, TypeError):
            blocked.append(f"unreadable marker: {path}")
            continue
        if search_key is not None and marker.get("search_key") != search_key:
            continue
        if key not in terminal_keys:
            blocked.append(key)
    return {"rows": len(records), "statuses": dict(Counter(r["status"] for r in records)),
            "blocked_attempts": blocked,
            "tracks": {track: {"rows": sum(r["track"] == track for r in records),
                                 "final": [r for r in records if r["track"] == track and r["phase"] == "final"],
                                 "nested_folds": [r for r in records if r["track"] == track and r["phase"] == "nested_assessment"]}
                       for track in ("cardio_training", "uci_heart")}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--track", choices=("cardio_training", "uci_heart", "both"), default="both")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args(argv)
    config, config_hash = load_config(args.config)
    if args.status:
        print(json.dumps(status(ROOT, f"HEART_EXTENSION:{config['id']}:{config_hash}"), indent=2))
        return 0
    tracks = ("cardio_training", "uci_heart") if args.track == "both" else (args.track,)
    if args.dry_run:
        print(json.dumps({"id": config["id"], "config_sha256": config_hash, "tracks": tracks,
                          "candidates": [c["id"] for c in config["candidates"]], "budget": config["budget"],
                          "original_cardio_test_scored": False, "eta_seconds": "unknown; new frozen benchmark",
                          "validation": ("Nested grouped training CV; pooled Swiss/VA once after selection; Hungary closed"
                                         if config.get("estimator_version") == "heart_models_v2"
                                         else "Nested grouped training CV; UCI Hungary external once after selection")}, indent=2))
        return 0
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    # Share both existing production ownership locks, so no experiment queues overlap.
    with run_queue.QueueLock(ROOT / "logs" / "master.lock"), run_queue.QueueLock(ROOT / "logs" / "queue.lock"):
        if any(digest((ROOT / path).read_bytes()) != value for path, value in config["sources"].items()):
            raise ValueError("Native source hashes differ from the frozen config")
        completed = [completed_records(ROOT, config, config_hash, track) for track in tracks]
        if all(records is not None for records in completed):
            print("All requested tracks have terminal evidence; no libraries warmed, folds rebuilt, fits or scores repeated")
            return int(any(r["status"] != "ok" for records in completed for r in records))
        config, frozen, search_key = freeze(ROOT, args.config)
        # Import definitions once, before forking; this performs no fitting.
        for name in ("scripts.heart_extension_model", "lightgbm", "catboost", "scripts.heart_models_v2"):
            importlib.import_module(name)
        for track in tracks:
            if not re.fullmatch(r"[a-z_]+", track):
                raise ValueError("Invalid track")
            run_track(ROOT, args.config, config, frozen, search_key, track)
    records = [r for r in read_records(ROOT) if r["search_key"] == search_key and r["track"] in tracks]
    return int(any(r["status"] != "ok" for r in records))


if __name__ == "__main__":
    raise SystemExit(main())
