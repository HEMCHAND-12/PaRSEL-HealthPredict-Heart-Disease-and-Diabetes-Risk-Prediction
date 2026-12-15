"""Frozen grouped training-only CV search, resumable per fold; one final test fit.

No held-out metrics enter candidate ranking. A test-attempt marker is created
only after all CV checkpoints and training-only selection are complete.
"""
from __future__ import annotations

import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "training_search_v1.json"
CV_FIELDS = ("run_key", "identity", "track", "config_sha256", "source_sha256", "candidate", "fold",
             "status", "error", "metric", "fit_seconds", "timeout_seconds", "seed")
FINAL_FIELDS = ("run_key", "identity", "track", "config_sha256", "source_sha256", "selected_candidate",
                "model", "sampler", "sampler_implementation", "reducer", "candidate_parameters", "cv_mean",
                "selection_metric", "cv_run_keys", "threshold", "status", "error", "fit_seconds", "timeout_seconds",
                "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "train_rows", "test_rows")


def code_digest():
    names = ("training_search.py", "paper_protocol_replication.py", "run_experiments.py", "components.py",
             "sampler_reimplementations.py", "logitboost.py", "heart_track.py", "hard_timeout.py")
    return hashlib.sha256(b"".join((ROOT / "scripts" / name).read_bytes() for name in names)).hexdigest()


def load_config(path=None):
    path = path or CONFIG
    raw = path.read_bytes()
    config = json.loads(raw)
    candidates = config["candidates"]
    if (not candidates or len({c["id"] for c in candidates}) != len(candidates)
            or config["cv_folds"] < 2 or config["stack_oof_folds"] < 2
            or config["selection_metric"] not in {"average_precision", "accuracy"} or config["tie_break"] != "candidate_order"
            or config["budget"]["candidates_per_track"] != len(candidates)
            or config["budget"]["cv_fits_per_track"] != len(candidates) * config["cv_folds"]
            or config["budget"]["final_test_fits_per_track"] != 1
            or config["budget"]["standalone_timeout_seconds"] != 600
            or config["budget"]["stack_timeout_seconds"] != 1800
            or not 0 < config["threshold"] < 1
            or config.get("sampling_policy", "near_balanced_noop") not in {"near_balanced_noop", "exact_balance"}
            or any(c.get("reducer", config["reducer"]) not in {"none", "RFE", "LDA", "FA"} for c in candidates)):
        raise ValueError("Invalid or unfrozen tuning search/budget")
    return config, hashlib.sha256(raw).hexdigest()


def source_digest(root, track):
    path = root / "data" / ("cardio_train.csv" if track == "heart" else "diabetes_prediction_dataset.csv")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(root, track, config_path=None):
    return f"TUNED:{track}:{source_digest(root, track)}:{load_config(config_path)[1]}"


def load_partitions(track, config):
    from scripts.paper_protocol_replication import load_diabetes, load_heart
    frame, features, target = load_diabetes() if track == "diabetes" else load_heart(False)
    X, y = frame[features], frame[target].to_numpy(dtype=int)
    train, test = grouped_folds(X, y, config["outer_split_folds"], config["seed"])[0]
    return X.iloc[train].reset_index(drop=True), y[train], X.iloc[test].reset_index(drop=True), y[test]


def grouped_folds(X, y, n_splits, seed):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedGroupKFold
    groups = pd.factorize(pd.MultiIndex.from_frame(X), sort=False)[0]
    partitions = list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(X, y, groups))
    for fit, valid in partitions:
        if set(groups[fit]) & set(groups[valid]) or len(np.unique(y[fit])) != 2 or len(np.unique(y[valid])) != 2:
            raise ValueError("Invalid grouped CV partition")
    return partitions


def transform_pair(track, train, y, evaluation, reducer, seed):
    import numpy as np
    import pandas as pd

    from scripts.paper_protocol_replication import _fit_transform
    # There is deliberately no evaluation-label parameter. The trailing labels
    # are placeholders never selected for fitting by the train-only transformer.
    combined = pd.concat([train, evaluation], ignore_index=True)
    labels = np.concatenate([y, np.zeros(len(evaluation), dtype=int)])
    return _fit_transform(track, combined, labels, np.arange(len(train)),
                          np.arange(len(train), len(combined)), reducer, False, seed)[:2]


def fit_predict(track, train, y, evaluation, candidate, config, sampling_audit=None):
    import numpy as np
    from scipy.special import expit

    from scripts.paper_protocol_replication import _sample
    from scripts.run_experiments import make_model, model_scores

    def model(name, parameters):
        return make_model(name, parameters)

    def scores(estimator, matrix):
        values = model_scores(estimator, matrix)
        return values if hasattr(estimator, "predict_proba") else expit(values)

    def sample(values, labels):
        if config.get("sampling_policy", "near_balanced_noop") == "exact_balance":
            from scripts.components import make_component_sampler
            result = make_component_sampler(config["sampler"], random_state=config["seed"]).fit_resample(values, labels)
        else:
            result = _sample(config["sampler"], values, labels, config["seed"])
        if sampling_audit is not None:
            sampling_audit.append({"training_rows": len(labels), "class_counts_before": np.bincount(labels, minlength=2).tolist(),
                                   "class_counts_after": np.bincount(np.asarray(result[1], dtype=int), minlength=2).tolist()})
        return result

    reducer = candidate.get("reducer", config["reducer"])

    if candidate["model"] != "PaRSEL":
        xt, xe = transform_pair(track, train, y, evaluation, reducer, config["seed"])
        xb, yb = sample(xt, y)
        return scores(model(candidate["model"], candidate.get("parameters", {})).fit(xb, yb), xe)
    names = ("PAC", "Ridge", "SGD", "XGBoost")
    oof = np.empty((len(train), len(names)))
    for fit, valid in grouped_folds(train, y, config["stack_oof_folds"], config["seed"]):
        xt, xv = transform_pair(track, train.iloc[fit], y[fit], train.iloc[valid], reducer, config["seed"])
        xb, yb = sample(xt, y[fit])
        for column, name in enumerate(names):
            estimator = model(name, candidate.get("base_overrides", {}).get(name, {})).fit(xb, yb)
            oof[valid, column] = model_scores(estimator, xv)
    meta = model(candidate["meta"], candidate.get("meta_parameters", {})).fit(oof, y)
    xt, xe = transform_pair(track, train, y, evaluation, reducer, config["seed"])
    xb, yb = sample(xt, y)
    columns = [model_scores(model(name, candidate.get("base_overrides", {}).get(name, {})).fit(xb, yb), xe) for name in names]
    return scores(meta, np.column_stack(columns))


def cv_fit(track, X, y, fit, valid, candidate, config):
    from sklearn.metrics import accuracy_score, average_precision_score
    prediction = fit_predict(track, X.iloc[fit], y[fit], X.iloc[valid], candidate, config)
    if config["selection_metric"] == "accuracy":
        return float(accuracy_score(y[valid], prediction >= config["threshold"]))
    return float(average_precision_score(y[valid], prediction))


def metrics(y, score, threshold):
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    prediction = score >= threshold
    return {"accuracy": float(accuracy_score(y, prediction)), "precision": float(precision_score(y, prediction, zero_division=0)),
            "recall": float(recall_score(y, prediction, zero_division=0)), "f1": float(f1_score(y, prediction, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, score)), "pr_auc": float(average_precision_score(y, score))}


def final_fit(track, train, y, test, test_y, candidate, config):
    audit = []
    score = fit_predict(track, train, y, test, candidate, config, audit)
    return {**metrics(test_y, score, config["threshold"]), "train_rows": len(train), "test_rows": len(test), "sampling_audit": audit}


def unique_terminal(records, logical):
    matches = [r for r in records if r.get("identity") == logical and r.get("status") in ("ok", "failed")]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous terminal checkpoint: {logical}")
    return matches[0] if matches else None


def select_candidate(config, records, search_identity):
    import math
    eligible = []
    for candidate in config["candidates"]:
        checkpoints = [unique_terminal(records, f"{search_identity}:cv:{candidate['id']}:fold{fold}") for fold in range(config["cv_folds"])]
        if all(r is not None and r["status"] == "ok" and math.isfinite(float(r["metric"])) for r in checkpoints):
            eligible.append((sum(float(r["metric"]) for r in checkpoints) / len(checkpoints), candidate, checkpoints))
    return max(eligible, key=lambda item: item[0]) if eligible else None  # stable first-candidate tie break


def marker(root, logical, version_key, final=False):
    directory = "tuning_final_attempts" if final else "tuning_cv_attempts"
    return root / "results" / directory / (hashlib.sha256(f"{logical}:{version_key}".encode()).hexdigest() + ".json")


def blocked_marker(root, logical, retry=None, final=False):
    directory = root / "results" / ("tuning_final_attempts" if final else "tuning_cv_attempts")
    for path in directory.glob("*.json"):
        try:
            record = json.loads(path.read_text())
            if not isinstance(record, dict) or not isinstance(record.get("run_key"), str):
                return path
        except (ValueError, OSError):
            return path  # preserve corrupt interrupted evidence; never silently retry
        key = record.get("run_key", "")
        if key.rsplit(":", 1)[0] == logical and (not retry or key == f"{logical}:{retry}"):
            return path
    return None


def workflow_state(root, track, retry=None, config_path=None):
    from scripts.run_queue import rows
    config, _ = load_config(config_path)
    search = identity(root, track, config_path)
    terminal = unique_terminal(rows(root / "results" / "tuning_results.csv"), search)
    if terminal:
        return "done", f"terminal {terminal['status']}: {terminal['run_key']} (never rescored)"
    if blocked_marker(root, search, retry, True):
        return "blocked", "tuning final-test marker requires an explicit new recovery version"
    records = rows(root / "results" / "tuning_cv.csv")
    all_terminal = True
    for candidate in config["candidates"]:
        for fold in range(config["cv_folds"]):
            logical = f"{search}:cv:{candidate['id']}:fold{fold}"
            if not unique_terminal(records, logical):
                all_terminal = False
                if blocked_marker(root, logical, retry):
                    return "blocked", f"interrupted CV fold {candidate['id']}/{fold}; use new recovery version"
    if all_terminal and select_candidate(config, records, search) is None:
        return "blocked", "all frozen CV candidates failed; no eligible training-only selection"
    return "pending", "frozen grouped training-CV search ready"


def run(root, track, retry=None, stop_on_error=False, config_path=None, expected_identity=None):
    from scripts.hard_timeout import failure_reason, run_with_hard_timeout
    from scripts.run_queue import append_csv, durable_marker, rows
    config, digest = load_config(config_path)
    search = identity(root, track, config_path)
    if expected_identity and expected_identity != search:
        raise ValueError("Tuning source/config changed after planning")
    state, reason = workflow_state(root, track, retry, config_path)
    if state != "pending":
        print(f"Tuning {state}: {reason}", flush=True)
        return 0 if state == "done" else 2
    version_key = retry or "search_v1"
    frozen = {"run_key": search, "config": config, "config_sha256": digest, "source_sha256": source_digest(root, track),
              "code_sha256": code_digest(),
              "versions": {name: version(name) for name in ("numpy", "scikit-learn", "imbalanced-learn", "xgboost")}}
    manifest = root / "results" / "tuning_manifests" / (hashlib.sha256(search.encode()).hexdigest() + ".json")
    if manifest.exists():
        if json.loads(manifest.read_text()) != frozen:
            raise ValueError("Frozen tuning manifest/environment mismatch; do not mix CV checkpoints")
    else:
        durable_marker(manifest, frozen)
    train, y, test, test_y = load_partitions(track, config)
    folds = grouped_folds(train, y, config["cv_folds"], config["seed"])
    for candidate in config["candidates"]:
        timeout = config["budget"]["stack_timeout_seconds" if candidate["model"] == "PaRSEL" else "standalone_timeout_seconds"]
        for fold, (fit, valid) in enumerate(folds):
            if load_config(config_path)[1] != digest or source_digest(root, track) != frozen["source_sha256"] or code_digest() != frozen["code_sha256"]:
                raise ValueError("Frozen tuning config/source changed during search")
            logical = f"{search}:cv:{candidate['id']}:fold{fold}"
            if unique_terminal(rows(root / "results" / "tuning_cv.csv"), logical):
                continue
            row = {"run_key": f"{logical}:{version_key}", "identity": logical, "track": track,
                   "config_sha256": digest, "source_sha256": frozen["source_sha256"], "candidate": candidate["id"],
                   "fold": fold, "seed": config["seed"], "timeout_seconds": timeout, "status": "started", "error": ""}
            if not durable_marker(marker(root, logical, version_key), row):
                return 2
            started = time.perf_counter()
            print(f"CV START {candidate['id']} fold={fold} timeout={timeout}s", flush=True)
            try:
                row.update(metric=run_with_hard_timeout(cv_fit, track, train, y, fit, valid, candidate, config, timeout_seconds=timeout), status="ok")
            except Exception as error:  # noqa: BLE001 — checkpoint failure, never substitute or retest
                row.update(status="failed", metric="", error=failure_reason(error))
            row["fit_seconds"] = time.perf_counter() - started
            append_csv(root / "results" / "tuning_cv.csv", CV_FIELDS, row)
            print(f"CV {row['status']} {candidate['id']} fold={fold}", flush=True)
            if row["status"] == "failed" and stop_on_error:
                return 1
    selected = select_candidate(config, rows(root / "results" / "tuning_cv.csv"), search)
    if selected is None:
        return 2
    mean, winner, checkpoints = selected
    if load_config(config_path)[1] != digest or source_digest(root, track) != frozen["source_sha256"] or code_digest() != frozen["code_sha256"]:
        raise ValueError("Frozen tuning config/source changed before final evaluation")
    row = {"run_key": f"{search}:{version_key}", "identity": search, "track": track, "config_sha256": digest,
           "source_sha256": frozen["source_sha256"], "selected_candidate": winner["id"], "model": winner["model"],
           "sampler": config["sampler"], "sampler_implementation": config["sampler_implementation"], "reducer": winner.get("reducer", config["reducer"]),
           "candidate_parameters": json.dumps({**winner, "sampling_policy": config.get("sampling_policy", "near_balanced_noop")}, sort_keys=True), "cv_mean": mean, "selection_metric": config["selection_metric"],
           "cv_run_keys": json.dumps([r["run_key"] for r in checkpoints]), "threshold": config["threshold"],
           "timeout_seconds": 1800 if winner["model"] == "PaRSEL" else 600, "status": "started", "error": ""}
    if not durable_marker(marker(root, search, version_key, True), row):
        return 2
    started = time.perf_counter()
    print(f"FINAL START {winner['id']} timeout={row['timeout_seconds']}s; selected only from training CV", flush=True)
    try:
        result = run_with_hard_timeout(final_fit, track, train, y, test, test_y, winner, config, timeout_seconds=row["timeout_seconds"])
        audit = result.pop("sampling_audit", None)
        if audit is not None:
            row["candidate_parameters"] = json.dumps({**winner, "sampling_policy": config.get("sampling_policy", "near_balanced_noop"), "sampling_audit": audit}, sort_keys=True)
        row.update(result, status="ok")
    except Exception as error:  # noqa: BLE001
        row.update(status="failed", error=failure_reason(error))
    row["fit_seconds"] = time.perf_counter() - started
    append_csv(root / "results" / "tuning_results.csv", FINAL_FIELDS, row)
    return 0 if row["status"] == "ok" else 1


if __name__ == "__main__":
    from scripts.run_queue import main
    raise SystemExit(main())
