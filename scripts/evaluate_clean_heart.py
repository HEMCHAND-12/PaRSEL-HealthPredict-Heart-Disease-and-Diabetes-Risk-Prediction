"""One prespecified cleaned-training evaluation on the unchanged raw holdout.

Raw comparator metrics are reused from its existing tuning row, never rescored.
The learner parameters come from the original training-CV winner, not the test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from scripts import run_queue

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "heart_clean_training_v1.json"
FIELDS = ("run_key", "track", "model", "sampler", "sampler_implementation", "reducer", "meta", "cleaning_rules",
          "raw_reference_run_key", "source_sha256", "config_sha256", "rules_sha256", "code_sha256", "timestamp", "status", "error",
          "timeout_seconds", "memory_limit_mb", "fit_seconds", "split_protocol", "test_predictor_overlap_rows", "threshold",
          "train_rows_before", "train_rows", "test_rows", "cleaning_audit", "sampling_audit", "artifact",
          "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")


def _evaluate(config, key):
    import joblib

    from scripts.clean_training_heart import make_heart_pipeline
    from scripts.paper_protocol_replication import _indices, _overlap_count, load_heart
    from scripts.training_search import metrics
    frame, features, target = load_heart(False)
    X, y = frame[features], frame[target].to_numpy(dtype=int)
    train, test = _indices(y, X, config["model_config"]["seed"], "fully_group_safe")
    if _overlap_count(X, train, test):
        raise ValueError("Overlapping raw predictor groups")
    model = make_heart_pipeline(config["candidate"], config["model_config"], "cleaning_rules_v1")
    model.fit(X.iloc[train].reset_index(drop=True), y[train])
    directory = ROOT / "models" / "heart_clean_models"
    directory.mkdir(exist_ok=True, parents=True)
    artifact = directory / (hashlib.sha256(key.encode()).hexdigest()+".joblib")
    with artifact.open("xb") as stream:
        joblib.dump(model, stream)
    score = model.predict_proba(X.iloc[test])[:, 1]  # every raw test row, once
    result = {**metrics(y[test], score, config["model_config"]["threshold"]),
              "train_rows_before": model.training_rows_before_, "train_rows": model.training_rows_after_, "test_rows": len(test),
              "cleaning_audit": json.dumps(model.cleaning_audit_), "sampling_audit": json.dumps(model.sampling_audit_),
              "artifact": str(artifact.relative_to(ROOT))}
    artifact.with_suffix(".json").write_text(json.dumps({"run_key": key, "model_config": config,
        "scope": "Exact fitted instance evaluated once on the unfiltered raw holdout; training cleaning only", "result": result}, indent=2)+"\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    raw = CONFIG.read_bytes(); config = json.loads(raw)
    source = hashlib.sha256((ROOT / "data" / "cardio_train.csv").read_bytes()).hexdigest()
    digest = hashlib.sha256(raw).hexdigest()
    key = f"HEART:CLEAN_TRAINING:{source}:{digest}:cleaning_rules_v1"
    print(f"Prespecified cleaning option: {key}; raw comparator is reused, not rescored", flush=True)
    if not args.run:
        return 0
    with run_queue.QueueLock(ROOT / "logs" / "master.lock"), run_queue.QueueLock(ROOT / "logs" / "queue.lock"):
        if any(r["run_key"] == key for r in run_queue.rows(ROOT / "results" / "heart_cleaning_option.csv")):
            print("Terminal cleaning evaluation already exists; skipped", flush=True)
            return 0
        baseline = [r for r in run_queue.rows(ROOT / "results" / "tuning_results.csv") if r["run_key"] == config["raw_reference_run_key"]]
        if len(baseline) != 1 or baseline[0]["status"] != "ok" or baseline[0]["source_sha256"] != source:
            raise ValueError("Missing/ambiguous raw reference or different source")
        rules = hashlib.sha256((ROOT / "results" / "cleaning_rules_v1.json").read_bytes()).hexdigest()
        if rules != config["rules_sha256"]:
            raise ValueError("Prespecified cleaning rules changed")
        code_files = ("clean_training_heart.py", "evaluate_clean_heart.py", "paper_heart_model.py", "heart_clean_v1.py")
        row = {"run_key": key, "track": "heart", "model": "PaRSEL", "sampler": "ProWRAS_reimplementation",
               "sampler_implementation": "re-implementation, not reference code", "reducer": config["candidate"]["reducer"],
               "meta": "LogitBoost_true", "cleaning_rules": "cleaning_rules_v1", "source_sha256": source,
               "config_sha256": digest, "rules_sha256": rules, "raw_reference_run_key": config["raw_reference_run_key"],
               "code_sha256": hashlib.sha256(b"".join((ROOT/"scripts"/name).read_bytes() for name in code_files)).hexdigest(),
               "timestamp": run_queue.now(), "status": "started", "error": "", "timeout_seconds": 1800, "memory_limit_mb": 2048,
               "split_protocol": "fully_group_safe", "test_predictor_overlap_rows": 0, "threshold": config["model_config"]["threshold"]}
        marker = ROOT / "results" / "heart_cleaning_attempts" / (hashlib.sha256(key.encode()).hexdigest()+".json")
        if not run_queue.durable_marker(marker, row):
            raise ValueError("Existing cleaning attempt blocks rescoring")
        os.environ["PARSEL_MAX_FIT_RSS_MB"] = "2048"
        from scripts.finish_project import warm_runtime
        warm_runtime()
        from scripts.hard_timeout import failure_reason, run_with_hard_timeout
        start = time.perf_counter()
        try:
            row.update(run_with_hard_timeout(_evaluate, config, key, timeout_seconds=1800), status="ok")
        except Exception as error:  # noqa: BLE001
            row.update(status="failed", error=failure_reason(error))
        row["fit_seconds"] = time.perf_counter()-start
        run_queue.append_csv(ROOT / "results" / "heart_cleaning_option.csv", FIELDS, row)
        print(json.dumps(row, indent=2), flush=True)
    os.environ.pop("PARSEL_MAX_FIT_RSS_MB", None)
    from scripts.execute_master import boundary
    boundary("clean_training_option")
    return 0 if row["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
