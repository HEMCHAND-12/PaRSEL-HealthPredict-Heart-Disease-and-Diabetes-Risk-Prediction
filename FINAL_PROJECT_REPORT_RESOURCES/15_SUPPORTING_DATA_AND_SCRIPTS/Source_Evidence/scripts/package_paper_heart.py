"""Package the training-CV winner by a training-only refit; never score test again."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

from scripts import run_queue, training_search
from scripts.run_paper_accuracy import CONFIG

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("run_key", "evaluated_run_key", "timestamp", "source_sha256", "config_sha256", "packaging_code_sha256",
          "timeout_seconds", "status", "error", "fit_seconds", "artifact", "artifact_sha256", "scope")


def selection(root=ROOT, config_path=CONFIG):
    config, _ = training_search.load_config(config_path)
    identity = training_search.identity(root, "heart", config_path)
    row = training_search.unique_terminal(run_queue.rows(root / "results" / "tuning_results.csv"), identity)
    if row is None or row["status"] != "ok":
        raise ValueError("No successful final evaluation exists for this frozen search")
    manifest = root / "results" / "tuning_manifests" / (hashlib.sha256(identity.encode()).hexdigest() + ".json")
    frozen = json.loads(manifest.read_text())
    if frozen["code_sha256"] != training_search.code_digest():
        raise ValueError("Fitting code no longer matches the evaluated search")
    if any(version(name) != expected for name, expected in frozen["versions"].items()):
        raise ValueError("Package versions no longer match the evaluated search")
    chosen = training_search.select_candidate(config, run_queue.rows(root / "results" / "tuning_cv.csv"), identity)
    if chosen is None or row["selected_candidate"] != chosen[1]["id"]:
        raise ValueError("Evaluated configuration does not match the training-CV winner")
    return config, chosen[1], row


def _fit_and_save(root, config, candidate, evaluated):
    import joblib

    from scripts.heart_track import FEATURES
    from scripts.paper_heart_model import PaperHeartPaRSEL
    from scripts.paper_protocol_replication import load_heart
    frame, _, target = load_heart(False)
    X, y = frame[FEATURES], frame[target].to_numpy(dtype=int)
    train, _ = training_search.grouped_folds(X, y, config["outer_split_folds"], config["seed"])[0]
    training = X.iloc[train].reset_index(drop=True)
    model = PaperHeartPaRSEL(candidate, config).fit(training, y[train])
    directory = root / "models" / "heart_paper_models"
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(evaluated["run_key"].encode()).hexdigest()
    artifact = directory / f"{digest}.joblib"
    with artifact.open("xb") as stream:
        joblib.dump(model, stream)
    if training_search.source_digest(root, "heart") != evaluated["source_sha256"]:
        raise ValueError("Source changed during packaging; artifact not published")
    card = {"model_name": "PaRSEL: four paper base learners and true LogitBoost", "evaluated_run_key": evaluated["run_key"],
            "source_sha256": evaluated["source_sha256"], "config_sha256": evaluated["config_sha256"],
            "selected_candidate": candidate, "selection_metric": config["selection_metric"],
            "thresholds": model.thresholds_, "default_threshold": model.default_threshold_name_,
            "training_input_ranges": {name: [float(training[name].min()), float(training[name].max())] for name in FEATURES},
            "sampling_audit": model.sampling_audit_, "artifact": str(artifact.relative_to(root)),
            "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "recorded_configuration_metrics": {key: evaluated.get(key, "") for key in ("accuracy", "roc_auc", "precision", "recall", "f1")},
            "scope": "Training-only deterministic refit of the training-CV winner. Metrics belong to its earlier recorded configuration evaluation; this serialized refit was not scored on the test set again."}
    card_path = artifact.with_suffix(".json")
    card_path.write_text(json.dumps(card, indent=2) + "\n")
    return {"artifact": str(artifact.relative_to(root)), "artifact_sha256": card["artifact_sha256"], "card": str(card_path.relative_to(root))}


def main(argv=None):
    import time

    from scripts.hard_timeout import failure_reason, run_with_hard_timeout
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--finish-checks", action="store_true", help="Refresh, test, export and commit locally after packaging")
    args = parser.parse_args(argv)
    if args.finish_checks and not args.run:
        parser.error("--finish-checks requires --run")
    config, candidate, evaluated = selection()
    key = "TRAINING_ONLY_PACKAGING:" + evaluated["run_key"]
    print(f"Training-CV selected {candidate['id']}; evaluated key={evaluated['run_key']}; no further test scoring")
    if not args.run:
        return 0
    with run_queue.QueueLock(ROOT / "logs" / "queue.lock"):
        records = run_queue.rows(ROOT / "results" / "model_packaging.csv")
        if any(r["run_key"] == key for r in records):
            print("Packaging already terminal; skipped")
            return 0 if any(r["run_key"] == key and r["status"] == "ok" for r in records) else 2
        marker = ROOT / "results" / "model_packaging_attempts" / (hashlib.sha256(key.encode()).hexdigest() + ".json")
        code = (ROOT / "scripts" / "paper_heart_model.py").read_bytes() + Path(__file__).read_bytes()
        row = {"run_key": key, "evaluated_run_key": evaluated["run_key"], "timestamp": run_queue.now(),
               "source_sha256": evaluated["source_sha256"], "config_sha256": evaluated["config_sha256"],
               "packaging_code_sha256": hashlib.sha256(code).hexdigest(), "timeout_seconds": 1800,
               "status": "started", "error": "", "scope": "training-only refit; no test scoring"}
        if not run_queue.durable_marker(marker, row):
            raise ValueError("Existing packaging attempt blocks refitting; review required")
        started = time.perf_counter()
        try:
            result = run_with_hard_timeout(_fit_and_save, ROOT, config, candidate, evaluated, timeout_seconds=1800)
            row.update({k: result[k] for k in ("artifact", "artifact_sha256")}, status="ok")
            pointer = ROOT / "models" / "heart_paper_selected.json"
            temporary = pointer.with_suffix(".tmp")
            with temporary.open("w") as stream:
                stream.write(json.dumps(result, indent=2) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(pointer)
        except Exception as error:  # noqa: BLE001 — preserve the terminal failure without repeating a fit
            row.update(status="failed", error=failure_reason(error))
        row["fit_seconds"] = time.perf_counter()-started
        run_queue.append_csv(ROOT / "results" / "model_packaging.csv", FIELDS, row)
        print(json.dumps(row, indent=2))
        if args.finish_checks:
            from scripts.execute_master import boundary
            boundary("paper_heart_packaging")
        return 0 if row["status"] == "ok" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError) as error:
        print(f"HEART PACKAGING REFUSED: {error}", flush=True)
        raise SystemExit(2) from error
