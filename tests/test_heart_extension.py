"""Synthetic safety checks: no production labels are fitted or scored."""
import copy
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import fetch_heart_data as data
from scripts import heart_extension as runner
from scripts.heart_extension_model import ClinicalPreprocessor, HeartExtensionModel


def clinical_frame(n=60):
    rng = np.random.RandomState(19)
    return pd.DataFrame({"age": np.arange(n) + 20., "sex": np.arange(n) % 2,
                         "cp": np.arange(n) % 4 + 1, "trestbps": rng.uniform(95, 170, n),
                         "chol": rng.uniform(150, 270, n), "fbs": np.arange(n) % 2,
                         "restecg": np.arange(n) % 3, "thalach": rng.uniform(100, 180, n),
                         "exang": np.arange(n) % 2, "oldpeak": rng.uniform(0, 3, n)})[data.FEATURES]


def native_row(age=45, target=0):
    return f"{age},1,2,120,200,0,1,150,0,1,2,0,3,{target}\n"


@pytest.fixture
def frozen(tmp_path):
    config, _ = runner.load_config()
    config = copy.deepcopy(config)
    config.update(outer_cv_folds=2, inner_cv_folds=2, stack_oof_folds=2)
    config["candidates"] = [{"id": "low", "model": "LogisticRegression", "parameters": {"C": .5}},
                            {"id": "high", "model": "LogisticRegression", "parameters": {"C": 2.}}]
    config["external_reference_candidate"] = "low"
    config["budget"]["cv_fits_per_track"] = 14
    source = tmp_path / "data" / "cardio_train.csv"
    source.parent.mkdir()
    source.write_text("synthetic source bytes")
    config["sources"] = {"data/cardio_train.csv": hashlib.sha256(source.read_bytes()).hexdigest()}
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(config))
    config, manifest, key = runner.freeze(tmp_path, path)
    return tmp_path, path, config, manifest, key


def fake_work(monkeypatch):
    X = clinical_frame()
    y = np.arange(len(X)) % 2
    monkeypatch.setattr(runner, "load_development", lambda *args: (X, y, {"synthetic": True}))
    calls = []

    def timed(function, *args, **kwargs):
        assert kwargs["memory_limit_mb"] == 2048
        calls.append(function.__name__)
        candidate = args[5] if function is runner.cv_task else args[4]
        return {"accuracy": .8 if candidate["id"] == "high" else .6,
                "train_rows": 30, "test_rows": 30, "correct": 24}

    monkeypatch.setattr(runner, "run_with_hard_timeout", timed)
    return calls, timed


def test_budget_is_frozen_and_validated(frozen):
    _, path, config, _, _ = frozen
    config["budget"]["cv_fits_per_track"] += 1
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="budget"):
        runner.load_config(path)


def test_manifest_rejects_source_and_code_drift(frozen, monkeypatch):
    root, path, _, _, _ = frozen
    monkeypatch.setattr(runner, "code_digest", lambda: "changed")
    with pytest.raises(ValueError, match="changed"):
        runner.freeze(root, path)
    (root / "data" / "cardio_train.csv").write_text("changed bytes")
    with pytest.raises(ValueError, match="hashes"):
        runner.freeze(root, path)


def test_completed_nested_search_and_final_are_never_repeated(frozen, monkeypatch):
    root, path, config, manifest, key = frozen
    calls, _ = fake_work(monkeypatch)
    runner.run_track(root, path, config, manifest, key, "cardio_training")
    records = runner.read_records(root)
    assert len(records) == 15  # 14 frozen CV fits and a training-only refit
    assert calls.count("final_task") == 1
    assert {r["candidate"] for r in records if r["phase"] == "nested_assessment"} == {"high"}
    assert {r["candidate"] for r in records if r["phase"] == "final"} == {"high"}
    original = (root / "results" / "heart_extension.csv").read_bytes()
    runner.run_track(root, path, config, manifest, key, "cardio_training")
    assert len(calls) == 15
    assert (root / "results" / "heart_extension.csv").read_bytes() == original


def test_completed_cli_returns_before_runtime_or_code_drift_checks(frozen, monkeypatch):
    root, path, config, manifest, key = frozen
    fake_work(monkeypatch)
    runner.run_track(root, path, config, manifest, key, "cardio_training")
    monkeypatch.setattr(runner, "ROOT", root)
    monkeypatch.setattr(runner, "freeze", lambda *args: pytest.fail("Complete evidence needs no new fit manifest"))
    monkeypatch.setattr(runner.importlib, "import_module", lambda *args: pytest.fail("Do not warm a fitting runtime"))
    original = (root / "results" / "heart_extension.csv").read_bytes()
    assert runner.main(["--run", "--track", "cardio_training", "--config", str(path)]) == 0
    assert (root / "results" / "heart_extension.csv").read_bytes() == original


def test_interrupted_marker_blocks_resume_without_repeating_completed_folds(frozen, monkeypatch):
    root, path, config, manifest, key = frozen
    calls, timed = fake_work(monkeypatch)

    def interrupted(*args, **kwargs):
        if len(calls) == 2:
            raise KeyboardInterrupt
        return timed(*args, **kwargs)

    monkeypatch.setattr(runner, "run_with_hard_timeout", interrupted)
    with pytest.raises(KeyboardInterrupt):
        runner.run_track(root, path, config, manifest, key, "cardio_training")
    assert len(runner.read_records(root)) == 2
    assert len(list((root / "results" / "heart_extension_attempts").glob("*.json"))) == 3
    monkeypatch.setattr(runner, "run_with_hard_timeout", timed)
    with pytest.raises(RuntimeError, match="Interrupted attempt"):
        runner.run_track(root, path, config, manifest, key, "cardio_training")
    assert len(calls) == 2
    assert len(runner.status(root)["blocked_attempts"]) == 1


def test_final_marker_precedes_fit_and_selection_precedes_external_scoring(frozen, monkeypatch):
    root, path, config, manifest, key = frozen
    calls, timed = fake_work(monkeypatch)

    def guarded(function, *args, **kwargs):
        if function is runner.final_task:
            choice = root / "results" / "heart_extension_selections" / f"{manifest['config_sha256']}_uci_heart.json"
            assert json.loads(choice.read_text())["candidate"]["id"] == "high"
            assert json.loads(choice.read_text())["external_results_consulted"] is False
            assert runner.attempt_path(root, args[-1]).exists()
        return timed(function, *args, **kwargs)

    monkeypatch.setattr(runner, "run_with_hard_timeout", guarded)
    runner.run_track(root, path, config, manifest, key, "uci_heart")
    assert calls.count("final_task") == 2  # selected winner and prespecified paper reference


def test_final_identity_does_not_change_with_search_bank(frozen):
    _, _, config, manifest, _ = frozen
    candidate = config["candidates"][0]
    key = runner.final_key(manifest, "cardio_training", candidate, config)
    changed = copy.deepcopy(config)
    changed["id"] = "a_different_bank"
    changed["candidates"].append({"id": "extra", "model": "LightGBM"})
    manifest = {**manifest, "config_sha256": "changed_bank"}
    assert runner.final_key(manifest, "cardio_training", candidate, changed) == key
    assert runner.final_key(manifest, "cardio_training", {**candidate, "id": "cosmetic_alias"}, changed) == key


def test_training_selection_ignores_external_rows(frozen):
    _, _, config, _, _ = frozen
    rows = [{"candidate": c["id"], "fold": i, "status": "ok", "accuracy": .6,
             "run_key": f"{c['id']}:{i}"} for c in config["candidates"] for i in range(2)]
    rows.append({"candidate": "high", "fold": 0, "status": "ok", "accuracy": 1., "phase": "final"})
    assert runner.select(config, rows)[1]["id"] == "low"
    rows[0]["status"] = "failed"
    assert runner.select(config, rows)[1]["id"] == "high"


def test_preprocessor_fits_bounds_only_on_training_and_predictions_are_deterministic():
    X = clinical_frame()
    y = np.arange(len(X)) % 2
    prep = ClinicalPreprocessor("uci_heart").fit(X.iloc[:40])
    original = prep.bounds_.copy()
    external = X.iloc[40:].copy()
    external["chol"] = 1e9
    assert np.isfinite(prep.transform(external)).all()
    pd.testing.assert_frame_equal(prep.bounds_, original)
    candidate = {"model": "LogisticRegression", "parameters": {"C": 1.}}
    a = HeartExtensionModel("uci_heart", candidate).fit(X, y)
    b = HeartExtensionModel("uci_heart", candidate).fit(X, y)
    np.testing.assert_array_equal(a.predict_proba(external), b.predict_proba(external))
    with pytest.raises(ValueError, match="schema"):
        a.predict_proba(external[external.columns[::-1]])


def test_stack_refits_preprocessing_and_balancer_inside_raw_grouped_folds(monkeypatch):
    from sklearn.tree import DecisionTreeClassifier
    X = clinical_frame()
    y = np.array([0] * 40 + [1] * 20)
    candidate = {"model": "PaRSEL", "reducer": "LDA", "sampler": "ProWRAS_reimplementation",
                 "meta_parameters": {"n_estimators": 2}}
    prepared = []
    original = HeartExtensionModel._prepare

    def prepare(self, frame, labels):
        prepared.append(set(frame.age))
        return original(self, frame, labels)

    monkeypatch.setattr(HeartExtensionModel, "_prepare", prepare)
    monkeypatch.setattr(HeartExtensionModel, "_model", lambda *args: DecisionTreeClassifier(max_depth=1, random_state=42))
    estimator = HeartExtensionModel("uci_heart", candidate, stack_folds=3).fit(X, y)
    assert len(prepared) == 4 and len(estimator.sampling_audit_) == 4
    assert all(len(part) == 40 for part in prepared[:-1]) and len(prepared[-1]) == 60
    assert all(a["class_counts_after"][0] == a["class_counts_after"][1] for a in estimator.sampling_audit_)
    assert all(sum(a["class_counts_after"]) > sum(a["class_counts_before"]) for a in estimator.sampling_audit_)


def test_native_data_missing_values_target_validation_and_provenance(tmp_path):
    frame = data.validate_table(native_row().encode() + native_row(50, 4).encode())
    assert frame.num.tolist() == [0, 4]
    with pytest.raises(ValueError, match="target"):
        data.validate_table(native_row(target=9).encode())
    folder = tmp_path / "data" / "uci_heart"
    folder.mkdir(parents=True)
    p = folder / "processed.cleveland.data"
    p.write_text(native_row())
    (folder / "provenance.json").write_text(json.dumps({"files": {p.name: {"sha256": "bad"}}}))
    with pytest.raises(ValueError, match="mismatch"):
        data.fetch(tmp_path)


def test_development_removes_cross_hospital_duplicates_without_reading_external_targets(tmp_path, monkeypatch):
    folder = tmp_path / "data" / "uci_heart"
    folder.mkdir(parents=True)
    (folder / "processed.cleveland.data").write_text(native_row(45, 0) + native_row(50, 1) + native_row(55, 0))
    (folder / "processed.hungarian.data").write_text(native_row(45, 4) + native_row(60, 0))
    original = pd.read_csv

    def guarded(path, *args, **kwargs):
        if Path(path).name == "processed.hungarian.data":
            assert "num" not in kwargs["usecols"]
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded)
    X, y, metadata = runner.load_development(tmp_path, "uci_heart", {})
    assert X.age.tolist() == [50., 55.] and y.tolist() == [1, 0]
    assert metadata["development_rows_removed_for_shared_predictors"] == 1


def test_corrupt_or_duplicate_ledger_stops_execution(tmp_path):
    from scripts.run_queue import append_csv
    path = tmp_path / "results" / "heart_extension.csv"
    append_csv(path, runner.FIELDS, {"run_key": "same", "status": "ok"})
    append_csv(path, runner.FIELDS, {"run_key": "same", "status": "ok"})
    with pytest.raises(ValueError, match="Duplicate"):
        runner.read_records(tmp_path)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Corrupt"):
        runner.read_records(tmp_path)


def test_final_cardio_refit_does_not_load_or_score_a_test_set(tmp_path, monkeypatch):
    X = clinical_frame()
    y = np.arange(len(X)) % 2
    # A synthetic clinical-schema estimator stands in for the cardio candidate.
    monkeypatch.setattr(runner, "candidate_model", lambda *args: HeartExtensionModel("uci_heart", {"model": "LogisticRegression"}))
    monkeypatch.setattr(runner, "clinical_features", lambda *args: pytest.fail("No external data may be read"))
    result = runner.final_task(tmp_path, "cardio_training", X, y, {}, {}, "synthetic")
    assert "accuracy" not in result and "roc_auc" not in result
    assert (tmp_path / result["artifact"]).exists()


def test_shared_queue_lock_blocks_a_second_extension_owner(tmp_path):
    from scripts.run_queue import QueueLock
    lock = tmp_path / "logs" / "queue.lock"
    with QueueLock(lock), pytest.raises(RuntimeError, match="Another queue"), QueueLock(lock):
        pass


@pytest.mark.skipif(sys.platform != "linux", reason="Linux parent-death signal")
def test_actual_parent_kill_stops_child_and_marker_blocks_resume(frozen):
    root, path, config, manifest, key = frozen
    script = '''
import os,sys,time
from pathlib import Path
from scripts import heart_extension as r
root,path=Path(sys.argv[1]),Path(sys.argv[2])
config,frozen,key=r.freeze(root,path)
def slow():
    (root/'child.pid').write_text(str(os.getpid()))
    time.sleep(60)
r.execute(root,path,config,frozen,key,'cardio_training','training_cv','kill',config['candidates'][0],0,slow,())
'''
    child_pid = None

    def running(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
        except (FileNotFoundError, ProcessLookupError):
            return False

    process = subprocess.Popen([sys.executable, "-c", script, str(root), str(path)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    try:
        deadline = time.monotonic() + 8
        while not (root / "child.pid").exists() and time.monotonic() < deadline:
            if process.poll() is not None:
                pytest.fail(str(process.communicate(timeout=1)))
            time.sleep(.05)
        assert (root / "child.pid").exists()
        child_pid = int((root / "child.pid").read_text())
        process.kill()
        process.communicate(timeout=5)
        deadline = time.monotonic() + 3
        while running(child_pid) and time.monotonic() < deadline:
            time.sleep(.05)
        assert not running(child_pid)
        with pytest.raises(RuntimeError, match="Interrupted attempt"):
            runner.execute(root, path, config, manifest, key, "cardio_training", "training_cv", "kill",
                           config["candidates"][0], 0, lambda: pytest.fail("Must not refit"), ())
        assert not runner.read_records(root)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)
        if child_pid and running(child_pid):
            os.kill(child_pid, signal.SIGKILL)
