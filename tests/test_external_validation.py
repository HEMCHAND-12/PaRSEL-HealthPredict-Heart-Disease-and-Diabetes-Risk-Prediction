"""Separate shared-feature model checks on synthetic cohorts only."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from scripts import external_validation as external
from scripts import run_queue as queue


@pytest.fixture
def cohorts(tmp_path, monkeypatch):
    config, _ = external.load_config()
    config["development_split_folds"] = 2
    path = tmp_path / "external_config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(external, "CONFIG", path)
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    queue.source_hash.cache_clear()
    (tmp_path / "data").mkdir()
    group = np.repeat(np.arange(30), 2)
    frame = pd.DataFrame({"age": group + 25, "bmi": 20 + group * 0.2,
                          "blood_glucose_level": 90 + group, "diabetes": np.tile([0, 1], 30),
                          "HbA1c_level": 999})
    frame.to_csv(tmp_path / config["development_source"], index=False)
    pima = pd.DataFrame([[0, 130, 80, 20, 100, 25, 0.5, 40, 0],
                         [1, 0, 90, 25, 110, 0, 0.6, 50, 1],
                         [1, 160, 80, 20, 100, 28, 0.5, 45, 1],
                         [0, 120, 80, 20, 100, 24, 0.5, 35, 0]], columns=config["pima_columns"])
    source = tmp_path / config["external_source"]
    pima.to_csv(source, index=False)
    (tmp_path / config["external_provenance_file"]).write_text(json.dumps({"source_url": "https://example.test/synthetic-pima", "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}))
    yield tmp_path, path, config, frame, pima
    queue.source_hash.cache_clear()


def test_pima_native_schema_and_missing_zero_policy(cohorts):
    root, _path, config, _, frame = cohorts
    X, y = external.read_pima(root / config["external_source"], config)
    assert list(X.columns) == ["age", "bmi", "glucose"]
    assert np.isnan(X.loc[1, "bmi"]) and np.isnan(X.loc[1, "glucose"])
    assert y.tolist() == frame.Outcome.tolist()
    headerless = root / "headerless.csv"
    frame.to_csv(headerless, header=False, index=False)
    other, labels = external.read_pima(headerless, config)
    pd.testing.assert_frame_equal(X, other)
    np.testing.assert_array_equal(y, labels)


def test_external_pipeline_imputation_is_learned_from_development_only(cohorts):
    root, _, config, development, _ = cohorts
    X = development[["age", "bmi", "blood_glucose_level"]].copy()
    X.columns = config["features"]
    model = external.pipeline(config).fit(X, development.diabetes)
    before = model.named_steps["imputer"].statistics_.copy()
    test, _ = external.read_pima(root / config["external_source"], config)
    model.predict_proba(test)
    np.testing.assert_array_equal(model.named_steps["imputer"].statistics_, before)
    assert len(before) == 3


def test_shared_model_never_loads_or_replaces_final_model(cohorts, monkeypatch):
    import joblib
    root, path, config, _, _ = cohorts
    (root / "models").mkdir()
    final = root / "models" / "final_model.joblib"
    final.write_bytes(b"original-final-model-do-not-load")
    monkeypatch.setattr(joblib, "load", lambda *args: pytest.fail("must not load the final model"))
    key = external.identity(root, path) + ":test_v1"
    result = external.evaluate(root, key, path)
    assert result["model"] == "diabetes_shared_features_v1"
    assert json.loads(result["feature_names"]) == ["age", "bmi", "glucose"]
    assert result["measurement_warning"] == config["measurement_warning"]
    assert final.read_bytes() == b"original-final-model-do-not-load"
    assert len(list((root / "models" / "shared_feature_models").glob("*.joblib"))) == 1


def test_queue_external_marker_precedes_fit_and_recovery_cannot_rescore(cohorts, monkeypatch):
    from scripts import hard_timeout
    root, _, _, _, _ = cohorts
    cell = next(c for c in queue.plan() if c.job == "J9")
    assert queue.Evidence().state(cell)[0] == "pending"
    calls = []

    def execute(function, actual, log, timeout_seconds):
        assert queue.marker_path(cell).exists()
        assert timeout_seconds == 600
        calls.append(actual)
        return function(actual, log)

    monkeypatch.setattr(hard_timeout, "run_with_hard_timeout", execute)
    assert queue.run([cell]) == 0
    assert queue.run([cell], retry="new_attempt") == 0
    assert len(calls) == 1
    assert len(queue.rows(root / "results" / "external_validation.csv")) == 1


def test_external_provenance_and_frozen_identity_are_required(cohorts):
    root, path, config, _, _ = cohorts
    assert not external.readiness(root, path)
    key = external.identity(root, path) + ":v1"
    source = root / config["external_source"]
    source.write_text(source.read_text() + "\n")
    assert external.readiness(root, path)
    with pytest.raises(ValueError, match="changed"):
        external.evaluate(root, key, path)
