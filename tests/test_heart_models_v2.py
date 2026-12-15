"""Synthetic checks for native categorical fitting and the closed test cohorts."""
import copy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from scripts import heart_extension as runner
from scripts import heart_models_v2 as v2
from scripts.fetch_heart_data import COLUMNS


def frame(n=60):
    rng = np.random.RandomState(67)
    out = pd.DataFrame({"age": np.arange(n) + 25., "sex": np.arange(n) % 2, "cp": np.arange(n) % 4 + 1,
                        "trestbps": rng.uniform(95, 160, n), "chol": rng.uniform(130, 260, n), "fbs": np.arange(n) % 2,
                        "restecg": np.arange(n) % 3, "thalach": rng.uniform(100, 190, n), "exang": np.arange(n) % 2,
                        "oldpeak": rng.uniform(0, 3, n), "slope": np.arange(n) % 3 + 1, "thal": 3.})
    return out[v2.FEATURES]


def write_native(path, X, labels):
    out = X.copy()
    out["ca"] = 0
    out["num"] = labels
    out[COLUMNS].to_csv(path, header=False, index=False, na_rep="?")


def test_native_preprocessing_preserves_categories_and_learns_only_training_medians():
    X = frame()
    X.loc[0, "chol"] = np.nan
    prep = v2.V2Preprocessor("uci_heart", native=True).fit(X.iloc[:40])
    bounds, medians = prep.bounds_.copy(), prep.medians_.copy()
    external = X.iloc[40:].copy()
    external["chol"] = np.nan
    external["thal"] = 99
    values = prep.transform(external)
    assert isinstance(values, pd.DataFrame)
    assert values.thal.tolist() == ["99"] * len(external)
    assert values.chol.tolist() == [medians.chol] * len(external)
    assert all(isinstance(v, str) for v in values.sex)
    pd.testing.assert_frame_equal(prep.bounds_, bounds)
    pd.testing.assert_series_equal(prep.medians_, medians)


def test_native_catboost_seed_determinism_and_no_evaluation_set():
    X = frame()
    y = np.arange(len(X)) % 2
    candidate = {"model": "CatBoost_native", "parameters": {"iterations": 6, "depth": 2}}
    a = v2.V2HeartModel("uci_heart", candidate).fit(X, y)
    b = v2.V2HeartModel("uci_heart", candidate).fit(X, y)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
    assert a.estimator_.get_params()["use_best_model"] is False
    assert a.estimator_.get_cat_feature_indices()


def test_v2_rejects_target_and_angiographic_measurement_as_predictors():
    X = frame()
    y = np.arange(len(X)) % 2
    for bad in ("num", "ca"):
        with pytest.raises(ValueError, match="forbidden"):
            v2.V2HeartModel("uci_heart", {"model": "LogisticRegression"}).fit(X.assign(**{bad: y}), y)


def test_shared_panel_grouping_keeps_conflicting_labels_together():
    X = frame(30)
    twin = X.copy()
    twin["slope"] = 5 - twin.slope
    twin["thal"] = 7
    X = pd.concat([X, twin], ignore_index=True)
    y = np.r_[np.arange(30) % 2, 1 - np.arange(30) % 2]
    for fit, valid in v2.folds(X, y, 3, 42):
        assert not set(X.iloc[fit].age) & set(X.iloc[valid].age)


def test_version2_cannot_replace_fresh_cohorts_with_hungary(tmp_path):
    config = json.loads((runner.ROOT / "configs" / "heart_native_search_v2.json").read_text())
    config["external_sites"] = ["processed.hungarian.data"]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Hungary stays closed"):
        runner.load_config(path)


def test_development_does_not_read_fresh_targets_or_any_hungarian_data(tmp_path, monkeypatch):
    folder = tmp_path / "data" / "uci_heart"
    folder.mkdir(parents=True)
    X = frame()
    write_native(folder / "processed.cleveland.data", X, np.arange(len(X)) % 2)
    for name in v2.SITES:
        write_native(folder / name, frame(5).assign(age=lambda f: f.age + 100), ["NOT_READ"] * 5)
    original = pd.read_csv

    def guarded(path, *args, **kwargs):
        assert "hungarian" not in str(path)
        assert "ca" not in kwargs["usecols"]
        if any(str(path).endswith(name) for name in v2.SITES):
            assert "num" not in kwargs["usecols"]
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded)
    development, labels, receipt = v2.development(tmp_path, {"external_sites": list(v2.SITES)})
    assert len(development) == len(labels) == 60
    assert receipt["external_labels_read"] is False


def test_final_assessment_refuses_unmarked_fitting(tmp_path):
    with pytest.raises(RuntimeError, match="marker"):
        v2.final_assessment(tmp_path, frame(), np.arange(60) % 2, {}, {}, "unclaimed")


def test_status_keeps_measurements_and_blocking_markers_in_their_search_version(tmp_path):
    from scripts.run_queue import append_csv, durable_marker
    for name in ("old_search", "new_search"):
        append_csv(tmp_path / "results" / "heart_extension.csv", runner.FIELDS,
                   {"run_key": name, "search_key": name, "status": "ok", "track": "uci_heart", "phase": "final"})
        durable_marker(runner.attempt_path(tmp_path, name), {"run_key": name, "search_key": name})
        durable_marker(runner.attempt_path(tmp_path, name + ":interrupted"),
                       {"run_key": name + ":interrupted", "search_key": name})
    report = runner.status(tmp_path, "new_search")
    assert report["rows"] == 1
    assert report["tracks"]["uci_heart"]["final"][0]["search_key"] == "new_search"
    assert report["blocked_attempts"] == ["new_search:interrupted"]


def test_tiny_version2_workflow_freezes_selection_then_scores_once(tmp_path, monkeypatch):
    folder = tmp_path / "data" / "uci_heart"
    folder.mkdir(parents=True)
    X = frame()
    write_native(folder / "processed.cleveland.data", X, np.arange(len(X)) % 2)
    for name in v2.SITES:
        write_native(folder / name, frame(8).assign(age=lambda f: f.age + 100), np.arange(8) % 2)
    config = copy.deepcopy(json.loads((runner.ROOT / "configs" / "heart_native_search_v2.json").read_text()))
    config.update(outer_cv_folds=2, inner_cv_folds=2, stack_oof_folds=2)
    config["candidates"] = [{"id": "tiny_a", "model": "LogisticRegression", "clinical_panel": "shared10"},
                            {"id": "tiny_b", "model": "LogisticRegression", "parameters": {"C": .5}}]
    config["external_reference_candidate"] = "tiny_a"
    config["budget"]["cv_fits_per_track"] = 14
    config["sources"] = {str(p.relative_to(tmp_path)): hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    config, frozen, key = runner.freeze(tmp_path, path)
    original = pd.read_csv

    def guarded(source, *args, **kwargs):
        assert "hungarian" not in str(source)
        if any(str(source).endswith(name) for name in v2.SITES) and "num" in kwargs.get("usecols", []):
            choice = tmp_path / "results" / "heart_extension_selections" / f"{frozen['config_sha256']}_uci_heart.json"
            assert choice.exists() and not json.loads(choice.read_text())["external_results_consulted"]
            assert any("HEART_EXTENSION_FINAL" in p.read_text() for p in (tmp_path / "results" / "heart_extension_attempts").glob("*.json"))
        return original(source, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded)
    runner.run_track(tmp_path, path, config, frozen, key, "uci_heart")
    before = (tmp_path / "results" / "heart_extension.csv").read_bytes()
    assert runner.completed_records(tmp_path, config, frozen["config_sha256"], "uci_heart")
    runner.run_track(tmp_path, path, config, frozen, key, "uci_heart")
    assert (tmp_path / "results" / "heart_extension.csv").read_bytes() == before
    final = [r for r in runner.read_records(tmp_path) if r["phase"] == "final"]
    assert 1 <= len(final) <= 2
    assert all(int(r["test_rows"]) == 16 for r in final)
    for row in final:
        details = (tmp_path / row["predictions"]).with_suffix(".metrics.json")
        metrics = json.loads(details.read_text())
        assert set(metrics["sites"]) == set(v2.SITES)
        assert "balanced_accuracy" in metrics["pooled"]
