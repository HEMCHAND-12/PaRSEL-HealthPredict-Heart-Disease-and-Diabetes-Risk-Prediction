"""Small synthetic checks only: no project test set or experiment ledger is used."""
import importlib.metadata

import numpy as np
import pytest
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.tree import DecisionTreeRegressor

from scripts.components import OPTIONAL_PINS, make_component_model, make_component_sampler
from scripts.logitboost import LogitBoostClassifier
from scripts.run_experiments import make_model
from scripts.sampler_reimplementations import LoRASReimplementation, ProWRASReimplementation


@pytest.fixture
def numeric_training():
    rng = np.random.RandomState(11)
    # Overlapping classes exercise informative-minority selection in MWMOTE.
    X = rng.normal(size=(80, 4))
    y = np.array([0] * 55 + [1] * 25)
    return X, y


@pytest.mark.parametrize("name", ["ProWRAS_reimplementation", "LoRAS_reimplementation", "MWMOTE_reference", "RWOS_reference"])
def test_sampler_counts_seed_and_input_isolation(name, numeric_training):
    X, y = numeric_training
    before_X, before_y = X.copy(), y.copy()
    one_X, one_y = make_component_sampler(name, 23).fit_resample(X, y)
    two_X, two_y = make_component_sampler(name, 23).fit_resample(X, y)
    assert np.unique(one_y, return_counts=True)[1].tolist() == [55, 55]
    np.testing.assert_array_equal(one_X, two_X)
    np.testing.assert_array_equal(one_y, two_y)
    different_X, _ = make_component_sampler(name, 24).fit_resample(X, y)
    assert not np.array_equal(one_X[len(X):], different_X[len(X):])
    np.testing.assert_array_equal(X, before_X)
    np.testing.assert_array_equal(y, before_y)
    np.testing.assert_array_equal(one_X[:len(X)], X)
    assert np.isfinite(one_X).all()
    assert clone(make_component_sampler(name)).get_params() == make_component_sampler(name).get_params()


@pytest.mark.parametrize("name", ["ProWRAS_reimplementation", "LoRAS_reimplementation", "MWMOTE_reference", "RWOS_reference"])
def test_pipeline_resamples_training_only(name, numeric_training):
    X, y = numeric_training
    sampler = make_component_sampler(name)
    seen = []
    original = sampler.fit_resample

    def track_training(values, labels):
        seen.append(values.copy())
        assert not np.any(values > 1000)
        return original(values, labels)

    sampler.fit_resample = track_training
    pipeline = Pipeline([("sampler", sampler), ("classifier", LogisticRegression())])
    pipeline.fit(X, y)
    heldout = np.full((6, 4), 10000.0)
    preserved = heldout.copy()
    pipeline.predict(heldout)
    pipeline.predict(heldout * 2)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], X)
    np.testing.assert_array_equal(heldout, preserved)


@pytest.mark.parametrize("cls", [ProWRASReimplementation, LoRASReimplementation])
def test_reimplementations_edge_cases_and_labels(cls):
    sampler = cls(random_state=4)
    assert sampler.implementation_label == "re-implementation, not reference code"
    X = np.ones((5, 2))
    y = np.array(["minor", "major", "major", "major", "major"])
    result, labels = sampler.fit_resample(X, y)
    assert result.shape == (8, 2)
    assert np.unique(labels, return_counts=True)[1].tolist() == [4, 4]
    assert np.isfinite(result).all()
    balanced = np.array([0, 0, 1, 1])
    result, labels = sampler.fit_resample(X[:4], balanced)
    assert len(result) == len(labels) == 4
    with pytest.raises(ValueError, match="two"):
        sampler.fit_resample(X, np.zeros(5))
    with pytest.raises(ValueError):
        cls(noise_scale=-1).fit_resample(X, y)


def test_prowras_partitions_minority_and_allocates_exact_deficit(numeric_training):
    X, y = numeric_training
    sampler = ProWRASReimplementation(n_boundary_neighbors=1).fit_resample
    obj = sampler.__self__
    sampler(X, y)
    assert sum(obj.cluster_allocations_) == 30
    np.testing.assert_array_equal(np.sort(np.concatenate(obj.cluster_indices_)), np.flatnonzero(y == 1))
    assert obj.cluster_weights_.sum() == pytest.approx(1)
    assert np.all(np.diff(obj.cluster_weights_) <= 0)


def test_logitboost_first_newton_step_is_weighted_least_squares():
    X = np.arange(6).reshape(-1, 1)
    y = np.array([0, 0, 0, 0, 1, 1])
    external = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    model = LogitBoostClassifier(n_estimators=1, random_state=7).fit(X, y, sample_weight=external)
    expected = DecisionTreeRegressor(max_depth=1).fit(X, 4 * (y - 0.5), sample_weight=external * 0.25)
    np.testing.assert_allclose(model.decision_function(X), expected.predict(X))
    assert model.predict_proba(X).shape == (6, 2)
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1)


def test_logitboost_loss_clone_labels_and_determinism(numeric_training):
    X, y = numeric_training
    labels = np.where(y, "yes", "no")
    estimator = LogitBoostClassifier(n_estimators=20, learning_rate=0.3)
    fitted = clone(estimator).fit(X, labels)
    duplicate = clone(estimator).fit(X, labels)
    np.testing.assert_array_equal(fitted.predict_proba(X), duplicate.predict_proba(X))
    assert set(fitted.predict(X)) <= {"yes", "no"}
    assert log_loss(labels, fitted.predict_proba(X)) < np.log(2)
    assert fitted.train_loss_[-1] < fitted.train_loss_[0]
    before = fitted.predict_proba(X)
    fitted.predict_proba(X * 100)
    np.testing.assert_array_equal(before, fitted.predict_proba(X))
    assert isinstance(make_model("LogitBoost_surrogate"), GradientBoostingClassifier)
    assert isinstance(make_model("LogitBoost_true"), LogitBoostClassifier)


@pytest.mark.parametrize("kwargs", [{"n_estimators": 0}, {"learning_rate": 0}, {"weight_floor": 0}, {"max_response": -1}])
def test_logitboost_rejects_invalid_configuration(kwargs, numeric_training):
    with pytest.raises(ValueError):
        LogitBoostClassifier(**kwargs).fit(*numeric_training)


def test_logitboost_rejects_invalid_targets_weights_and_features(numeric_training):
    X, y = numeric_training
    with pytest.raises(ValueError, match="two"):
        LogitBoostClassifier().fit(X, y * 0)
    with pytest.raises(ValueError, match="sample_weight"):
        LogitBoostClassifier().fit(X, y, sample_weight=np.zeros(len(y)))
    model = LogitBoostClassifier(n_estimators=2).fit(X, y)
    with pytest.raises(ValueError):
        model.predict(X[:, :2])


@pytest.mark.parametrize("name,package,overrides", [
    ("LightGBM", "lightgbm", {"n_estimators": 4, "min_child_samples": 3}),
    ("CatBoost", "catboost", {"iterations": 4}),
])
def test_optional_learners_installed_pinned_and_fit_small_numeric_data(name, package, overrides, numeric_training):
    assert importlib.metadata.version(package) == OPTIONAL_PINS[package]
    X, y = numeric_training
    model = make_model(name, overrides)
    model.fit(X, y)
    predictions = model.predict_proba(X)
    assert predictions.shape == (len(y), 2)
    assert np.isfinite(predictions).all()
    np.testing.assert_allclose(predictions.sum(axis=1), 1)
    other = make_component_model(name, overrides).fit(X, y)
    np.testing.assert_allclose(predictions, other.predict_proba(X))


@pytest.mark.parametrize("suite,count", [("prowras-lda", 2), ("true-logitboost", 4), ("e3", 2), ("full-grid", 320)])
def test_component_commands_default_to_plan_without_loading_data(suite, count, monkeypatch, capsys):
    import scripts.component_experiments as runner

    def forbidden(*args, **kwargs):
        raise AssertionError("plan mode must not load project data or fit")

    monkeypatch.setattr(runner, "load_diabetes", forbidden)
    monkeypatch.setattr(runner, "load_heart", forbidden)
    monkeypatch.setattr(runner, "run_with_hard_timeout", forbidden)
    runner.main(["--suite", suite])
    assert f"Plan only: {count} configurations" in capsys.readouterr().out


def test_component_attempt_claim_is_durable_and_exclusive(tmp_path, monkeypatch):
    import json

    import scripts.component_experiments as runner

    monkeypatch.setattr(runner, "ATTEMPTS", tmp_path)
    row = {"run_key": "synthetic:v1", "timeout_seconds": 1800}
    assert runner.claim(row)
    assert not runner.claim(row)
    assert json.loads(next(tmp_path.glob("*.json")).read_text()) == row


def test_component_execution_guard_and_shared_comparator_on_synthetic_data(tmp_path, monkeypatch, numeric_training):
    import pandas as pd

    import scripts.component_experiments as runner

    X, y = numeric_training
    features = ["a", "b", "c", "d"]
    frame = pd.DataFrame(X, columns=features).assign(target=y)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "LEDGER", tmp_path / "ledger.csv")
    monkeypatch.setattr(runner, "ATTEMPTS", tmp_path / "attempts")
    monkeypatch.setattr(runner, "load_diabetes", lambda: (frame, features, "target"))
    monkeypatch.setattr(runner, "code_digest", lambda: "synthetic-code")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "diabetes_prediction_dataset.csv").write_text("synthetic-source")
    fitted = []

    def bounded_fit(*args, **kwargs):
        assert list((tmp_path / "attempts").glob("*.json")), "marker must precede fitting"
        assert args[7] == "fully_group_safe"
        assert args[11] is True
        assert kwargs["timeout_seconds"] == 1800
        fitted.append(args[12])
        counts = np.bincount(args[3][args[5]], minlength=2).tolist()
        return {"class_counts_before": counts, "class_counts_after": [max(counts)] * 2,
                "fit_seconds": 0.0}

    monkeypatch.setattr(runner, "run_with_hard_timeout", bounded_fit)
    runner.main(["--suite", "prowras-lda", "--track", "diabetes", "--execute"])
    monkeypatch.setattr(runner, "code_digest", lambda: "different-code-with-same-configuration")
    runner.main(["--suite", "prowras-lda", "--track", "diabetes", "--execute", "--version", "new_version"])
    assert fitted == ["LogitBoost_surrogate"]
    runner.main(["--suite", "true-logitboost", "--track", "diabetes", "--execute"])
    assert fitted == ["LogitBoost_surrogate", "LogitBoost_true"]
    assert "re-implementation, not reference code" in runner.LEDGER.read_text()


def test_corrected_stack_accepts_true_meta_and_extended_base_layer(monkeypatch):
    import pandas as pd
    from sklearn.tree import DecisionTreeClassifier

    import scripts.paper_protocol_replication as runner

    X = pd.DataFrame({"x": np.repeat(np.arange(40), 2)})
    y = np.tile([0, 1], 40)
    train, test = runner._indices(y, X, 42, "fully_group_safe")
    constructed = []

    def transform(track, raw, labels, fit, valid, reducer, full_fit, seed):
        assert not full_fit
        assert not set(fit) & set(test)
        assert runner._overlap_count(raw, fit, valid) == 0
        return raw.iloc[fit].to_numpy(), raw.iloc[valid].to_numpy(), 1, 1

    def model(name):
        constructed.append(name)
        if name == "LogitBoost_true":
            return LogitBoostClassifier(n_estimators=2)
        return DecisionTreeClassifier(max_depth=2, random_state=42)

    monkeypatch.setattr(runner, "_fit_transform", transform)
    monkeypatch.setattr(runner, "make_model", model)
    bases = ["PAC", "Ridge", "SGD", "XGBoost", "LightGBM", "CatBoost"]
    result = runner._fit_score("heart", X, y, 42, train, test, "fully_group_safe",
                               "LDA", "ProWRAS_reimplementation", "PaRSEL", True,
                               "LogitBoost_true", bases)
    assert constructed.count("LogitBoost_true") == 1
    assert constructed.count("LightGBM") == constructed.count("CatBoost") == 6
    assert result["class_counts_before"] == result["class_counts_after"]
