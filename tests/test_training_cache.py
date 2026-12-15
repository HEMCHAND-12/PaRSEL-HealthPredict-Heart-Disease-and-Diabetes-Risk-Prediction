import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from scripts import training_cache


class CountingEstimator(BaseEstimator):
    calls = 0

    def fit(self, X, y):
        type(self).calls += 1
        self.mean_ = float(np.asarray(X).mean() + np.asarray(y).mean())
        return self


def test_estimator_cache_contains_only_identical_training_state(tmp_path, monkeypatch):
    monkeypatch.setenv("PARSEL_TRAINING_CACHE", str(tmp_path))
    CountingEstimator.calls = 0
    X, y = np.arange(8).reshape(4, 2), np.array([0, 1, 0, 1])
    a = training_cache.estimator(CountingEstimator(), X, y)
    b = training_cache.estimator(CountingEstimator(), X, y)
    assert CountingEstimator.calls == 1 and a.mean_ == b.mean_
    training_cache.estimator(CountingEstimator(), X+1, y)
    assert CountingEstimator.calls == 2


def test_transform_cache_excludes_evaluation_labels_and_invalidates_training_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("PARSEL_TRAINING_CACHE", str(tmp_path))
    frame = pd.DataFrame({"a": [1., 2., 3., 4.]})
    y = np.array([0, 1, 0, 1])
    train, test = np.array([0, 1]), np.array([2, 3])
    calls = []
    def fit(track, X, labels, fit_idx, valid_idx, reducer, full, seed):
        assert not full
        calls.append(labels[fit_idx].copy())
        return X.iloc[fit_idx].to_numpy(), X.iloc[valid_idx].to_numpy(), 1, 1
    a = training_cache.transform(fit, "heart", frame, y, train, test, "none", False, 42)
    y[test] = 1-y[test]
    b = training_cache.transform(fit, "heart", frame, y, train, test, "none", False, 42)
    assert len(calls) == 1
    np.testing.assert_array_equal(a[0], b[0])
    y[train] = 1-y[train]
    training_cache.transform(fit, "heart", frame, y, train, test, "none", False, 42)
    assert len(calls) == 2


def test_cache_refuses_a_deliberately_leaky_transform(tmp_path, monkeypatch):
    monkeypatch.setenv("PARSEL_TRAINING_CACHE", str(tmp_path))
    with pytest.raises(ValueError, match="full-data"):
        training_cache.transform(None, "heart", None, None, None, None, "LDA", True, 42)


def test_resampling_cache_is_identical_and_never_repeats_the_fit(tmp_path, monkeypatch):
    monkeypatch.setenv("PARSEL_TRAINING_CACHE", str(tmp_path))
    calls = []
    def fit(name, X, y, seed):
        calls.append(seed)
        return X.copy(), y.copy()
    X, y = np.arange(8).reshape(4, 2), np.array([0, 1, 0, 1])
    first = training_cache.sample(fit, "ROS", X, y, 42)
    second = training_cache.sample(fit, "ROS", X, y, 42)
    assert calls == [42]
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("model", ["PAC", "PaRSEL"])
def test_cached_and_uncached_grouped_predictions_match_on_synthetic_data(tmp_path, monkeypatch, model):
    from sklearn.tree import DecisionTreeClassifier

    from scripts.paper_protocol_replication import _fit_score, _indices
    frame = pd.DataFrame({"x": np.repeat(np.arange(40), 2)})
    labels = np.tile([0, 1], 40)
    train, test = _indices(labels, frame, 42, "fully_group_safe")
    def transform(track, raw, y, fit, valid, reducer, full_fit, seed):
        assert not full_fit and not set(fit) & set(test)
        return raw.iloc[fit].to_numpy(), raw.iloc[valid].to_numpy(), 1, 1
    monkeypatch.setattr("scripts.paper_protocol_replication._fit_transform_uncached", transform)
    monkeypatch.setattr("scripts.paper_protocol_replication.make_model", lambda name: DecisionTreeClassifier(max_depth=2, random_state=42))
    monkeypatch.delenv("PARSEL_TRAINING_CACHE", raising=False)
    a = _fit_score("heart", frame, labels, 42, train, test, "fully_group_safe", "none", "ROS", model, True)
    monkeypatch.setenv("PARSEL_TRAINING_CACHE", str(tmp_path))
    b = _fit_score("heart", frame, labels, 42, train, test, "fully_group_safe", "none", "ROS", model, True)
    for name in ("accuracy", "precision", "recall", "f1_binary", "roc_auc", "tn", "fp", "fn", "tp"):
        assert a[name] == b[name]
