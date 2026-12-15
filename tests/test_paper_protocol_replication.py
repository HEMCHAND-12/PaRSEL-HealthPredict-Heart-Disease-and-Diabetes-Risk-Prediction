import json

import numpy as np
import pandas as pd

from scripts.paper_protocol_replication import (
    _fit_score,
    _indices,
    _overlap_count,
    _sample,
    claim_attempt,
    load_heart,
)


def test_attempt_marker_blocks_interrupted_retry(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.paper_protocol_replication.ATTEMPTS", tmp_path)
    assert claim_attempt("configuration:v1", 1800)
    assert not claim_attempt("configuration:v1", 1800)
    marker = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert marker["run_key"] == "configuration:v1"
    assert marker["timeout_seconds"] == 1800
    assert claim_attempt("configuration:v2", 600)


def test_audited_group_split_keeps_conflicting_labels_together():
    features = pd.DataFrame({"x": np.repeat(np.arange(30), 2)})
    y = np.tile([0, 1], 30)
    train, test = _indices(y, features, 42, "fully_group_safe")
    assert _overlap_count(features, train, test) == 0
    assert set(y[train]) == set(y[test]) == {0, 1}


def test_corrected_stack_refits_reduction_inside_grouped_oof(monkeypatch):
    from sklearn.tree import DecisionTreeClassifier

    features = pd.DataFrame({"x": np.repeat(np.arange(40), 2)})
    labels = np.tile([0, 1], 40)
    train, test = _indices(labels, features, 42, "fully_group_safe")
    calls = []

    def transform(track, raw, y, fit, valid, reducer, full_fit, seed):
        assert not full_fit
        assert not set(fit) & set(test)
        assert _overlap_count(raw, fit, valid) == 0
        calls.append((fit.copy(), valid.copy()))
        return raw.iloc[fit].to_numpy(), raw.iloc[valid].to_numpy(), 1, 1

    monkeypatch.setattr("scripts.paper_protocol_replication._fit_transform", transform)
    monkeypatch.setattr("scripts.paper_protocol_replication.make_model",
                        lambda name: DecisionTreeClassifier(max_depth=2, random_state=42))
    result = _fit_score("heart", features, labels, 42, train, test,
                        "fully_group_safe", "LDA", "ROS", "PaRSEL", True)
    assert len(calls) == 6  # full training transform and five fold-local fits
    assert result["test_rows"] == len(test)


def test_random_split_and_predictor_overlap_are_row_based():
    features = pd.DataFrame({"x": [0, 0, 1, 1, 2, 3]})
    y = np.array([0, 0, 0, 1, 1, 1])
    train, test = _indices(y, features, 42, "paper_random_split")
    overlap = _overlap_count(features, train, test)
    train_values = set(features.iloc[train].x)
    expected = sum(value in train_values for value in features.iloc[test].x)
    assert overlap == expected
    assert len(train) + len(test) == len(features)


def test_heart_cleaning_is_a_distinct_derived_frame():
    raw, features, target = load_heart(False)
    clean, clean_features, clean_target = load_heart(True)
    assert len(raw) == 70_000
    assert len(clean) == 68_622
    assert features == clean_features
    assert target == clean_target == "cardio"
    assert not bool(raw.height.between(100, 250).all())
    assert clean.height.between(100, 250).all()
    assert clean.weight.between(20, 300).all()
    assert clean.ap_hi.between(60, 250).all()
    assert clean.ap_lo.between(30, 150).all()
    assert clean.ap_lo.lt(clean.ap_hi).all()


def test_near_balanced_heart_sampler_is_a_noop():
    features = np.arange(200, dtype=float).reshape(100, 2)
    labels = np.array([0] * 50 + [1] * 50)
    sampled_X, sampled_y = _sample("ADASYN", features, labels, 42)
    assert sampled_X is features
    assert sampled_y is labels
