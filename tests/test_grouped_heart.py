"""Small synthetic stack checks; no project model is retrained."""
import io

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from scripts.grouped_heart import GroupSafeHeartPaRSEL
from scripts.heart_track import FEATURES, HeartPaRSEL, HeartPreprocessor


def sample():
    groups = np.repeat(np.arange(30), 2)
    X = pd.DataFrame({
        "age": 30 + groups, "gender": 1 + groups % 2, "height": 170, "weight": 70,
        "ap_hi": 120, "ap_lo": 80, "cholesterol": 1, "gluc": 1,
        "smoke": 0, "alco": 0, "active": 1,
    })
    return X, pd.Series(np.tile([0, 1], 30))


def test_grouped_heart_keeps_conflicting_label_predictors_together():
    X, y = sample()
    model = GroupSafeHeartPaRSEL(n_splits=3)
    partitions = list(model._folds(X, y.to_numpy()))
    covered = np.zeros(len(X), dtype=int)
    for fit, valid in partitions:
        assert not set(model.oof_group_codes_[fit]) & set(model.oof_group_codes_[valid])
        assert set(y.iloc[fit]) == set(y.iloc[valid]) == {0, 1}
        covered[valid] += 1
    assert np.all(covered == 1)
    other = GroupSafeHeartPaRSEL(n_splits=3)
    for left, right in zip(partitions, other._folds(X, y.to_numpy()), strict=True):
        np.testing.assert_array_equal(left[0], right[0])
        np.testing.assert_array_equal(left[1], right[1])


def test_legacy_heart_split_policy_is_preserved():
    X, y = sample()
    expected = StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)
    for actual, wanted in zip(HeartPaRSEL()._folds(X, y.to_numpy()), expected, strict=True):
        np.testing.assert_array_equal(actual[0], wanted[0])
        np.testing.assert_array_equal(actual[1], wanted[1])


def test_grouped_heart_fits_preprocessing_and_reducer_inside_each_fold(monkeypatch):
    X, y = sample()
    fits, reductions, sampling = [], [], []

    class TrackingPreprocessor(HeartPreprocessor):
        def fit(self, frame, y=None):
            fits.append(frame.index.to_numpy())
            return super().fit(frame, y)

    def reduce(name, matrix, labels):
        reductions.append((len(matrix), len(labels)))
        return None, matrix

    def resample(name, matrix, labels):
        sampling.append((len(matrix), len(labels)))
        return matrix, labels

    monkeypatch.setattr("scripts.heart_track.HeartPreprocessor", TrackingPreprocessor)
    monkeypatch.setattr("scripts.heart_track.reducer", reduce)
    monkeypatch.setattr("scripts.heart_track.resample_if_imbalanced", resample)
    monkeypatch.setattr("scripts.heart_track._classifier", lambda name: DecisionTreeClassifier(max_depth=1, random_state=42))
    model = GroupSafeHeartPaRSEL(reducer_name="LDA", n_splits=3).fit(X, y)
    assert len(fits) == len(reductions) == len(sampling) == 4
    for observed, (fit, valid) in zip(fits[:3], model.oof_partitions_, strict=True):
        np.testing.assert_array_equal(observed, X.index[fit])
        assert not set(X.loc[observed, "age"]) & set(X.iloc[valid].age)
    np.testing.assert_array_equal(fits[-1], X.index)
    before = model.preprocessor_.bounds_.copy()
    external = X.head(3).copy()
    external["age"] = 1000
    assert model.predict_proba(external).shape == (3, 2)
    assert model.preprocessor_.bounds_ == before
    assert len(fits) == 4  # prediction never refits preprocessing
    monkeypatch.setattr("scripts.heart_track.HeartPreprocessor", HeartPreprocessor)
    model = GroupSafeHeartPaRSEL(n_splits=3).fit(X, y)
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    buffer.seek(0)
    restored = joblib.load(buffer)
    np.testing.assert_array_equal(model.predict_proba(X), restored.predict_proba(X))


@pytest.mark.parametrize("n_splits", [1, 99])
def test_grouped_heart_rejects_unusable_split_counts(n_splits):
    X, y = sample()
    with pytest.raises(ValueError):
        list(GroupSafeHeartPaRSEL(n_splits=n_splits)._folds(X, y.to_numpy()))


def test_grouped_heart_rejects_missing_predictors():
    X, y = sample()
    X.loc[0, FEATURES[0]] = np.nan
    with pytest.raises(ValueError, match="Missing"):
        list(GroupSafeHeartPaRSEL()._folds(X, y.to_numpy()))
