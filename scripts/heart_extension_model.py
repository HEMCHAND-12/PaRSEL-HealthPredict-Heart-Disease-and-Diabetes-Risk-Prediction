"""Fold-local estimators for the frozen heart extension experiment."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from scripts.components import make_component_sampler
from scripts.heart_track import FEATURES as CARDIO_FEATURES
from scripts.heart_track import HeartPreprocessor
from scripts.run_experiments import make_model, model_scores
from scripts.training_search import grouped_folds


class ClinicalPreprocessor:
    """Fixed feature derivations; all imputation, clipping and scaling fit locally."""

    def __init__(self, track):
        self.track = track

    def _frame(self, frame):
        out = frame.copy()
        if self.track == "cardio_training":
            for name in ("height", "weight", "ap_hi", "ap_lo"):
                out[name] = out[name].where(out[name] > 0)
            out["bmi"] = out.weight / (out.height / 100) ** 2
            out["pulse_pressure"] = out.ap_hi - out.ap_lo
            out["mean_arterial_pressure"] = (out.ap_hi + 2 * out.ap_lo) / 3
        else:
            for name in ("trestbps", "chol", "thalach"):
                out[name] = out[name].where(out[name] > 0)
        return out.replace([np.inf, -np.inf], np.nan)

    def fit(self, frame, y=None):
        clean = self._frame(frame)
        self.categorical_ = (["gender", "cholesterol", "gluc", "smoke", "alco", "active"]
                             if self.track == "cardio_training" else ["sex", "cp", "fbs", "restecg", "exang"])
        self.numeric_ = [name for name in clean if name not in self.categorical_]
        self.bounds_ = clean[self.numeric_].quantile([.005, .995])
        clean = self._clip(clean)
        self.transformer_ = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), self.numeric_),
            ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                                          OneHotEncoder(handle_unknown="ignore", sparse_output=False)), self.categorical_),
        ]).fit(clean)
        return self

    def _clip(self, frame):
        out = frame.copy()
        for name in self.numeric_:
            lo, hi = self.bounds_[name].to_numpy()
            if np.isfinite(lo) and np.isfinite(hi):
                out[name] = out[name].clip(lo, hi)
        return out

    def transform(self, frame):
        return self.transformer_.transform(self._clip(self._frame(frame)))


class HeartExtensionModel(ClassifierMixin, BaseEstimator):
    """PaRSEL architecture or explicitly labelled alternative base learner.

    Stacking refits preprocessing, LDA and the sampler in every grouped OOF fold.
    No evaluation-label argument exists in this estimator.
    """

    def __init__(self, track, candidate, seed=42, stack_folds=3):
        self.track = track
        self.candidate = candidate
        self.seed = seed
        self.stack_folds = stack_folds

    def _prepare(self, frame, labels):
        paper_cardio = self.track == "cardio_training" and self.candidate["model"] == "PaRSEL"
        prep = (HeartPreprocessor() if paper_cardio else ClinicalPreprocessor(self.track)).fit(frame, labels)
        values = prep.transform(frame)
        reducer = None
        if self.candidate.get("reducer", "none") == "LDA":
            reducer = LinearDiscriminantAnalysis(n_components=1).fit(values, labels)
            values = reducer.transform(values)
        if self.candidate.get("sampler", "none") != "none":
            before = np.bincount(labels, minlength=2).tolist()
            values, labels = make_component_sampler(self.candidate["sampler"], random_state=self.seed).fit_resample(values, labels)
            self.sampling_audit_.append({"class_counts_before": before,
                                        "class_counts_after": np.bincount(labels, minlength=2).tolist(),
                                        "provenance": "re-implementation, not reference code"})
        return (prep, reducer), values, labels

    @staticmethod
    def _transform(objects, frame):
        prep, reducer = objects
        values = prep.transform(frame)
        return reducer.transform(values) if reducer is not None else values

    def _model(self, name, parameters=None):
        if name == "LogisticRegression":
            return LogisticRegression(max_iter=2000, random_state=self.seed, **(parameters or {}))
        return make_model(name, parameters or {})

    def _base(self, name):
        return self._model(name, self.candidate.get("base_overrides", {}).get(name, {}))

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame) or X.columns.duplicated().any():
            raise ValueError("Unique named raw predictor columns are required")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        y = np.asarray(y, dtype=int)
        if set(np.unique(y)) != {0, 1} or len(X) != len(y):
            raise ValueError("Both binary training classes are required")
        if self.track == "cardio_training" and set(X.columns) != set(CARDIO_FEATURES):
            raise ValueError("Cardio source requires exactly the original eleven predictors")
        self.sampling_audit_ = []
        self.classes_ = np.array([0, 1])
        self.thresholds_ = {"fixed_0.50": .5}
        self.default_threshold_name_ = "fixed_0.50"
        if self.candidate["model"] == "PaRSEL":
            self.base_names_ = ("PAC", "Ridge", "SGD", "XGBoost")
            oof = np.empty((len(X), len(self.base_names_)))
            for fit, valid in grouped_folds(X, y, self.stack_folds, self.seed):
                objects, values, labels = self._prepare(X.iloc[fit], y[fit])
                validation = self._transform(objects, X.iloc[valid])
                for column, name in enumerate(self.base_names_):
                    oof[valid, column] = model_scores(self._base(name).fit(values, labels), validation)
            self.meta_ = self._model("LogitBoost_true", self.candidate["meta_parameters"]).fit(oof, y)
            self.transformer_, values, labels = self._prepare(X, y)
            self.models_ = [self._base(name).fit(values, labels) for name in self.base_names_]
        else:
            self.transformer_, values, labels = self._prepare(X, y)
            parameters = {**self.candidate.get("parameters", {}),
                          **self.candidate.get("track_parameters", {}).get(self.track, {})}
            self.estimator_ = self._model(self.candidate["model"], parameters).fit(values, labels)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "transformer_")
        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError("Predictor schema/order differs from training")
        values = self._transform(self.transformer_, X)
        if self.candidate["model"] == "PaRSEL":
            values = np.column_stack([model_scores(model, values) for model in self.models_])
            estimator = self.meta_
        else:
            estimator = self.estimator_
        score = model_scores(estimator, values)
        if not hasattr(estimator, "predict_proba"):
            score = expit(score)
        return np.column_stack([1-score, score])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= .5).astype(int)
