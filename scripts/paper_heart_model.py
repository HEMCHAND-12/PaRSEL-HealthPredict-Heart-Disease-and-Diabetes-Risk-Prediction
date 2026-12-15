"""Serializable PaRSEL refit matching the frozen heart search prediction path.

Used only to package a training-CV-selected configuration. No test labels or
threshold search enter this estimator. Synthetic parity checks cover the search
path; a packaged refit is not advertised as a new held-out evaluation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.utils.validation import check_is_fitted

from scripts.heart_track import FEATURES, HeartPreprocessor
from scripts.run_experiments import make_model, model_scores
from scripts.training_search import grouped_folds


class PaperHeartPaRSEL(ClassifierMixin, BaseEstimator):
    def __init__(self, candidate, config):
        self.candidate = candidate
        self.config = config

    def _transformer(self, X, y):
        prep = HeartPreprocessor().fit(X[FEATURES])
        values = prep.transform(X[FEATURES])
        name = self.candidate.get("reducer", self.config["reducer"])
        if name == "LDA":
            reducer = LinearDiscriminantAnalysis(n_components=1).fit(values, y)
        elif name == "RFE":
            reducer = RFE(RandomForestClassifier(n_estimators=100, max_depth=8, random_state=self.config["seed"], n_jobs=1),
                          n_features_to_select=max(1, int(np.ceil(values.shape[1]/2))), step=1).fit(values, y)
        elif name == "none":
            reducer = None
        else:
            raise ValueError("Paper heart packaging supports the declared LDA/RFE/none reducers")
        return prep, reducer

    @staticmethod
    def _transform(objects, X):
        prep, reducer = objects
        values = prep.transform(X[FEATURES])
        return reducer.transform(values) if reducer is not None else values

    def _sample(self, values, labels):
        if self.config.get("sampling_policy", "near_balanced_noop") == "exact_balance":
            from scripts.components import make_component_sampler
            result = make_component_sampler(self.config["sampler"], random_state=self.config["seed"]).fit_resample(values, labels)
        else:
            from scripts.paper_protocol_replication import _sample
            result = _sample(self.config["sampler"], values, labels, self.config["seed"])
        self.sampling_audit_.append({"class_counts_before": np.bincount(labels, minlength=2).tolist(),
                                     "class_counts_after": np.bincount(np.asarray(result[1], dtype=int), minlength=2).tolist()})
        return result

    def _model(self, name):
        return make_model(name, self.candidate.get("base_overrides", {}).get(name, {}))

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Raw heart predictors must be a DataFrame; age is in years")
        y = np.asarray(y)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("Binary training labels 0/1 with both classes are required")
        y = y.astype(int)
        self.base_names_ = ("PAC", "Ridge", "SGD", "XGBoost")
        self.sampling_audit_ = []
        oof = np.empty((len(X), len(self.base_names_)))
        for fit, valid in grouped_folds(X, y, self.config["stack_oof_folds"], self.config["seed"]):
            transformer = self._transformer(X.iloc[fit], y[fit])
            xb, yb = self._sample(self._transform(transformer, X.iloc[fit]), y[fit])
            xv = self._transform(transformer, X.iloc[valid])
            for column, name in enumerate(self.base_names_):
                oof[valid, column] = model_scores(self._model(name).fit(xb, yb), xv)
        self.meta_ = make_model(self.candidate["meta"], self.candidate.get("meta_parameters", {})).fit(oof, y)
        self.transformer_ = self._transformer(X, y)
        xb, yb = self._sample(self._transform(self.transformer_, X), y)
        self.base_models_ = [self._model(name).fit(xb, yb) for name in self.base_names_]
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = len(FEATURES)
        self.default_threshold_name_ = f"fixed_{float(self.config['threshold']):.2f}"
        self.thresholds_ = {self.default_threshold_name_: self.config["threshold"]}
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "meta_")
        values = self._transform(self.transformer_, X)
        meta_values = np.column_stack([model_scores(model, values) for model in self.base_models_])
        score = model_scores(self.meta_, meta_values)
        positive = score if hasattr(self.meta_, "predict_proba") else expit(score)
        return np.column_stack([1-positive, positive])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.config["threshold"]).astype(int)
