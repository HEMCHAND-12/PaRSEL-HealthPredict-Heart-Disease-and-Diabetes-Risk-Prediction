"""Binary Friedman/Hastie/Tibshirani LogitBoost, weighted least squares.

This is a project implementation of the actual Newton/IRLS algorithm, distinct
from the historical GradientBoostingClassifier LogitBoost-style surrogate.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data


class LogitBoostClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, *, n_estimators=50, learning_rate=1.0, max_depth=1,
                 max_response=4.0, weight_floor=1e-12, random_state=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.max_response = max_response
        self.weight_floor = weight_floor
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        if not isinstance(self.n_estimators, (int, np.integer)) or self.n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not np.isfinite(self.max_response) or self.max_response <= 0:
            raise ValueError("max_response must be finite and positive")
        if not np.isfinite(self.weight_floor) or not 0 < self.weight_floor < 0.25:
            raise ValueError("weight_floor must be between zero and 0.25")
        X, y = validate_data(self, X, y, dtype=float)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("LogitBoostClassifier supports exactly two classes")
        external = np.ones(len(y)) if sample_weight is None else np.array(sample_weight, dtype=float, copy=True)
        if external.shape != (len(y),) or not np.all(np.isfinite(external)) or np.any(external < 0) or not external.sum() > 0:
            raise ValueError("sample_weight must be finite, nonnegative, with positive total")
        external = external / external.sum()
        rng = check_random_state(self.random_state)
        F = np.zeros(len(y))
        self.estimators_ = []
        self.train_loss_ = []
        for _ in range(self.n_estimators):
            p = expit(2 * F)
            curvature = np.maximum(p * (1 - p), self.weight_floor)
            z = np.clip((encoded - p) / curvature, -self.max_response, self.max_response)
            estimator = DecisionTreeRegressor(max_depth=self.max_depth, random_state=rng.randint(2**31 - 1))
            estimator.fit(X, z, sample_weight=external * curvature)
            F += 0.5 * self.learning_rate * estimator.predict(X)
            self.estimators_.append(estimator)
            # Stable logistic loss in terms of the full log-odds 2F.
            self.train_loss_.append(float(external @ (np.logaddexp(0, 2 * F) - encoded * 2 * F)))
        return self

    def decision_function(self, X):
        check_is_fitted(self, "estimators_")
        X = validate_data(self, X, reset=False, dtype=float)
        return self.learning_rate * sum(estimator.predict(X) for estimator in self.estimators_)

    def predict_proba(self, X):
        positive = expit(self.decision_function(X))
        return np.column_stack([1 - positive, positive])

    def predict(self, X):
        check_is_fitted(self, "estimators_")
        return self.classes_[(self.decision_function(X) >= 0).astype(int)]
