"""Explicit new component names; historical estimator/sampler names stay unchanged."""
from __future__ import annotations

from importlib import import_module

from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE, RandomOverSampler
from sklearn.base import BaseEstimator

from scripts.logitboost import LogitBoostClassifier
from scripts.sampler_reimplementations import LoRASReimplementation, ProWRASReimplementation

OPTIONAL_PINS = {"lightgbm": "4.7.0", "catboost": "1.2.10"}
NEW_MODELS = ("LogitBoost_true", "LightGBM", "CatBoost")
SAMPLERS = ("ROS", "SMOTE", "ADASYN", "Borderline-SMOTE", "ProWRAS_reimplementation",
            "LoRAS_reimplementation", "MWMOTE_reference", "RWOS_reference")


def sampler_provenance(name):
    if name not in SAMPLERS:
        raise ValueError(f"Unknown component sampler: {name}")
    if name.endswith("_reimplementation"):
        return "re-implementation, not reference code"
    if name.endswith("_reference"):
        if name == "MWMOTE_reference":
            return "smote-variants 1.0.1 with project memory-bounded step re-implementations; not unmodified reference code"
        return "smote-variants 1.0.1 package implementation"
    return "imbalanced-learn package implementation"


class ReferenceSampler(BaseEstimator):
    """Expose the pinned smote-variants sample() interface as fit_resample()."""

    implementation_label = "smote-variants package implementation; not project re-implementation"

    def __init__(self, name, random_state=42):
        self.name = name
        self.random_state = random_state

    def fit_resample(self, X, y):
        import numpy as np
        from sklearn.utils.validation import check_X_y

        X, y = check_X_y(X, y, dtype=float, copy=True)
        labels, counts = np.unique(y, return_counts=True)
        if len(labels) != 2:
            raise ValueError("Exactly two target classes are required")
        if counts[0] == counts[1]:
            return X, y
        names = {"MWMOTE_reference": "MWMOTE", "RWOS_reference": "RWO_sampling"}
        if self.name not in names:
            raise ValueError(f"Unknown reference sampler: {self.name}")
        module = import_module("smote_variants")
        if self.name == "MWMOTE_reference":
            from scripts.bounded_mwmote import MemoryBoundedMWMOTE
            sampler = MemoryBoundedMWMOTE(random_state=self.random_state)
        else:
            sampler = getattr(module, names[self.name])(random_state=self.random_state)
        return sampler.sample(X, y)


def make_component_sampler(name, random_state=42):
    factories = {"ROS": RandomOverSampler, "SMOTE": SMOTE, "ADASYN": ADASYN,
                 "Borderline-SMOTE": BorderlineSMOTE,
                 "ProWRAS_reimplementation": ProWRASReimplementation,
                 "LoRAS_reimplementation": LoRASReimplementation}
    if name in factories:
        return factories[name](random_state=random_state)
    if name in ("MWMOTE_reference", "RWOS_reference"):
        return ReferenceSampler(name, random_state=random_state)
    raise ValueError(f"Unknown component sampler: {name}")


def make_component_model(name, overrides=None):
    settings = dict(overrides or {})
    if name == "LogitBoost_true":
        return LogitBoostClassifier(**settings)
    if name == "LightGBM":
        defaults = {"n_estimators": 100, "learning_rate": 0.05, "num_leaves": 15,
                    "random_state": 42, "n_jobs": 1, "verbosity": -1,
                    "deterministic": True, "force_col_wise": True}
        package, class_name = "lightgbm", "LGBMClassifier"
    elif name == "CatBoost":
        defaults = {"iterations": 100, "depth": 5, "learning_rate": 0.05,
                    "random_seed": 42, "thread_count": 1, "verbose": False,
                    "allow_writing_files": False, "task_type": "CPU"}
        package, class_name = "catboost", "CatBoostClassifier"
    else:
        raise ValueError(f"Unknown component model: {name}")
    defaults.update(settings)
    try:
        model_class = getattr(import_module(package), class_name)
    except ImportError as error:
        raise ImportError(f"Install the pinned optional dependency: {package}=={OPTIONAL_PINS[package]}") from error
    return model_class(**defaults)
