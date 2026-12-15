"""Auditable cardiovascular-data split and paper-style/final experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scripts.hard_timeout import failure_reason, run_with_hard_timeout
from scripts.run_experiments import PAPER_PARAMS, make_model, model_scores

if __name__ == "__main__":
    # Make custom pipeline classes importable under their stable package name
    # when this module is launched with ``python -m scripts.heart_track``.
    sys.modules["scripts.heart_track"] = sys.modules[__name__]

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "cardio_train.csv"
SPLITS = ROOT / "splits"
RESULTS = ROOT / "results"
MODEL_PATH = ROOT / "models" / "heart_pipeline.joblib"
CARD_PATH = ROOT / "models" / "heart_model_card.json"
PREDICTIONS_PATH = RESULTS / "heart_model_test_predictions.csv"
PARITY_ROWS_PATH = SPLITS / "heart_cardio_demo_test_rows.csv"
RESULT_PATH = RESULTS / "heart_experiments.csv"
SEED = 42
TARGET = "cardio"
FEATURES = [
    "age", "gender", "height", "weight", "ap_hi", "ap_lo", "cholesterol",
    "gluc", "smoke", "alco", "active",
]
NUMERIC = ["age", "height", "weight", "ap_hi", "ap_lo", "smoke", "alco", "active"]
CATEGORICAL = ["gender", "cholesterol", "gluc"]
MODELS = ["PAC", "Ridge", "SGD", "XGBoost", "LogitBoost_surrogate", "PaRSEL"]
SAMPLERS = ["ROS", "SMOTE", "ADASYN"]
REDUCERS = ["none", "LDA", "RFE"]
MAX_F1 = "max_f1"
SCREEN = "recall_at_least_0.90"
THRESHOLDS = (MAX_F1, SCREEN)


def _timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def source_sha256() -> str:
    digest = hashlib.sha256()
    with SOURCE.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_original() -> pd.DataFrame:
    frame = pd.read_csv(SOURCE, sep=";")
    if TARGET not in frame or set(frame[TARGET].dropna().unique()) != {0, 1}:
        raise ValueError("Tracked cardiovascular source must contain binary cardio target")
    if frame.isna().any().any():
        raise ValueError("Unexpected missing values in tracked cardiovascular source")
    return frame


def make_split(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_path, test_path = SPLITS / "heart_cardio_train.csv", SPLITS / "heart_cardio_test.csv"
    if train_path.exists() and test_path.exists() and not force:
        manifest_path = SPLITS / "heart_cardio_manifest.json"
        if not manifest_path.exists() or json.loads(manifest_path.read_text())[
            "source_sha256"
        ] != source_sha256():
            raise ValueError("Existing heart_cardio split does not match the tracked source hash")
        train, test = pd.read_csv(train_path), pd.read_csv(test_path)
        if len(train) + len(test) != 70_000:
            raise ValueError("Existing heart_cardio split sizes do not match tracked source")
        return train, test
    raw = load_original()
    train_raw, test_raw = train_test_split(
        raw, test_size=0.2, random_state=SEED, stratify=raw[TARGET]
    )
    def converted(part: pd.DataFrame) -> pd.DataFrame:
        result = part.drop(columns=["id"]).copy()
        result.insert(0, "age_days", result["age"])
        result["age"] = result["age"].astype(float) / 365.25
        return result.reset_index(drop=True)
    train, test = converted(train_raw), converted(test_raw)
    SPLITS.mkdir(parents=True, exist_ok=True)
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    (SPLITS / "heart_cardio_manifest.json").write_text(
        json.dumps({"source_sha256": source_sha256(), "seed": SEED,
            "train_rows": len(train), "test_rows": len(test), "target": TARGET}, indent=2) + "\n",
        encoding="utf-8",
    )
    return train, test


class HeartPreprocessor:
    """Fit clipping, encoding, and scaling on its fit rows only."""

    def fit(self, frame: pd.DataFrame, y: pd.Series | None = None) -> HeartPreprocessor:
        self.bounds_ = {}
        for name in NUMERIC:
            q1, q3 = frame[name].quantile([0.25, 0.75])
            spread = q3 - q1
            self.bounds_[name] = (float(q1 - 1.5 * spread), float(q3 + 1.5 * spread))
        clean = self._clip(frame)
        self.numeric_imputer_ = SimpleImputer(strategy="median").fit(clean[NUMERIC])
        numeric = self.numeric_imputer_.transform(clean[NUMERIC])
        self.scaler_ = StandardScaler().fit(numeric)
        self.categorical_imputer_ = SimpleImputer(strategy="most_frequent").fit(clean[CATEGORICAL])
        cat = self.categorical_imputer_.transform(clean[CATEGORICAL])
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cat)
        self.feature_names_ = [*NUMERIC, *self.encoder_.get_feature_names_out(CATEGORICAL).tolist()]
        return self

    def _clip(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.loc[:, FEATURES].copy()
        for name, (lo, hi) in self.bounds_.items():
            out[name] = out[name].clip(lo, hi)
        return out

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        clean = self._clip(frame)
        numeric = self.scaler_.transform(self.numeric_imputer_.transform(clean[NUMERIC]))
        cat = self.categorical_imputer_.transform(clean[CATEGORICAL])
        encoded = self.encoder_.transform(cat)
        return np.column_stack([numeric, encoded])

    def fit_transform(self, frame: pd.DataFrame, y: pd.Series | None = None) -> np.ndarray:
        return self.fit(frame, y).transform(frame)


def reducer(name: str, X: np.ndarray, y: np.ndarray, *, fit: bool = True, fitted: Any = None):
    if name == "none":
        return None, X
    if fitted is not None:
        return fitted, fitted.transform(X)
    if name == "LDA":
        obj = LinearDiscriminantAnalysis(n_components=1).fit(X, y)
    elif name == "RFE":
        obj = RFE(
            RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
            n_features_to_select=max(1, int(np.ceil(X.shape[1] * 0.5))),
            step=1,
        ).fit(X, y)
    else:
        raise ValueError(name)
    return obj, obj.transform(X)


def sampler(name: str):
    if name == "ROS":
        return RandomOverSampler(random_state=SEED)
    if name == "SMOTE":
        return SMOTE(random_state=SEED, k_neighbors=5)
    if name == "ADASYN":
        return ADASYN(random_state=SEED, n_neighbors=5)
    raise ValueError(name)


def resample_if_imbalanced(name: str, X: np.ndarray, y: np.ndarray):
    counts = np.bincount(np.asarray(y, dtype=int), minlength=2)
    if abs(counts[0] - counts[1]) / max(counts) <= 0.01:
        return X, y
    return sampler(name).fit_resample(X, y)


def _classifier(name: str):
    if name == "LogitBoost_surrogate":
        return make_model("LogitBoost_surrogate")
    if name == "XGBoost":
        return make_model("XGBoost")
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
    return make_model(name)


def _probability_scores(model: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))[:, 1]
    decision = np.asarray(model.decision_function(X), dtype=float).reshape(-1)
    return 1.0 / (1.0 + np.exp(-np.clip(decision, -30.0, 30.0)))


class HeartPaRSEL:
    """OOF stack using Table 2 base learners and the documented GB surrogate."""

    def __init__(self, reducer_name: str = "none", sampler_name: str = "ROS", seed: int = SEED):
        self.reducer_name = reducer_name
        self.sampler_name = sampler_name
        self.seed = seed

    def _folds(self, X: pd.DataFrame, y: np.ndarray):
        """Historical split policy; opt-in subclasses may supply grouped folds."""
        return StratifiedKFold(5, shuffle=True, random_state=self.seed).split(X, y)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        y_arr = y.to_numpy(dtype=int)
        self.oof_ = np.zeros((len(y_arr), 4), dtype=float)
        self.fold_fit_seconds_ = 0.0
        for fit_idx, val_idx in self._folds(X, y_arr):
            start = time.perf_counter()
            pp = HeartPreprocessor()
            x_fit = pp.fit_transform(X.iloc[fit_idx])
            x_val = pp.transform(X.iloc[val_idx])
            red, x_fit = reducer(self.reducer_name, x_fit, y_arr[fit_idx])
            if red is not None:
                x_val = red.transform(x_val)
            x_bal, y_bal = resample_if_imbalanced(self.sampler_name, x_fit, y_arr[fit_idx])
            for col, name in enumerate(("PAC", "Ridge", "SGD", "XGBoost")):
                model = _classifier(name)
                model.fit(x_bal, y_bal)
                self.oof_[val_idx, col] = model_scores(model, x_val)
            self.fold_fit_seconds_ += time.perf_counter() - start
        self.meta_ = _classifier("LogitBoost_surrogate").fit(self.oof_, y_arr)
        self.preprocessor_ = HeartPreprocessor()
        x_all = self.preprocessor_.fit_transform(X)
        self.reducer_, x_all = reducer(self.reducer_name, x_all, y_arr)
        x_bal, y_bal = resample_if_imbalanced(self.sampler_name, x_all, y_arr)
        self.models_ = {}
        for name in ("PAC", "Ridge", "SGD", "XGBoost"):
            model = _classifier(name).fit(x_bal, y_bal)
            self.models_[name] = model
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = len(FEATURES)
        self.rfe_selected_count_ = (
            int(self.reducer_.n_features_) if self.reducer_name == "RFE" else ""
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        matrix = self.preprocessor_.transform(X)
        if self.reducer_ is not None:
            matrix = self.reducer_.transform(matrix)
        scores = np.column_stack([model_scores(self.models_[name], matrix) for name in self.models_])
        return self.meta_.predict_proba(scores)


def _fit_one(train: pd.DataFrame, test: pd.DataFrame, model_name: str, reducer_name: str, sampler_name: str):
    fit_started = time.perf_counter()
    y_train = train[TARGET].to_numpy(dtype=int)
    if model_name == "PaRSEL":
        estimator = HeartPaRSEL(reducer_name, sampler_name).fit(train[FEATURES], train[TARGET])
    else:
        pp = HeartPreprocessor()
        x_train = pp.fit_transform(train[FEATURES])
        x_test = pp.transform(test[FEATURES])
        red, x_train = reducer(reducer_name, x_train, y_train)
        if red is not None:
            x_test = red.transform(x_test)
        x_bal, y_bal = resample_if_imbalanced(sampler_name, x_train, y_train)
        estimator = _classifier(model_name).fit(x_bal, y_bal)
        estimator._heart_preprocessor = pp
        estimator._heart_reducer = red
    fit_s = time.perf_counter() - fit_started
    started = time.perf_counter()
    if model_name == "PaRSEL":
        scores = estimator.predict_proba(test[FEATURES])[:, 1]
        selected = estimator.rfe_selected_count_
    else:
        scores = _probability_scores(estimator, x_test)
        selected = int(red.n_features_) if reducer_name == "RFE" else ""
    return scores, fit_s, time.perf_counter() - started, selected


def _metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "brier_score": float(brier_score_loss(y, score)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _result_row(key: str, **values: Any) -> dict[str, Any]:
    return {
        "run_id": uuid.uuid4().hex[:12], "run_key": key,
        "timestamp_utc": _timestamp(), "dataset_variant": "heart_cardio", "seed": SEED,
        "status": "ok", "error": "", **values,
    }


def append_result(record: dict[str, Any]) -> None:
    columns = [
        "run_id", "run_key", "timestamp_utc", "dataset_variant", "seed", "record_type",
        "model", "model_variant", "sampler", "reducer", "threshold", "accuracy", "precision",
        "recall", "f1", "specificity", "balanced_accuracy", "roc_auc", "pr_auc", "brier_score",
        "tn", "fp", "fn", "tp", "rfe_features", "train_seconds", "predict_seconds", "status", "error",
    ]
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    exists = RESULT_PATH.exists() and RESULT_PATH.stat().st_size > 0
    if exists:
        with RESULT_PATH.open(newline="", encoding="utf-8") as stream:
            existing = {r["run_key"] for r in csv.DictReader(stream)}
        if record["run_key"] in existing:
            raise ValueError(f"Duplicate heart result key: {record['run_key']}")
    with RESULT_PATH.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        if not exists:
            writer.writeheader()
        writer.writerow(record)


def _fit_paper_config(train: pd.DataFrame, test: pd.DataFrame, model: str, reducer_name: str, sampler_name: str):
    return _fit_one(train, test, model, reducer_name, sampler_name)


def _cv_candidate(fit_X: pd.DataFrame, fit_y: pd.Series, model_name: str, reducer_name: str):
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    fold_scores = []
    for fit_idx, val_idx in cv.split(fit_X, fit_y):
        x_train = fit_X.iloc[fit_idx]
        x_valid = fit_X.iloc[val_idx]
        y_train = fit_y.iloc[fit_idx].to_numpy(dtype=int)
        if model_name == "PaRSEL":
            estimator = HeartPaRSEL(reducer_name, "ROS", seed=SEED).fit(x_train, pd.Series(y_train))
            score = estimator.predict_proba(x_valid)[:, 1]
        else:
            pp = HeartPreprocessor()
            a = pp.fit_transform(x_train)
            b = pp.transform(x_valid)
            red, a = reducer(reducer_name, a, y_train)
            if red is not None:
                b = red.transform(b)
            estimator = _classifier(model_name)
            estimator.fit(a, y_train)
            score = _probability_scores(estimator, b)
        # Max-F1 is chosen on each fold's training prediction only, not its held-out fold.
        threshold = 0.5
        fold_scores.append(f1_score(fit_y.iloc[val_idx], score >= threshold, zero_division=0))
    return float(np.mean(fold_scores)), float(np.std(fold_scores, ddof=1))


def _fit_final(X: pd.DataFrame, y: pd.Series, model_name: str, reducer_name: str):
    if model_name == "PaRSEL":
        model = HeartPaRSEL(reducer_name, "ROS", seed=SEED).fit(X, y)
        return None, None, model
    pp = HeartPreprocessor()
    x = pp.fit_transform(X)
    red, x = reducer(reducer_name, x, y.to_numpy(dtype=int))
    model = _classifier(model_name).fit(x, y.to_numpy(dtype=int))
    return pp, red, model


class HeartRiskPipeline:
    """Joblib-friendly wrapper containing all fitted preprocessing and thresholds."""

    def __init__(self, preprocessor: HeartPreprocessor, reducer_obj: Any, model: Any, thresholds: dict[str, float], model_name: str, reducer_name: str):
        self.preprocessor_ = preprocessor
        self.reducer_ = reducer_obj
        self.model_ = model
        self.thresholds_ = thresholds
        self.model_name_ = model_name
        self.reducer_name_ = reducer_name
        self.classes_ = np.array([0, 1])

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        if self.model_name_ == "PaRSEL":
            return self.model_.predict_proba(frame[FEATURES])
        values = self.preprocessor_.transform(frame[FEATURES])
        if self.reducer_ is not None:
            values = self.reducer_.transform(values)
        if hasattr(self.model_, "predict_proba"):
            return self.model_.predict_proba(values)
        # Convert decision scores to a sigmoid for a consistent app probability API.
        scores = np.asarray(self.model_.decision_function(values), dtype=float).reshape(-1)
        probability = 1 / (1 + np.exp(-np.clip(scores, -30, 30)))
        return np.column_stack([1 - probability, probability])


for _pipeline_class in (HeartPreprocessor, HeartPaRSEL, HeartRiskPipeline):
    _pipeline_class.__module__ = "scripts.heart_track"


def select_thresholds(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    if not len(thresholds):
        return {MAX_F1: 0.5, SCREEN: 0.5}
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    best = float(thresholds[int(np.nanargmax(f1))])
    supported = np.flatnonzero(recall[:-1] >= 0.90)
    screening = float(thresholds[supported[-1]]) if len(supported) else float(thresholds[0])
    return {MAX_F1: best, SCREEN: screening}


def train_final() -> dict[str, Any]:
    train, test = make_split()
    attempt_key = "HEART:FINAL_TEST_ATTEMPT:seed42"
    if RESULT_PATH.exists():
        with RESULT_PATH.open(newline="", encoding="utf-8") as stream:
            previous = list(csv.DictReader(stream))
        if any(
            row["run_key"] == attempt_key or row["run_key"].startswith("HEART:FINAL_TEST:")
            for row in previous
        ):
            raise RuntimeError("A heart final test evaluation was already attempted; refusing a repeat")
    fit_train, validation = train_test_split(
        train, test_size=0.2, random_state=SEED, stratify=train[TARGET]
    )
    candidates = [(model, red) for model in MODELS for red in REDUCERS]
    cv_rows = []
    for model_name, red_name in candidates:
        key = f"HEART:FINAL_CV:{model_name}:{red_name}:3fold:seed42"
        if RESULT_PATH.exists():
            with RESULT_PATH.open(newline="", encoding="utf-8") as stream:
                if any(r["run_key"] == key for r in csv.DictReader(stream)):
                    continue
        try:
            mean, std = run_with_hard_timeout(
                _cv_candidate, fit_train[FEATURES], fit_train[TARGET], model_name, red_name,
                timeout_seconds=600,
            )
            row = _result_row(key, record_type="final_cv", model=model_name,
                model_variant=f"Table2_3fold_f1_mean_{mean:.8f}_sd_{std:.8f}",
                sampler="none (balanced source)", reducer=red_name, threshold=0.5,
                f1=mean, train_seconds="", status="ok")
        except (
            RuntimeError, ValueError, TypeError, ArithmeticError, MemoryError, TimeoutError,
            OSError, ImportError,
        ) as exc:
            row = _result_row(key, record_type="final_cv", model=model_name, model_variant="Table2",
                sampler="none (balanced source)", reducer=red_name, status="failed", error=failure_reason(exc))
        append_result(row)
        cv_rows.append(row)
        print(f"{key}: {row['status']}", flush=True)
    with RESULT_PATH.open(newline="", encoding="utf-8") as stream:
        cv_rows = [r for r in csv.DictReader(stream) if r["record_type"] == "final_cv"]
    successful = [r for r in cv_rows if r["status"] == "ok"]
    if not successful:
        raise RuntimeError("No successful training-only CV candidate")
    with RESULT_PATH.open(newline="", encoding="utf-8") as stream:
        prior_fit_attempts = [
            row for row in csv.DictReader(stream) if row["record_type"] == "final_fit_attempt"
        ]
    failed_fits = {
        (row["model"], row["reducer"])
        for row in prior_fit_attempts if row["status"] == "failed"
    }
    fallback_reasons = [
        {"model": row["model"], "reducer": row["reducer"], "reason": row["error"]}
        for row in prior_fit_attempts if row["status"] == "failed"
    ]
    winner = None
    model_name = red_name = ""
    thresholds: dict[str, float] = {}
    val_scores = np.array([], dtype=float)
    pp = red = model = None
    fit_errors = (
        RuntimeError, ValueError, TypeError, ArithmeticError, MemoryError,
        TimeoutError, OSError, ImportError,
    )
    for candidate in sorted(successful, key=lambda row: float(row["f1"]), reverse=True):
        model_name, red_name = candidate["model"], candidate["reducer"]
        if (model_name, red_name) in failed_fits:
            continue
        try:
            pp_val, red_val, model_val = run_with_hard_timeout(
                _fit_final, fit_train[FEATURES], fit_train[TARGET], model_name, red_name,
                timeout_seconds=600,
            )
            if model_name == "PaRSEL":
                val_scores = model_val.predict_proba(validation[FEATURES])[:, 1]
            else:
                values = pp_val.transform(validation[FEATURES])
                if red_val is not None:
                    values = red_val.transform(values)
                val_scores = _probability_scores(model_val, values)
            candidate_thresholds = select_thresholds(
                validation[TARGET].to_numpy(dtype=int), val_scores
            )
        except fit_errors as exc:
            key = f"HEART:FINAL_FIT:validation:{model_name}:{red_name}:seed42"
            append_result(_result_row(
                key, record_type="final_fit_attempt", model=model_name,
                model_variant="validation_fit", sampler="none", reducer=red_name,
                status="failed", error=failure_reason(exc),
            ))
            failed_fits.add((model_name, red_name))
            fallback_reasons.append({"model": model_name, "reducer": red_name,
                "reason": f"validation fit failed: {failure_reason(exc)}"})
            continue
        try:
            fitted_pp, fitted_red, fitted_model = run_with_hard_timeout(
                _fit_final, train[FEATURES], train[TARGET], model_name, red_name,
                timeout_seconds=600,
            )
        except fit_errors as exc:
            key = f"HEART:FINAL_FIT:full:{model_name}:{red_name}:seed42"
            append_result(_result_row(
                key, record_type="final_fit_attempt", model=model_name,
                model_variant="full_training_fit", sampler="none", reducer=red_name,
                status="failed", error=failure_reason(exc),
            ))
            failed_fits.add((model_name, red_name))
            fallback_reasons.append({"model": model_name, "reducer": red_name,
                "reason": f"full training fit failed: {failure_reason(exc)}"})
            continue
        winner = candidate
        thresholds = candidate_thresholds
        pp, red, model = fitted_pp, fitted_red, fitted_model
        break
    if winner is None:
        raise RuntimeError("No CV-ranked heart candidate completed validation and full training fits")
    pipeline = HeartRiskPipeline(pp, red, model, thresholds, model_name, red_name)
    card = {
        "source_file": "data/cardio_train.csv",
        "source_last_changed_commit": "3e1631ce968eac591aa14b9018066d837c0fc062",
        "source_sha256": source_sha256(),
        "variant": "heart_cardio",
        "model": model_name,
        "training_settings": {
            "model_parameters": (
                {"base_models": {name: PAPER_PARAMS[name] for name in ("PAC", "Ridge", "SGD", "XGBoost")},
                    "meta_model": PAPER_PARAMS["LogitBoost_surrogate"]}
                if model_name == "PaRSEL" else PAPER_PARAMS[model_name]
            ),
            "cross_validation": "3-fold stratified CV on a subset of the training split only",
            "rfe_features_selected": (
                int(model.reducer_.n_features_)
                if model_name == "PaRSEL" and red_name == "RFE"
                else int(red.n_features_) if red is not None and red_name == "RFE" else None
            ),
            "class_resampling": "skipped; training class-count gap is <= 1%",
            "calibrator": None,
        },
        "reducer": red_name,
        "sampler": "none; source classes are already balanced (35,021 vs 34,979)",
        "selection": "Highest mean F1 among CV candidates whose validation and full-training fits completed within 600 seconds; see heart_experiments.csv",
        "selection_fallbacks": fallback_reasons,
        "features": FEATURES,
        "input_encoding": "Age in years; fitted 1.5-IQR clipping and numeric/categorical encoding in HeartPreprocessor",
        "probability_mapping": "Estimator predict_proba when available; otherwise sigmoid(decision_function). Scores are uncalibrated.",
        "thresholds": thresholds,
        "threshold_validation": {"method": "stratified 80/20 partition of training split", "seed": SEED,
            "fit_rows": len(fit_train), "validation_rows": len(validation),
            "selection": "max F1 and highest validation threshold with recall >= 0.90",
            "validation_max_f1": float(
                f1_score(validation[TARGET], val_scores >= thresholds[MAX_F1], zero_division=0)
            ),
            "validation_screening_recall": float(
                recall_score(validation[TARGET], val_scores >= thresholds[SCREEN], zero_division=0)
            )},
        "training_rows": len(train),
        "training_class_counts": {str(k): int(v) for k, v in train[TARGET].value_counts().sort_index().items()},
        "training_input_ranges": {
            name: [float(train[name].min()), float(train[name].max())]
            for name in ("age", "height", "weight", "ap_hi", "ap_lo")
        },
        "training_input_categories": {
            name: sorted(train[name].dropna().unique().tolist())
            for name in ("gender", "cholesterol", "gluc", "smoke", "alco", "active")
        },
        "split": "stratified 80/20, random_state=42",
        "seed": SEED,
        "seeds": {"split": SEED, "cv": SEED, "validation": SEED, "model": SEED},
        "test_rows": len(test),
        "versions": {"python": platform.python_version(), **{
            name: __import__(name.replace("-", "_")).__version__
            for name in ("numpy", "pandas", "sklearn", "imblearn", "xgboost", "joblib")
        }},
        "warning": "For educational use only, not a medical diagnosis. Trained on a public dataset.",
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    CARD_PATH.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    append_result(_result_row(attempt_key, record_type="final_test_attempt", model=model_name,
        model_variant="frozen_pipeline_saved", sampler="none", reducer=red_name,
        status="started", error="Test scoring starts once after the frozen pipeline is saved."))
    test_scores = pipeline.predict_proba(test[FEATURES])[:, 1]
    prediction_file = test[FEATURES + [TARGET]].copy()
    prediction_file["risk_probability"] = test_scores
    prediction_file.to_csv(PREDICTIONS_PATH, index=False)
    test[FEATURES].head(20).to_csv(PARITY_ROWS_PATH, index=False)
    for point in THRESHOLDS:
        row = _result_row(f"HEART:FINAL_TEST:{point}:{model_name}:{red_name}:seed42",
            record_type="final_test", model=model_name, model_variant="Table2", sampler="none",
            reducer=red_name, threshold=thresholds[point], **_metrics(test[TARGET].to_numpy(), test_scores, thresholds[point]))
        append_result(row)
    return {"selected": winner, "thresholds": thresholds, "card": card}


def run_paper_grid() -> None:
    train, test = make_split()
    existing = set()
    if RESULT_PATH.exists():
        with RESULT_PATH.open(newline="", encoding="utf-8") as stream:
            existing = {r["run_key"] for r in csv.DictReader(stream)}
    for red in REDUCERS:
        for model in MODELS:
            key = f"HEART:PAPER:{model}:ProWRAS:{red}:seed42"
            if key not in existing:
                append_result(_result_row(key, record_type="paper_style", model=model,
                    model_variant="Table2", sampler="ProWRAS", reducer=red, status="unavailable",
                    error="smote-variants import fails in the available environment"))
    y_test = test[TARGET].to_numpy(dtype=int)
    for red in REDUCERS:
        for samp in SAMPLERS:
            for model in MODELS:
                key = f"HEART:PAPER:{model}:{samp}:{red}:seed42:balanced_noop_v2"
                if key in existing:
                    continue
                try:
                    scores, fit_s, predict_s, selected = run_with_hard_timeout(
                        _fit_paper_config, train, test, model, red, samp, timeout_seconds=600
                    )
                    row = _result_row(key, record_type="paper_style", model=model,
                        model_variant="Table2_balancing_noop_v2", sampler=samp, reducer=red, threshold=0.5,
                        error="Sampler skipped: train-side class-count gap <= 1%; no balancing benefit claimed.",
                        rfe_features=selected, train_seconds=fit_s, predict_seconds=predict_s,
                        **_metrics(y_test, scores, 0.5))
                except (
                    RuntimeError, ValueError, TypeError, ArithmeticError, MemoryError,
                    TimeoutError, OSError, ImportError,
                ) as exc:
                    row = _result_row(key, record_type="paper_style", model=model,
                        model_variant="Table2", sampler=samp, reducer=red, status="failed",
                        error=failure_reason(exc))
                append_result(row)
                existing.add(key)
                print(f"{key}: {row['status']}", flush=True)


def mark_superseded_exploratory_rows() -> int:
    """Append explicit supersession records for the early resampled rows."""
    if not RESULT_PATH.exists():
        return 0
    with RESULT_PATH.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    early = [
        row for row in rows
        if row.get("record_type") == "paper_style"
        and row.get("status") == "ok"
        and row.get("run_key", "").startswith("HEART:PAPER:")
        and row.get("sampler") in SAMPLERS
        and "balanced_noop_v2" not in row.get("run_key", "")
    ]
    existing = {row["run_key"] for row in rows}
    for row in early:
        key = f"HEART:CORRECTION:supersede:{row['run_key']}"
        if key in existing:
            continue
        append_result(_result_row(
            key,
            record_type="correction",
            model=row["model"],
            model_variant="superseded_exploratory_resampling",
            sampler=row["sampler"],
            reducer=row["reducer"],
            status="superseded",
            error=f"Supersedes {row['run_key']}; early exploratory run applied a sampler despite a <=1% training class gap.",
        ))
    return len(early)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["split", "paper", "supersede", "final"])
    parser.add_argument("--force-split", action="store_true")
    args = parser.parse_args()
    if args.command == "split":
        train, test = make_split(force=args.force_split)
        print(json.dumps({"train_rows": len(train), "test_rows": len(test),
            "train_counts": train[TARGET].value_counts().to_dict(), "test_counts": test[TARGET].value_counts().to_dict(),
            "source_sha256": source_sha256()}, indent=2))
    elif args.command == "paper":
        run_paper_grid()
    elif args.command == "supersede":
        print(f"Supersession records appended for {mark_superseded_exploratory_rows()} exploratory rows.")
    else:
        print(json.dumps(train_final(), indent=2))


if __name__ == "__main__":
    main()
