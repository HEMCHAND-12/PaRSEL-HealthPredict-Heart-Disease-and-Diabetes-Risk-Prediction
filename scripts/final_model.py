"""Train the selected final PaRSEL variant and evaluate it once on held-out data."""

from __future__ import annotations

import json
import platform
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import brier_score_loss, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from scripts.hard_timeout import failure_reason, run_with_hard_timeout
from scripts.proposed_model import (
    _append_extension,
    _default_record,
    _delong_pvalue,
    _mcnemar_pvalue,
    extension_completed_run_keys,
)
from scripts.run_experiments import (
    CATEGORICAL,
    FEATURES,
    PAPER_PATHS,
    RESULTS,
    SEED,
    TARGET,
    TrainWinsorizer,
    make_model,
    make_sampler,
    metrics,
    model_scores,
    preprocessor,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "final_model.joblib"
CARD_PATH = ROOT / "models" / "final_model_card.json"
PREDICTIONS_PATH = RESULTS / "final_model_test_predictions.csv"
BASE_MODELS = ("PAC", "Ridge", "SGD", "XGBoost")
META_NAME = "GradientBoostingClassifier(loss='log_loss', n_estimators=100, random_state=42)"
MAX_F1 = "max_f1"
SCREENING = "recall_at_least_0.90"


def _input_frame(X: pd.DataFrame | np.ndarray, features: list[str]) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        missing = set(features).difference(X.columns)
        if missing:
            raise ValueError(f"Missing model inputs: {sorted(missing)}")
        return X.loc[:, features].copy()
    array = np.asarray(X)
    if array.ndim != 2 or array.shape[1] != len(features):
        raise ValueError(f"Expected an input matrix with {len(features)} columns")
    return pd.DataFrame(array, columns=features)


class FinalPaRSEL(ClassifierMixin, BaseEstimator):
    """SMOTE PaRSEL stack with fold-local preprocessing and an E5 meta learner."""

    def __init__(self, random_state: int = SEED):
        self.random_state = random_state

    def _transform_pair(
        self, fit_X: pd.DataFrame, eval_X: pd.DataFrame, fit_y: pd.Series | None = None
    ):
        winsor = TrainWinsorizer().fit(fit_X)
        scaled = preprocessor(scale=True)
        unscaled = preprocessor(scale=False)
        x_fit = scaled.fit_transform(winsor.transform(fit_X), fit_y)
        x_eval = scaled.transform(winsor.transform(eval_X))
        x_fit_xgb = unscaled.fit_transform(winsor.transform(fit_X), fit_y)
        x_eval_xgb = unscaled.transform(winsor.transform(eval_X))
        return winsor, scaled, unscaled, x_fit, x_eval, x_fit_xgb, x_eval_xgb

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray):
        X = _input_frame(X, FEATURES)
        y = pd.Series(np.asarray(y, dtype=int), index=X.index, name=TARGET)
        self.classes_ = np.array([0, 1])
        self.feature_names_in_ = np.asarray(FEATURES, dtype=object)
        self.n_features_in_ = len(FEATURES)
        oof = np.zeros((len(X), len(BASE_MODELS)), dtype=float)
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        for fit_idx, valid_idx in splitter.split(X, y):
            fit_X, valid_X = X.iloc[fit_idx], X.iloc[valid_idx]
            fit_y = y.iloc[fit_idx]
            _, _, _, x_fit, x_valid, x_fit_xgb, x_valid_xgb = self._transform_pair(
                fit_X, valid_X, fit_y
            )
            x_balanced, y_balanced = make_sampler("SMOTE").fit_resample(x_fit, fit_y)
            x_balanced_xgb, y_balanced_xgb = make_sampler("SMOTE").fit_resample(x_fit_xgb, fit_y)
            for col, name in enumerate(BASE_MODELS):
                model = make_model(name)
                if name == "XGBoost":
                    model.fit(x_balanced_xgb, y_balanced_xgb)
                    oof[valid_idx, col] = model_scores(model, x_valid_xgb)
                else:
                    model.fit(x_balanced, y_balanced)
                    oof[valid_idx, col] = model_scores(model, x_valid)

        self.meta_model_ = GradientBoostingClassifier(
            loss="log_loss", n_estimators=100, random_state=self.random_state
        ).fit(oof, y)

        (
            self.winsorizer_,
            self.scaled_preprocessor_,
            self.unscaled_preprocessor_,
            x_all,
            _,
            x_all_xgb,
            _,
        ) = self._transform_pair(X, X.iloc[:1], y)
        x_balanced, y_balanced = make_sampler("SMOTE").fit_resample(x_all, y)
        x_balanced_xgb, y_balanced_xgb = make_sampler("SMOTE").fit_resample(x_all_xgb, y)
        self.base_models_ = {}
        for name in BASE_MODELS:
            model = make_model(name)
            if name == "XGBoost":
                model.fit(x_balanced_xgb, y_balanced_xgb)
            else:
                model.fit(x_balanced, y_balanced)
            self.base_models_[name] = model
        self.input_categories_ = {
            name: sorted(X[name].dropna().astype(str).unique().tolist()) for name in CATEGORICAL
        }
        self.input_ranges_ = {
            name: [float(X[name].min()), float(X[name].max())]
            for name in ("age", "bmi", "HbA1c_level", "blood_glucose_level")
        }
        self.class_counts_ = {str(int(k)): int(v) for k, v in y.value_counts().sort_index().items()}
        self.thresholds_ = {}
        self.calibrator_ = None
        return self

    def _meta_features(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        frame = _input_frame(X, FEATURES)
        clean = self.winsorizer_.transform(frame)
        x_scaled = self.scaled_preprocessor_.transform(clean)
        x_unscaled = self.unscaled_preprocessor_.transform(clean)
        return np.column_stack(
            [
                model_scores(self.base_models_[name], x_unscaled if name == "XGBoost" else x_scaled)
                for name in BASE_MODELS
            ]
        )

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.meta_model_.predict_proba(self._meta_features(X))

    def predict(self, X: pd.DataFrame | np.ndarray, threshold_name: str = MAX_F1) -> np.ndarray:
        if threshold_name not in self.thresholds_:
            raise ValueError(f"Unknown or unfrozen threshold: {threshold_name}")
        return (self.predict_proba(X)[:, 1] >= self.thresholds_[threshold_name]).astype(int)


def select_thresholds(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    if not len(thresholds):
        raise ValueError("Validation data did not produce any decision thresholds")
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    max_f1 = float(thresholds[int(np.nanargmax(f1))])
    valid = np.flatnonzero(recall[:-1] >= 0.90)
    screening = float(thresholds[valid[-1]]) if len(valid) else 0.0
    return {MAX_F1: max_f1, SCREENING: screening}


def _validation_partition(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = pd.factorize(pd.MultiIndex.from_frame(train[FEATURES]))[0]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fit_idx, validation_idx = next(splitter.split(train[FEATURES], train[TARGET], groups))
    return train.iloc[fit_idx].reset_index(drop=True), train.iloc[validation_idx].reset_index(
        drop=True
    )


def _versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "imbalanced-learn",
        "xgboost",
        "joblib",
    ):
        versions[package] = metadata.version(package)
    return versions


def train_evaluate_save() -> dict[str, Any]:
    """Train validation and final stacks; write one model/card and append test rows."""
    keys = {f"FINAL:test:{point}:SMOTE:LogitBoost_style" for point in (MAX_F1, SCREENING)}
    if keys.intersection(extension_completed_run_keys()):
        raise RuntimeError(
            "Final-model run key already exists; refusing a duplicate test evaluation"
        )

    train = pd.read_csv(PAPER_PATHS["train"])
    test = pd.read_csv(PAPER_PATHS["test"])
    fit_train, validation = _validation_partition(train)

    started = time.perf_counter()
    validation_model = Pipeline([("parsel", FinalPaRSEL(random_state=SEED))])
    validation_model.fit(fit_train[FEATURES], fit_train[TARGET])
    validation_scores = validation_model.predict_proba(validation[FEATURES])[:, 1]
    thresholds = select_thresholds(validation[TARGET].to_numpy(), validation_scores)

    final_model = Pipeline([("parsel", FinalPaRSEL(random_state=SEED))])
    final_model.fit(train[FEATURES], train[TARGET])
    final_model.named_steps["parsel"].thresholds_ = thresholds
    train_seconds = time.perf_counter() - started

    prediction_started = time.perf_counter()
    test_scores = final_model.predict_proba(test[FEATURES])[:, 1]
    predict_seconds = time.perf_counter() - prediction_started
    test_y = test[TARGET].to_numpy(dtype=int)

    baseline_row = (
        pd.read_csv(RESULTS / "all_runs.csv")
        .query("run_key == 'phase1:paper_faithful:ROS:none:PaRSEL:42'")
        .iloc[-1]
    )
    baseline_curve = pd.read_csv(RESULTS / f"curve_{baseline_row.run_id}.csv")
    baseline_predictions = baseline_curve.prediction.to_numpy(dtype=int)
    baseline_scores = baseline_curve.score.to_numpy(dtype=float)

    result_rows = []
    for point in (MAX_F1, SCREENING):
        threshold = thresholds[point]
        predicted = (test_scores >= threshold).astype(int)
        run_key = f"FINAL:test:{point}:SMOTE:LogitBoost_style"
        record = _default_record(
            "FINAL",
            run_key,
            record_type="test_evaluation",
            model="PaRSEL",
            model_variant="SMOTE_LogitBoost_style",
            sampler="SMOTE",
            threshold=threshold,
        )
        record.update(
            metrics(pd.Series(test_y), predicted, test_scores, train_seconds, predict_seconds)
        )
        record["brier_score"] = float(brier_score_loss(test_y, test_scores))
        record["mcnemar_p"] = _mcnemar_pvalue(test_y, baseline_predictions, predicted)
        record["delong_p"] = _delong_pvalue(test_y, baseline_scores, test_scores)
        _append_extension(record)
        result_rows.append(record)

    model_step = final_model.named_steps["parsel"]
    model_step.validation_method_ = {
        "split": "first StratifiedGroupKFold(5), grouped on identical predictor tuples",
        "seed": SEED,
        "fit_rows": len(fit_train),
        "validation_rows": len(validation),
        "threshold_selection": "max F1; highest threshold with validation recall >= 0.90",
        "validation_class_counts": {
            str(int(k)): int(v) for k, v in validation[TARGET].value_counts().sort_index().items()
        },
    }
    card = {
        "model_name": "PaRSEL SMOTE + LogitBoost-style meta learner",
        "selection": "Highest mean F1 among saved E1/E4/E5 CV candidates; see the training-CV rows in results/extension_results.csv.",
        "sampler": "SMOTE(random_state=42, k_neighbors=5) within each OOF training fold and final fit",
        "base_models": list(BASE_MODELS),
        "meta_model": META_NAME,
        "calibrator": None,
        "thresholds": thresholds,
        "default_threshold": MAX_F1,
        "screening_threshold": SCREENING,
        "threshold_validation": model_step.validation_method_,
        "features": FEATURES,
        "categorical_inputs": model_step.input_categories_,
        "training_input_ranges": model_step.input_ranges_,
        "training_rows": len(train),
        "training_class_counts": model_step.class_counts_,
        "fixed_seeds": {
            "split": SEED,
            "oof": SEED,
            "sampler": SEED,
            "base_estimators": SEED,
            "meta_estimator": SEED,
        },
        "versions": _versions(),
        "training_fit_seconds_including_validation_fit": train_seconds,
        "test_rows": len(test),
        "warning": "The positive-class score is uncalibrated; this artifact is for educational use only.",
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    CARD_PATH.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

    prediction_frame = test[FEATURES].copy()
    prediction_frame["diabetes"] = test_y
    prediction_frame["risk_probability"] = test_scores
    prediction_frame.to_csv(PREDICTIONS_PATH, index=False)
    return {"thresholds": thresholds, "rows": result_rows, "model_card": card}


def main() -> None:
    try:
        outcome = run_with_hard_timeout(train_evaluate_save, timeout_seconds=600)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "thresholds": outcome["thresholds"],
                    "model_card": outcome["model_card"],
                },
                indent=2,
            )
        )
    except Exception as error:
        print(f"FINAL model failed: {failure_reason(error)}")
        raise


if __name__ == "__main__":
    main()
