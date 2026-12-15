"""Isolated, explicitly leaky paper-protocol replication experiments.

Nothing in this module is used by the leakage-safe final-model path.  The
``paper_reduce_first`` and ``paper_random_reduce_first`` variants intentionally
fit preprocessing/reducers on the complete dataset before the held-out split.
All model fits are bounded by a killable 600-second child process and this
parent process is the sole writer for the append-only result ledger.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
from sklearn.decomposition import FactorAnalysis
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from scripts.hard_timeout import failure_reason, run_with_hard_timeout
from scripts.heart_track import (
    FEATURES as HEART_FEATURES,
)
from scripts.heart_track import (
    TARGET as HEART_TARGET,
)
from scripts.heart_track import (
    HeartPreprocessor,
)
from scripts.run_experiments import (
    FEATURES as DIABETES_FEATURES,
)
from scripts.run_experiments import (
    TARGET as DIABETES_TARGET,
)
from scripts.run_experiments import (
    TrainWinsorizer,
    make_model,
    model_scores,
    preprocessor,
)

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "paper_protocol_replication.csv"
TIMEOUT_SECONDS = 600
ATTEMPTS = ROOT / "results" / "paper_protocol_attempts"
MODELS = ["PaRSEL", "PAC", "Ridge", "SGD", "XGBoost", "LogitBoost_surrogate"]
SAMPLERS = ["SMOTE", "ROS", "ADASYN"]
REDUCERS = ["none", "RFE", "LDA", "FA"]
FIELDS = [
    "run_id", "run_key", "timestamp_utc", "track", "dataset_variant",
    "split_protocol", "reducer_scope", "seed", "sampler", "reducer", "model",
    "train_rows", "test_rows", "test_predictor_overlap_rows", "cleaned_rows",
    "encoded_feature_count", "reduced_feature_count", "accuracy", "precision",
    "recall", "f1_binary", "f1_weighted", "roc_auc", "tn", "fp", "fn", "tp",
    "status", "error", "fit_seconds",
]


def _time() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def load_diabetes() -> tuple[pd.DataFrame, list[str], str]:
    frame = pd.read_csv(ROOT / "data" / "diabetes_prediction_dataset.csv")
    return frame, DIABETES_FEATURES, DIABETES_TARGET


def load_heart(clean: bool = False) -> tuple[pd.DataFrame, list[str], str]:
    frame = pd.read_csv(ROOT / "data" / "cardio_train.csv", sep=";").drop(columns=["id"])
    frame["age"] = frame["age"].astype(float) / 365.25
    if clean:
        # Duplicate predictor/label records are duplicates even when source IDs differ.
        frame = frame.drop_duplicates(subset=[*HEART_FEATURES, HEART_TARGET], keep="first")
        plausible = (
            frame.height.between(100, 250)
            & frame.weight.between(20, 300)
            & frame.ap_hi.between(60, 250)
            & frame.ap_lo.between(30, 150)
            & frame.ap_lo.lt(frame.ap_hi)
        )
        frame = frame.loc[plausible].copy()
    return frame.reset_index(drop=True), HEART_FEATURES, HEART_TARGET


def _indices(y: np.ndarray, features: pd.DataFrame, seed: int, protocol: str) -> tuple[np.ndarray, np.ndarray]:
    if os.environ.get("PARSEL_TRAINING_CACHE"):
        from scripts.partition_cache import outer
        return outer(_indices_uncached, y, features, seed, protocol)
    return _indices_uncached(y, features, seed, protocol)


def _indices_uncached(y: np.ndarray, features: pd.DataFrame, seed: int, protocol: str) -> tuple[np.ndarray, np.ndarray]:
    all_idx = np.arange(len(y))
    if protocol in {"grouped_reduce_first", "fully_group_safe"}:
        group_ids = pd.factorize(pd.MultiIndex.from_frame(features))[0]
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        train_idx, test_idx = next(splitter.split(all_idx, y, group_ids))
        return train_idx, test_idx
    return train_test_split(all_idx, test_size=0.2, random_state=seed, stratify=y)


def _fit_transform(
    track: str, raw_features: pd.DataFrame, y: np.ndarray, train_idx: np.ndarray,
    test_idx: np.ndarray, reducer_name: str, full_fit: bool, seed: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    if os.environ.get("PARSEL_TRAINING_CACHE") and not full_fit:
        from scripts.training_cache import transform
        return transform(_fit_transform_uncached, track, raw_features, y, train_idx, test_idx, reducer_name, full_fit, seed)
    return _fit_transform_uncached(track, raw_features, y, train_idx, test_idx, reducer_name, full_fit, seed)


def _fit_transform_uncached(
    track: str, raw_features: pd.DataFrame, y: np.ndarray, train_idx: np.ndarray,
    test_idx: np.ndarray, reducer_name: str, full_fit: bool, seed: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    fit_idx = np.arange(len(y)) if full_fit and reducer_name != "none" else train_idx
    fit_frame = raw_features.iloc[fit_idx]
    if track == "diabetes":
        winsor = TrainWinsorizer().fit(fit_frame[DIABETES_FEATURES])
        pre = preprocessor(scale=True)
        pre.fit_transform(winsor.transform(fit_frame[DIABETES_FEATURES]))
        x_all = pre.transform(winsor.transform(raw_features[DIABETES_FEATURES]))
    else:
        prep = HeartPreprocessor().fit(fit_frame[HEART_FEATURES])
        x_all = prep.transform(raw_features[HEART_FEATURES])
    encoded_count = int(x_all.shape[1])
    reducer: Any = None
    reducer_fit_X = x_all if full_fit and reducer_name != "none" else x_all[train_idx]
    reducer_fit_y = y if full_fit and reducer_name != "none" else y[train_idx]
    if reducer_name == "RFE":
        reducer = RFE(
            RandomForestClassifier(n_estimators=100, max_depth=8, random_state=seed, n_jobs=1),
            n_features_to_select=max(1, int(np.ceil(encoded_count / 2))), step=1,
        ).fit(reducer_fit_X, reducer_fit_y)
    elif reducer_name == "LDA":
        reducer = LinearDiscriminantAnalysis(n_components=1).fit(reducer_fit_X, reducer_fit_y)
    elif reducer_name == "FA":
        reducer = FactorAnalysis(n_components=min(4, encoded_count), random_state=seed).fit(reducer_fit_X)
    elif reducer_name != "none":
        raise ValueError(f"Unknown reducer {reducer_name}")
    if reducer is not None:
        x_all = reducer.transform(x_all)
    return x_all[train_idx], x_all[test_idx], encoded_count, int(x_all.shape[1])


def _sample(name: str, X: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if os.environ.get("PARSEL_TRAINING_CACHE"):
        from scripts.training_cache import sample
        return sample(_sample_uncached, name, X, y, seed)
    return _sample_uncached(name, X, y, seed)


def _sample_uncached(name: str, X: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(np.asarray(y, dtype=int), minlength=2)
    if abs(counts[0] - counts[1]) / max(counts) <= 0.01:
        # Match the heart-track decision: balancing is a no-op for near-equal
        # classes, so those rows cannot be interpreted as a sampler benefit.
        return X, y
    if name == "SMOTE":
        sampler = SMOTE(random_state=seed, k_neighbors=5)
    elif name == "ROS":
        sampler = RandomOverSampler(random_state=seed)
    elif name == "ADASYN":
        sampler = ADASYN(random_state=seed, n_neighbors=5)
    else:
        from scripts.components import make_component_sampler

        sampler = make_component_sampler(name, random_state=seed)
    return sampler.fit_resample(X, y)


def _fit_model(name, X, y):
    model = make_model(name)
    if os.environ.get("PARSEL_TRAINING_CACHE"):
        from scripts.training_cache import estimator
        return estimator(model, X, y)
    return model.fit(X, y)


def _fit_score(
    track: str, raw_features: pd.DataFrame, y: np.ndarray, seed: int,
    train_idx: np.ndarray, test_idx: np.ndarray,
    split_protocol: str, reducer_name: str, sampler_name: str, model_name: str,
    audited: bool = False,
    meta_name: str = "LogitBoost_surrogate", base_names: list[str] | None = None,
) -> dict[str, Any]:
    """One bounded fit, reducer and model included, returned to the sole writer."""
    started = time.perf_counter()
    full_fit = split_protocol in {"paper_reduce_first", "paper_random_reduce_first"}
    # B combines full-data reduction with a predictor-grouped holdout; C combines
    # the same deliberately leaky fit with the plain random split.
    x_train, x_test, encoded_n, reduced_n = _fit_transform(
        track, raw_features, y, train_idx, test_idx, reducer_name, full_fit, seed,
    )
    y_train, y_test = y[train_idx], y[test_idx]
    x_balance, y_balance = _sample(sampler_name, x_train, y_train, seed)
    if model_name == "PaRSEL":
        base_names = base_names or ["PAC", "Ridge", "SGD", "XGBoost"]
        groups = pd.factorize(pd.MultiIndex.from_frame(raw_features.iloc[train_idx]))[0]
        folds = (StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                 if audited else StratifiedKFold(n_splits=5, shuffle=True, random_state=seed))
        oof = np.zeros((len(y_train), len(base_names)), dtype=float)
        if os.environ.get("PARSEL_TRAINING_CACHE"):
            from scripts.partition_cache import inner
            partitions = inner(folds, raw_features.iloc[train_idx], y_train, groups)
        else:
            partitions = folds.split(x_train, y_train, groups)
        for fit, valid in partitions:
            if split_protocol == "fully_group_safe":
                xf_raw, xv, _, _ = _fit_transform(
                    track, raw_features, y, train_idx[fit], train_idx[valid],
                    reducer_name, False, seed,
                )
            else:
                xf_raw, xv = x_train[fit], x_train[valid]
            xf, yf = _sample(sampler_name, xf_raw, y_train[fit], seed)
            for col, name in enumerate(base_names):
                estimator = _fit_model(name, xf, yf)
                oof[valid, col] = model_scores(estimator, xv)
        meta = _fit_model(meta_name, oof, y_train)
        base_models = []
        for name in base_names:
            estimator = _fit_model(name, x_balance, y_balance)
            base_models.append(estimator)
        x_meta_test = np.column_stack([
            model_scores(model, x_test) for model in base_models
        ])
        raw_score = model_scores(meta, x_meta_test)
        prediction = meta.predict(x_meta_test)
    else:
        estimator = _fit_model(model_name, x_balance, y_balance)
        raw_score = model_scores(estimator, x_test)
        prediction = estimator.predict(x_test)
    # Use a monotone sigmoid only to express margin scores on [0,1] for ROC input;
    # predicted labels remain the estimator's own decisions. No probability metrics
    # or calibrated-probability claims are made for this replication.
    score = 1.0 / (1.0 + np.exp(-np.clip(raw_score, -30, 30)))
    tn, fp, fn, tp = confusion_matrix(y_test, prediction, labels=[0, 1]).ravel()
    return {
        "train_rows": len(train_idx), "test_rows": len(test_idx),
        "encoded_feature_count": encoded_n, "reduced_feature_count": reduced_n,
        "accuracy": accuracy_score(y_test, prediction),
        "precision": precision_score(y_test, prediction, zero_division=0),
        "recall": recall_score(y_test, prediction, zero_division=0),
        "f1_binary": f1_score(y_test, prediction, average="binary", zero_division=0),
        "f1_weighted": f1_score(y_test, prediction, average="weighted", zero_division=0),
        "roc_auc": roc_auc_score(y_test, score),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "fit_seconds": time.perf_counter() - started,
        "class_counts_before": np.bincount(y_train, minlength=2).tolist(),
        "class_counts_after": np.bincount(np.asarray(y_balance, dtype=int), minlength=2).tolist(),
    }


def _overlap_count(features: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray) -> int:
    train_combos = set(map(tuple, features.iloc[train_idx].to_numpy()))
    return sum(tuple(row) in train_combos for row in features.iloc[test_idx].to_numpy())


def _append(row: dict[str, Any]) -> None:
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    with RESULT.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def claim_attempt(key: str, timeout_seconds: int) -> bool:
    """Exclusive durable pre-fit marker. Interrupted keys are never retried."""
    ATTEMPTS.mkdir(parents=True, exist_ok=True)
    path = ATTEMPTS / (hashlib.sha256(key.encode()).hexdigest() + ".json")
    try:
        with path.open("x", encoding="utf-8") as stream:
            json.dump({"run_key": key, "started_utc": _time(),
                       "timeout_seconds": timeout_seconds}, stream)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        return False
    return True


def run(track: str, limit: int | None = None, stack_timeout: int = 600,
        protocol_set: str = "audited_v2", run_version: str | None = None) -> None:
    if track == "diabetes":
        frame, features, target = load_diabetes()
        seeds = (42, 0, 1, 2)
        variants = [
            ("paper_random_split", "paper_random_split", "train_only"),
            ("paper_reduce_first", "paper_reduce_first", "full_data_leaky"),
            ("paper_random_reduce_first", "paper_random_reduce_first", "full_data_leaky"),
        ]
    elif track == "heart":
        frame, features, target = load_heart(False)
        seeds = (42,)
        variants = [
            ("paper_random_split", "paper_random_split", "train_only"),
            ("paper_reduce_first", "paper_reduce_first", "full_data_leaky"),
            ("paper_random_reduce_first", "paper_random_reduce_first", "full_data_leaky"),
        ]
        clean, _, _ = load_heart(True)
        variants.append(("paper_style_cleaning", "paper_random_reduce_first", "full_data_leaky"))
    else:
        raise ValueError(track)
    if protocol_set == "audited_v2":
        variants = [
            ("A_literal_reduce_first", "paper_random_reduce_first", "full_data_leaky"),
            ("B_random_train_only", "paper_random_split", "train_only"),
            ("C_fully_group_safe", "fully_group_safe", "train_only"),
        ]
        if track == "heart":
            variants.append(("cleaned_C_fully_group_safe", "fully_group_safe", "train_only"))
    key_version = run_version or ("v2" if protocol_set == "audited_v2" else "v1")
    y = frame[target].to_numpy(dtype=int)
    X = frame[features].reset_index(drop=True)
    planned = 0
    written = 0
    completed: set[str] = set()
    if RESULT.exists():
        with RESULT.open(newline="", encoding="utf-8") as stream:
            completed = {row["run_key"] for row in csv.DictReader(stream) if row.get("run_key")}
    for variant_name, split_protocol, scope in variants:
        variant_X, variant_y, cleaned_rows = X, y, len(frame)
        if variant_name in {"paper_style_cleaning", "cleaned_C_fully_group_safe"}:
            clean, _, _ = load_heart(True)
            variant_X = clean[features].reset_index(drop=True)
            variant_y = clean[target].to_numpy(dtype=int)
            cleaned_rows = len(clean)
        for seed in seeds:
            tr, te = _indices(variant_y, variant_X, seed,
                "grouped_reduce_first" if split_protocol == "paper_reduce_first" else split_protocol)
            overlap = _overlap_count(variant_X, tr, te)
            for reducer_name in REDUCERS:
                for sampler_name in SAMPLERS:
                    for model_name in MODELS:
                        planned += 1
                        key = f"paper_protocol:{track}:{variant_name}:seed{seed}:{sampler_name}:{reducer_name}:{model_name}:{key_version}"
                        if run_version and any(k.rsplit(":", 1)[0] == key.rsplit(":", 1)[0] for k in completed):
                            # New keys recover interrupted fits, never rescore a terminal configuration.
                            continue
                        if key in completed:
                            continue
                        timeout = stack_timeout if model_name == "PaRSEL" else TIMEOUT_SECONDS
                        if not claim_attempt(key, timeout):
                            print(f"Blocked prior attempt: {key}", flush=True)
                            continue
                        print(f"Starting {key}; timeout={timeout}s", flush=True)
                        base: dict[str, Any] = {
                            "run_id": uuid.uuid4().hex[:12], "run_key": key, "timestamp_utc": _time(),
                            "track": track, "dataset_variant": f"{'audited_v2' if protocol_set == 'audited_v2' else 'paper_protocol_leaky'}_{track}_{variant_name}",
                            "split_protocol": split_protocol,
                            "reducer_scope": (
                                scope if reducer_name != "none" else "train_only"
                            ),
                            "seed": seed,
                            "sampler": sampler_name, "reducer": reducer_name, "model": model_name,
                            "test_predictor_overlap_rows": overlap, "cleaned_rows": cleaned_rows,
                            "status": "ok", "error": "",
                        }
                        try:
                            result = run_with_hard_timeout(
                                _fit_score, track, variant_X, variant_y, seed, tr, te,
                                split_protocol, reducer_name, sampler_name, model_name,
                                protocol_set == "audited_v2",
                                timeout_seconds=timeout,
                            )
                            base.update(result)
                        except Exception as error:  # noqa: BLE001
                            base["status"] = "failed"
                            base["error"] = failure_reason(error)[:1000]
                        _append(base)
                        completed.add(key)
                        written += 1
                        if limit is not None and written >= limit:
                            print(f"Checkpointed {written} new rows; existing ledger remains append-only.")
                            return
    print(f"Processed {track}: {written} new rows (planned configurations: {planned}); result={RESULT.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=("diabetes", "heart", "both"))
    parser.add_argument("--limit", type=int, help="bounded smoke/checkpoint run; safe to resume")
    parser.add_argument("--stack-timeout", type=int, choices=(600, 1800), default=600)
    parser.add_argument("--protocol-set", choices=("legacy", "audited_v2"), default="audited_v2")
    parser.add_argument("--run-version", help="Explicit new version for interrupted attempts; never reuse an old key")
    args = parser.parse_args()
    for selected in (("diabetes", "heart") if args.track == "both" else (args.track,)):
        run(selected, args.limit, args.stack_timeout, args.protocol_set, args.run_version)


if __name__ == "__main__":
    main()
