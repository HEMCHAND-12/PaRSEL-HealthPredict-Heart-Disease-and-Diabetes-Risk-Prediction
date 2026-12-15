"""Separate diabetes_shared_features_v1 experiment; never loads final_model.joblib.

Pima is read in its native schema. Only age/BMI/glucose are used, with explicit
measurement/population mismatch. All imputation/scaling is development-trained.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "diabetes_shared_features_v1.json"
FIELDS = ("run_key", "identity", "track", "model", "config_sha256", "source_sha256", "external_sha256",
          "feature_names", "threshold", "measurement_warning", "status", "error", "timeout_seconds", "fit_seconds",
          "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "train_rows", "test_rows", "predictor_overlap_rows", "artifact")


def load_config(path=None):
    raw = (path or CONFIG).read_bytes()
    config = json.loads(raw)
    if config["id"] != "diabetes_shared_features_v1" or config["features"] != ["age", "bmi", "glucose"]:
        raise ValueError("External experiment must remain a separate shared-feature model")
    if config["model"]["name"] != "LogisticRegression" or config["timeout_seconds"] != 600 or not 0 < config["threshold"] < 1:
        raise ValueError("Invalid frozen external model configuration")
    return config, hashlib.sha256(raw).hexdigest()


def identity(root, config_path=None):
    config, digest = load_config(config_path)
    dev = hashlib.sha256((root / config["development_source"]).read_bytes()).hexdigest()
    path = root / config["external_source"]
    external = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"
    return f"EXTERNAL:{config['id']}:{digest}:{dev}:{external}"


def readiness(root, config_path=None):
    config, _ = load_config(config_path)
    path, provenance = root / config["external_source"], root / config["external_provenance_file"]
    if not path.exists():
        return f"Missing native Pima file: {path}; no automatic download or adaptation"
    if not provenance.exists():
        return f"Missing external-data provenance manifest: {provenance}"
    metadata = json.loads(provenance.read_text())
    if not metadata.get("source_url") or metadata.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
        return "Pima provenance/source hash missing or mismatched"
    return ""


def read_pima(path, config):
    import csv

    import numpy as np
    import pandas as pd
    with path.open(newline="") as stream:
        first = next(csv.reader(stream))
    if len(first) != len(config["pima_columns"]):
        raise ValueError("Pima must retain its nine native columns")
    has_header = first == config["pima_columns"]
    frame = pd.read_csv(path) if has_header else pd.read_csv(path, header=None, names=config["pima_columns"])
    # Numeric conversion rejects unknown/renamed headers instead of guessing.
    frame = frame.apply(pd.to_numeric, errors="raise")
    if frame.Outcome.isna().any() or set(frame.Outcome.unique()) != {0, 1}:
        raise ValueError("Pima Outcome must be observed and binary with both classes")
    X = frame[[config["pima_mapping"][name] for name in config["features"]]].copy()
    X.columns = config["features"]
    if np.isinf(X.to_numpy()).any():
        raise ValueError("Infinite Pima predictors")
    return zero_missing(X, config), frame.Outcome.to_numpy(dtype=int)


def zero_missing(frame, config):
    import numpy as np
    result = frame.copy()
    for name in config["zero_as_missing"]:
        result.loc[result[name] == 0, name] = np.nan
    return result


def pipeline(config):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    settings = {key: value for key, value in config["model"].items() if key != "name"}
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                     ("model", LogisticRegression(**settings))])


def evaluate(root, run_key, config_path=None):
    import joblib
    import pandas as pd

    from scripts.training_search import grouped_folds, metrics
    config, digest = load_config(config_path)
    if run_key.rsplit(":", 1)[0] != identity(root, config_path):
        raise ValueError("External source/config changed after pre-fit attempt marker")
    reason = readiness(root, config_path)
    if reason:
        raise ValueError(reason)
    development = pd.read_csv(root / config["development_source"])
    X = development[[config["development_mapping"][name] for name in config["features"]]].copy()
    X.columns = config["features"]
    y = development.diabetes.to_numpy(dtype=int)
    # Group before learned imputation; replace missing values with a fixed group
    # sentinel only for group identity. Estimator data still contains NaNs.
    X = zero_missing(X, config)
    train, _ = grouped_folds(X.fillna(-1e100), y, config["development_split_folds"], config["seed"])[0]
    model = pipeline(config).fit(X.iloc[train], y[train])
    test, test_y = read_pima(root / config["external_source"], config)
    score = model.predict_proba(test)[:, 1]  # one external prediction vector
    if run_key.rsplit(":", 1)[0] != identity(root, config_path):
        raise ValueError("External source/config changed during fitting")
    training_tuples = set(map(tuple, X.iloc[train].fillna(-1e100).to_numpy()))
    overlap = sum(tuple(row) in training_tuples for row in test.fillna(-1e100).to_numpy())
    # Coincident triples do not establish subject identity. Report them; do not
    # filter training using external predictors or discard hard test rows.
    artifact = root / "models" / "shared_feature_models" / (hashlib.sha256(run_key.encode()).hexdigest() + ".joblib")
    artifact.parent.mkdir(parents=True, exist_ok=True)
    if artifact.exists():
        raise ValueError("Refusing to overwrite an external model artifact")
    joblib.dump(model, artifact)
    metadata = {"model_id": config["id"], "config_sha256": digest, "run_key": run_key,
                "features": config["features"], "threshold": config["threshold"], "warning": config["measurement_warning"]}
    artifact.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return {**metrics(test_y, score, config["threshold"]), "model": config["id"], "config_sha256": digest,
            "external_sha256": hashlib.sha256((root / config["external_source"]).read_bytes()).hexdigest(),
            "feature_names": json.dumps(config["features"]), "threshold": config["threshold"],
            "measurement_warning": config["measurement_warning"], "train_rows": len(train), "test_rows": len(test),
            "predictor_overlap_rows": overlap, "artifact": str(artifact)}
