"""Native categorical heart models and a fresh, fixed two-hospital assessment.

The clinical panel excludes angiographic vessel count (ca). Slope and thal are
diagnostic test measurements: this is a clinical CAD benchmark, not early risk
prediction or validation of the eleven-input app. Hungary remains closed.
"""
from __future__ import annotations

import csv
import io
import json
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scripts import fetch_heart_data as source
from scripts.components import make_component_sampler
from scripts.heart_extension_model import HeartExtensionModel
from scripts.heart_track import CATEGORICAL as CARDIO_CAT
from scripts.heart_track import FEATURES as CARDIO_FEATURES
from scripts.run_experiments import model_scores
from scripts.run_queue import durable_marker, now
from scripts.training_search import grouped_folds

FEATURES = [c for c in source.COLUMNS if c not in {"num", "ca"}]
SITES = ("processed.switzerland.data", "processed.va.data")
MODEL_VERSION = "heart_models_v2"


def features(path):
    return pd.read_csv(path, header=None, names=source.COLUMNS, na_values="?", usecols=FEATURES).astype(float)


def fetch(root=source.ROOT):
    folder = root / "data" / "uci_heart"
    receipt = folder / "heldout_sites_v2.provenance.json"
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if any(source.sha256((folder / name).read_bytes()) != value["sha256"] for name, value in record["files"].items()):
            raise ValueError("Fresh-cohort native data changed")
        return record
    request = urllib.request.Request(source.URL, headers={"User-Agent": "PaRSEL-reproduction/2.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        raw_zip = response.read(5_000_001)
    if len(raw_zip) > 5_000_000:
        raise ValueError("Download size cap exceeded")
    old = json.loads((folder / "provenance.json").read_text())
    if source.sha256(raw_zip) != old["archive_sha256"]:
        raise ValueError("UCI archive changed from the previously verified release")
    records = {}
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as archive:
        for name in SITES:
            if archive.getinfo(name).file_size > 1_000_000:
                raise ValueError("Native member size cap exceeded")
            raw = archive.read(name)
            rows = list(csv.reader(io.StringIO(raw.decode()), strict=True))
            if not rows or any(len(row) != 14 for row in rows):
                raise ValueError("Unexpected clinical source schema")
            path = folder / name
            if path.exists():
                if path.read_bytes() != raw:
                    raise ValueError("Preserve the existing different native file")
            else:
                with path.open("xb") as stream:
                    stream.write(raw)
            features(path)  # Validate predictors only; no external targets read.
            records[name] = {"sha256": source.sha256(raw), "rows": len(rows), "role": "held-out hospital"}
    record = {"id": "uci_swiss_va_external_v2", "retrieved_at": now(), "source_url": source.PAGE,
              "download_url": source.URL, "archive_sha256": source.sha256(raw_zip),
              "license": "CC BY 4.0", "doi": "10.24432/C52P4X", "citation": old["citation"], "files": records,
              "development": "Original Cleveland only; Hungary not used for fitting, selection or further scoring",
              "selection_basis": "Remaining original UCI hospital cohorts, fixed before any model scores; assess both together",
              "features": FEATURES, "target": "num > 0; angiographic coronary disease",
              "limits": "Historical clinical CAD cohorts with missing diagnostic measurements and unavailable patient IDs; distinct from app and paper Table 12"}
    if not durable_marker(receipt, record):
        raise ValueError("Concurrent provenance creation")
    return record


def folds(X, y, count, seed):
    # Conservative shared-panel grouping also protects candidates that omit slope/thal.
    panel = X[source.FEATURES] if set(source.FEATURES) <= set(X.columns) else X
    return grouped_folds(panel, y, count, seed)


def development(root, config):
    folder = root / "data" / "uci_heart"
    X = features(folder / "processed.cleveland.data")
    external = pd.concat([features(folder / name) for name in config["external_sites"]], ignore_index=True)
    external_keys = set(pd.util.hash_pandas_object(external[source.FEATURES], index=False))
    keep = ~pd.util.hash_pandas_object(X[source.FEATURES], index=False).isin(external_keys)
    labels = pd.read_csv(folder / "processed.cleveland.data", header=None, names=source.COLUMNS,
                         na_values="?", usecols=["num"]).num
    if labels.isna().any() or not set(labels.unique()) <= {0, 1, 2, 3, 4}:
        raise ValueError("Invalid development target")
    return X.loc[keep].reset_index(drop=True), (labels.to_numpy()[keep] > 0).astype(int), {
        "development_source": "Cleveland", "development_rows": int(keep.sum()), "external_sites": config["external_sites"],
        "external_rows": len(external), "removed_development_overlap_rows": int((~keep).sum()),
        "grouping": "Raw shared ten predictors, before learned transformations", "external_labels_read": False,
        "features": FEATURES, "external_missing_predictors": external.isna().sum().to_dict(),
        "scope": "Clinical CAD extension including diagnostic slope/thal, excluding angiographic ca; not the app or Table 12"}


class V2Preprocessor:
    def __init__(self, track, shared10=False, native=False):
        self.track, self.shared10, self.native = track, shared10, native

    def _frame(self, frame):
        names = CARDIO_FEATURES if self.track == "cardio_training" else source.FEATURES if self.shared10 else FEATURES
        out = frame[names].copy()
        if self.track == "cardio_training":
            for name in ("height", "weight", "ap_hi", "ap_lo"):
                out[name] = out[name].where(out[name] > 0)
            out["bmi"] = out.weight / (out.height / 100)**2
            out["pulse_pressure"] = out.ap_hi - out.ap_lo
            out["mean_arterial_pressure"] = (out.ap_hi + 2*out.ap_lo) / 3
        else:
            for name in ("trestbps", "chol", "thalach"):
                out[name] = out[name].where(out[name] > 0)
        return out.replace([np.inf, -np.inf], np.nan)

    def fit(self, frame, y=None):
        raw = self._frame(frame)
        possible = ([*CARDIO_CAT, "smoke", "alco", "active"] if self.track == "cardio_training"
                    else ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"])
        self.categorical_ = [c for c in raw if c in possible]
        self.numeric_ = [c for c in raw if c not in self.categorical_]
        self.bounds_ = raw[self.numeric_].quantile([.005, .995])
        numeric = self._clip(raw[self.numeric_])
        self.medians_ = numeric.median().fillna(0.)
        clean = self._clean(frame)
        if not self.native:
            self.encoder_ = ColumnTransformer([
                ("num", make_pipeline(StandardScaler()), self.numeric_),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.categorical_),
            ]).fit(clean)
        return self

    def _clip(self, frame):
        out = frame.copy()
        for c in self.numeric_:
            lo, hi = self.bounds_[c].to_numpy()
            if np.isfinite(lo) and np.isfinite(hi):
                out[c] = out[c].clip(lo, hi)
        return out

    def _clean(self, frame):
        raw = self._frame(frame)
        numeric = self._clip(raw[self.numeric_]).fillna(self.medians_)
        categorical = raw[self.categorical_].copy()
        for c in self.categorical_:
            categorical[c] = categorical[c].map(lambda v: "<missing>" if pd.isna(v) else format(float(v), ".12g"))
        return pd.concat([numeric, categorical], axis=1)

    def transform(self, frame):
        clean = self._clean(frame)
        return clean if self.native else self.encoder_.transform(clean)


class V2HeartModel(HeartExtensionModel):
    """A separate estimator version; old saved model definitions stay unchanged."""

    def _prepare(self, frame, labels):
        native = self.candidate["model"] == "CatBoost_native"
        prep = V2Preprocessor(self.track, self.candidate.get("clinical_panel") == "shared10", native).fit(frame)
        values = prep.transform(frame)
        reducer = None
        if self.candidate.get("reducer", "none") == "LDA":
            reducer = LinearDiscriminantAnalysis(n_components=1).fit(values, labels)
            values = reducer.transform(values)
        if self.candidate.get("sampler", "none") != "none":
            before = np.bincount(labels, minlength=2).tolist()
            values, labels = make_component_sampler(self.candidate["sampler"], random_state=self.seed).fit_resample(values, labels)
            self.sampling_audit_.append({"class_counts_before": before, "class_counts_after": np.bincount(labels, minlength=2).tolist(),
                                        "provenance": "re-implementation, not reference code"})
        self.categorical_names_ = prep.categorical_
        return (prep, reducer), values, labels

    def _model(self, name, parameters=None):
        if name == "CatBoost_native":
            return super()._model("CatBoost", {**(parameters or {}), "cat_features": self.categorical_names_, "use_best_model": False})
        if name == "HistGradientBoosting":
            return HistGradientBoostingClassifier(early_stopping=False, random_state=self.seed, **(parameters or {}))
        return super()._model(name, parameters)

    def fit(self, X, y):
        y = np.asarray(y)
        if not isinstance(X, pd.DataFrame) or set(np.unique(y)) != {0, 1} or len(y) != len(X):
            raise ValueError("Named predictors and both binary training classes required")
        expected = CARDIO_FEATURES if self.track == "cardio_training" else FEATURES
        if X.columns.duplicated().any() or set(X.columns) != set(expected):
            raise ValueError("Unexpected predictor schema; targets and angiographic ca are forbidden")
        y = y.astype(int)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.classes_ = np.array([0, 1])
        self.sampling_audit_ = []
        self.thresholds_, self.default_threshold_name_ = {"fixed_0.50": .5}, "fixed_0.50"
        if self.candidate["model"] == "PaRSEL":
            self.base_names_ = ("PAC", "Ridge", "SGD", "XGBoost")
            oof = np.empty((len(X), 4))
            for fit, valid in folds(X, y, self.stack_folds, self.seed):
                objects, values, labels = self._prepare(X.iloc[fit], y[fit])
                evaluation = self._transform(objects, X.iloc[valid])
                for column, name in enumerate(self.base_names_):
                    oof[valid, column] = model_scores(self._base(name).fit(values, labels), evaluation)
            self.meta_ = self._model("LogitBoost_true", self.candidate["meta_parameters"]).fit(oof, y)
            self.transformer_, values, labels = self._prepare(X, y)
            self.models_ = [self._base(name).fit(values, labels) for name in self.base_names_]
        else:
            self.transformer_, values, labels = self._prepare(X, y)
            parameters = {**self.candidate.get("parameters", {}), **self.candidate.get("track_parameters", {}).get(self.track, {})}
            self.estimator_ = self._model(self.candidate["model"], parameters).fit(values, labels)
        return self


def final_assessment(root, X, y, candidate, config, key):
    import joblib
    from sklearn.metrics import balanced_accuracy_score

    from scripts.heart_extension import attempt_path, digest, scored
    if not attempt_path(root, key).exists():
        raise RuntimeError("A durable final attempt marker is required before fitting")
    estimator = V2HeartModel("uci_heart", candidate, config["seed"], config["stack_oof_folds"]).fit(X, y)
    token = digest(key.encode())
    artifact = root / "models" / "heart_extensions" / f"{token}.joblib"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    with artifact.open("xb") as stream:
        joblib.dump(estimator, stream, compress=3)
    labels_all, scores_all, predictions, site_metrics = [], [], [], {}
    for name in config["external_sites"]:
        path = root / "data" / "uci_heart" / name
        score = estimator.predict_proba(features(path))[:, 1]
        native = pd.read_csv(path, header=None, names=source.COLUMNS, na_values="?", usecols=["num"]).num
        if native.isna().any() or not set(native.unique()) <= {0, 1, 2, 3, 4}:
            raise ValueError("Invalid fresh external target")
        labels = (native.to_numpy() > 0).astype(int)
        labels_all.extend(labels)
        scores_all.extend(score)
        predictions.extend((name, i, int(label), float(value), int(value >= .5)) for i, (label, value) in enumerate(zip(labels, score, strict=True)))
        site_metrics[name] = {**scored(labels, score), "balanced_accuracy": float(balanced_accuracy_score(labels, score >= .5)),
                              "majority_baseline_accuracy": float(np.bincount(labels).max()/len(labels))}
    labels, score = np.asarray(labels_all), np.asarray(scores_all)
    result = scored(labels, score)
    folder = root / "results" / "heart_extension_predictions"
    folder.mkdir(parents=True, exist_ok=True)
    prediction = folder / f"{token}.csv"
    with prediction.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("site", "native_row", "target", "score", "prediction"))
        writer.writerows(predictions)
    detailed = {"run_key": key, "scope": "Prespecified pooled Swiss/VA clinical CAD benchmark; Hungary untouched; not the app",
                "pooled": {**result, "balanced_accuracy": float(balanced_accuracy_score(labels, score >= .5)),
                           "majority_baseline_accuracy": float(np.bincount(labels).max()/len(labels))}, "sites": site_metrics}
    if not durable_marker(folder / f"{token}.metrics.json", detailed):
        raise ValueError("External metric evidence already exists")
    return {**result, "train_rows": len(X), "artifact": str(artifact.relative_to(root)), "artifact_sha256": digest(artifact.read_bytes()),
            "predictions": str(prediction.relative_to(root)), "predictions_sha256": digest(prediction.read_bytes()),
            "sampling_audit": json.dumps(estimator.sampling_audit_, sort_keys=True),
            "evaluation_label": "Once-only pooled Swiss/VA clinical CAD assessment; different diagnostic predictors and outcome from app"}


if __name__ == "__main__":
    print(json.dumps(fetch(), indent=2))
