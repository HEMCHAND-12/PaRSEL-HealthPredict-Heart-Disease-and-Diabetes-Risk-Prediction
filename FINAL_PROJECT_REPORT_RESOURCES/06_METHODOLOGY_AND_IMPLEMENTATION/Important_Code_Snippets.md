# Important Code Snippets

## app.py:66 — validate_heart_inputs

```python
def validate_heart_inputs(values: dict[str, Any]) -> list[str]:
    """Return transparent plausibility warnings; never alter the supplied values."""
    warnings: list[str] = []
    numeric: dict[str, float] = {}
    for feature, (minimum, maximum, message) in HEART_PLAUSIBLE_RANGES.items():
        try:
            value = float(values[feature])
        except (KeyError, TypeError, ValueError):
            warnings.append(f"{feature} must be a number.")
            continue
        numeric[feature] = value
        if not minimum <= value <= maximum:
            warnings.append(message)
    if "ap_hi" in numeric and "ap_lo" in numeric and numeric["ap_lo"] >= numeric["ap_hi"]:
        warnings.append("Diastolic blood pressure must be lower than systolic blood pressure.")
    return warnings
```

This is an exact source extract. The pointer verifies identity, score helper enforces feature order, validation blocks implausible submissions, and LogitBoost implements weighted Newton updates, respectively.

## app.py:105 — score_heart_input

```python
def score_heart_input(
    pipeline: Any, values: dict[str, Any], threshold_name: str | None = None
) -> dict[str, Any]:
    """Map visible heart labels to training codes and apply a frozen threshold."""
    from scripts.heart_track import FEATURES

    model_values = encode_heart_inputs(values)
    row = pd.DataFrame([{feature: model_values[feature] for feature in FEATURES}], columns=FEATURES)
    probability = float(pipeline.predict_proba(row)[0, 1])
    threshold_name = threshold_name or getattr(pipeline, "default_threshold_name_", DEFAULT_THRESHOLD)
    if threshold_name not in pipeline.thresholds_:
        raise ValueError(f"Unknown threshold option: {threshold_name}")
    threshold = float(pipeline.thresholds_[threshold_name])
    return {
        "probability": probability,
        "threshold": threshold,
        "predicted_class": int(probability >= threshold),
        "threshold_name": threshold_name,
    }
```

This is an exact source extract. The pointer verifies identity, score helper enforces feature order, validation blocks implausible submissions, and LogitBoost implements weighted Newton updates, respectively.

## app.py:126 — selected_heart_paths

```python
def selected_heart_paths(root: Path = ROOT) -> tuple[Path, Path]:
    pointer = root / "models" / "heart_paper_selected.json"
    if not pointer.exists():
        return root / "models" / "heart_pipeline.joblib", root / "models" / "heart_model_card.json"
    data = json.loads(pointer.read_text())
    artifact, card = (root / data[name] for name in ("artifact", "card"))
    directory = (root / "models" / "heart_paper_models").resolve()
    if not artifact.resolve().is_relative_to(directory) or not card.resolve().is_relative_to(directory):
        raise ValueError("Heart model pointer has an invalid artifact location")
    if not card.is_file() or hashlib.sha256(artifact.read_bytes()).hexdigest() != data["artifact_sha256"]:
        raise ValueError("Heart model artifact verification failed")
    return artifact, card
```

This is an exact source extract. The pointer verifies identity, score helper enforces feature order, validation blocks implausible submissions, and LogitBoost implements weighted Newton updates, respectively.

## scripts/logitboost.py:16 — LogitBoostClassifier

```python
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
```

This is an exact source extract. The pointer verifies identity, score helper enforces feature order, validation blocks implausible submissions, and LogitBoost implements weighted Newton updates, respectively.
