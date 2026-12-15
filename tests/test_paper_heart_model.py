import io

import joblib
import numpy as np
import pandas as pd
import pytest

from scripts import package_paper_heart, training_search
from scripts.paper_heart_model import PaperHeartPaRSEL


def synthetic():
    rng = np.random.RandomState(12)
    X = pd.DataFrame({"age": rng.uniform(35, 75, 45), "gender": rng.randint(1, 3, 45),
                      "height": rng.uniform(150, 185, 45), "weight": rng.uniform(50, 95, 45),
                      "ap_hi": rng.uniform(100, 180, 45), "ap_lo": rng.uniform(65, 100, 45),
                      "cholesterol": rng.randint(1, 4, 45), "gluc": rng.randint(1, 4, 45),
                      "smoke": rng.randint(0, 2, 45), "alco": rng.randint(0, 2, 45), "active": rng.randint(0, 2, 45)})
    config = {"seed": 42, "stack_oof_folds": 2, "sampler": "ROS", "sampling_policy": "exact_balance", "reducer": "LDA", "threshold": .5}
    candidate = {"model": "PaRSEL", "meta": "LogitBoost_true", "meta_parameters": {"n_estimators": 3},
                 "base_overrides": {"PAC": {"C": .1, "max_iter": 20, "tol": None}, "Ridge": {"solver": "lsqr"},
                                    "SGD": {"max_iter": 20, "tol": None}, "XGBoost": {"n_estimators": 3, "max_depth": 2, "n_jobs": 1}}}
    return X, np.array([0]*30 + [1]*15), config, candidate


@pytest.mark.parametrize("reducer", ["LDA", "RFE"])
@pytest.mark.filterwarnings("ignore:Class PassiveAggressiveClassifier is deprecated:FutureWarning")
def test_serialized_training_only_refit_matches_search_on_synthetic_data(reducer):
    X, y, config, candidate = synthetic()
    candidate["reducer"] = reducer
    evaluation = X.tail(4).copy()
    evaluation.age += .25
    expected = training_search.fit_predict("heart", X, y, evaluation, candidate, config)
    model = PaperHeartPaRSEL(candidate, config).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(evaluation)[:, 1], expected, atol=1e-12)
    assert model.sampling_audit_[-1]["class_counts_before"] == [30, 15]
    assert model.sampling_audit_[-1]["class_counts_after"] == [30, 30]
    stream = io.BytesIO()
    joblib.dump(model, stream)
    stream.seek(0)
    restored = joblib.load(stream)
    np.testing.assert_allclose(restored.predict_proba(evaluation), model.predict_proba(evaluation))


def test_packaging_requires_a_successful_evaluated_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(package_paper_heart.training_search, "load_config", lambda *args: ({}, "synthetic"))
    monkeypatch.setattr(package_paper_heart.training_search, "identity", lambda *args: "synthetic")
    with pytest.raises(ValueError, match="No successful final evaluation"):
        package_paper_heart.selection(tmp_path)
