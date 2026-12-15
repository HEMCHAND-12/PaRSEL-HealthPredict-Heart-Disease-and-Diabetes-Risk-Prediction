"""Check that the demo passes untouched raw columns through the saved model."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_app_module():
    spec = importlib.util.spec_from_file_location("app", ROOT / "app.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_app_module_imports_without_streamlit_side_effects():
    app_module = load_app_module()
    assert callable(app_module.score_input)
    assert callable(app_module.score_heart_input)


def test_demo_score_matches_pipeline_on_saved_test_rows():
    app_module = load_app_module()
    pipeline = joblib.load(ROOT / "models" / "final_model.joblib")
    rows = pd.read_csv(ROOT / "tests" / "fixtures" / "demo_test_rows.csv")
    direct = pipeline.predict_proba(rows)[:, 1]
    through_app = []
    for _, row in rows.iterrows():
        ui_values = row.to_dict()
        ui_values["hypertension"] = "Yes" if ui_values["hypertension"] else "No"
        ui_values["heart_disease"] = "Yes" if ui_values["heart_disease"] else "No"
        through_app.append(app_module.score_input(pipeline, ui_values)["probability"])
    assert len(rows) == 20
    assert through_app == pytest.approx(direct.tolist(), rel=0.0, abs=0.0)


def test_heart_demo_score_matches_pipeline_on_saved_test_rows():
    app_module = load_app_module()
    pipeline = joblib.load(ROOT / "models" / "heart_pipeline.joblib")
    rows = pd.read_csv(ROOT / "splits" / "heart_cardio_demo_test_rows.csv")
    features = [
        "age",
        "gender",
        "height",
        "weight",
        "ap_hi",
        "ap_lo",
        "cholesterol",
        "gluc",
        "smoke",
        "alco",
        "active",
    ]
    direct = pipeline.predict_proba(rows[features])[:, 1]
    category_labels = {
        "gender": {1: "Woman", 2: "Man"},
        "cholesterol": {1: "Normal", 2: "Above normal", 3: "Well above normal"},
        "gluc": {1: "Normal", 2: "Above normal", 3: "Well above normal"},
        "smoke": {0: "No", 1: "Yes"},
        "alco": {0: "No", 1: "Yes"},
        "active": {0: "No", 1: "Yes"},
    }
    through_app = [
        app_module.score_heart_input(
            pipeline,
            {
                **row[features].to_dict(),
                **{feature: category_labels[feature][row[feature]] for feature in category_labels},
            },
        )["probability"]
        for _, row in rows.iterrows()
    ]
    assert len(rows) == 20
    assert through_app == pytest.approx(direct.tolist(), rel=0.0, abs=0.0)


def test_readable_labels_map_to_training_codes():
    app_module = load_app_module()
    heart_values = app_module.encode_heart_inputs(
        {
            "gender": "Woman",
            "cholesterol": "Above normal",
            "gluc": "Well above normal",
            "smoke": "Yes",
            "alco": "No",
            "active": "Yes",
        }
    )
    assert heart_values == {
        "gender": 1,
        "cholesterol": 2,
        "gluc": 3,
        "smoke": 1,
        "alco": 0,
        "active": 1,
    }
    assert app_module.encode_heart_inputs({"gender": "Man"}) == {"gender": 2}
    assert app_module.encode_diabetes_inputs(
        {"gender": "Female", "hypertension": "Yes", "heart_disease": "No"}
    ) == {"gender": "Female", "hypertension": 1, "heart_disease": 0}


def test_heart_validation_accepts_audit_range_boundaries():
    app_module = load_app_module()
    values = {"height": 100, "weight": 20, "ap_hi": 60, "ap_lo": 30}
    assert app_module.validate_heart_inputs(values) == []


@pytest.mark.parametrize(
    ("feature", "value", "expected_warning"),
    [
        ("height", 99, "100 and 250 cm"),
        ("weight", 301, "20 and 300 kg"),
        ("ap_hi", 251, "60 and 250 mmHg"),
        ("ap_lo", 151, "30 and 150 mmHg"),
        ("ap_lo", 120, "Diastolic blood pressure must be lower"),
    ],
)
def test_heart_validation_rejects_out_of_rule_inputs(feature, value, expected_warning):
    app_module = load_app_module()
    values = {"height": 165, "weight": 70, "ap_hi": 120, "ap_lo": 80}
    values[feature] = value
    assert expected_warning in " ".join(app_module.validate_heart_inputs(values))


def test_new_heart_model_uses_its_frozen_default_threshold():
    import numpy as np

    from app import score_heart_input

    class Model:
        default_threshold_name_ = 'fixed_0.50'

        def __init__(self):
            self.thresholds_ = {'fixed_0.50': .5}

        def predict_proba(self, row):
            return np.array([[.3, .7]])

    values = {'age': 50, 'gender': 'Woman', 'height': 165, 'weight': 70, 'ap_hi': 120,
              'ap_lo': 80, 'cholesterol': 'Normal', 'gluc': 'Normal', 'smoke': 'No', 'alco': 'No', 'active': 'Yes'}
    result = score_heart_input(Model(), values)
    assert result['threshold_name'] == 'fixed_0.50' and result['predicted_class'] == 1


def test_packaged_heart_model_paths_require_the_recorded_artifact_hash(tmp_path):
    import hashlib
    import json

    import pytest

    from app import selected_heart_paths

    directory = tmp_path / 'models' / 'heart_paper_models'
    directory.mkdir(parents=True)
    artifact, card = directory / 'synthetic.joblib', directory / 'synthetic.json'
    artifact.write_bytes(b'synthetic artifact; never unpickled')
    card.write_text('{}')
    pointer = {'artifact': str(artifact.relative_to(tmp_path)), 'card': str(card.relative_to(tmp_path)),
               'artifact_sha256': hashlib.sha256(artifact.read_bytes()).hexdigest()}
    (tmp_path / 'models' / 'heart_paper_selected.json').write_text(json.dumps(pointer))
    assert selected_heart_paths(tmp_path) == (artifact, card)
    artifact.write_bytes(b'changed')
    with pytest.raises(ValueError, match='verification'):
        selected_heart_paths(tmp_path)
