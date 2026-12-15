"""Streamlit demo for the frozen diabetes and heart educational models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "final_model.joblib"
CARD_PATH = ROOT / "models" / "final_model_card.json"
HEART_MODEL_PATH = ROOT / "models" / "heart_pipeline.joblib"
HEART_CARD_PATH = ROOT / "models" / "heart_model_card.json"
NOTICE = "For educational use only, not a medical diagnosis. Trained on a public dataset."
DEFAULT_THRESHOLD = "max_f1"
HEART_GENDER_LABEL_TO_CODE = {"Woman": 1, "Man": 2}
ORDINAL_LABEL_TO_CODE = {
    "Normal": 1,
    "Above normal": 2,
    "Well above normal": 3,
}
BINARY_LABEL_TO_CODE = {"No": 0, "Yes": 1}
HEART_PLAUSIBLE_RANGES = {
    "height": (100.0, 250.0, "Height must be between 100 and 250 cm."),
    "weight": (20.0, 300.0, "Weight must be between 20 and 300 kg."),
    "ap_hi": (60.0, 250.0, "Systolic blood pressure must be between 60 and 250 mmHg."),
    "ap_lo": (30.0, 150.0, "Diastolic blood pressure must be between 30 and 150 mmHg."),
}


def _encode_labels(values: dict[str, Any], mappings: dict[str, dict[str, int]]) -> dict[str, Any]:
    encoded = dict(values)
    for feature, mapping in mappings.items():
        value = encoded.get(feature)
        if isinstance(value, str) and value in mapping:
            encoded[feature] = mapping[value]
    return encoded


def encode_diabetes_inputs(values: dict[str, Any]) -> dict[str, Any]:
    """Map visible Yes/No controls to the original diabetes 0/1 inputs."""
    return _encode_labels(
        values,
        {"hypertension": BINARY_LABEL_TO_CODE, "heart_disease": BINARY_LABEL_TO_CODE},
    )


def encode_heart_inputs(values: dict[str, Any]) -> dict[str, Any]:
    """Map visible heart labels to the dataset's original categorical codes."""
    return _encode_labels(
        values,
        {
            "gender": HEART_GENDER_LABEL_TO_CODE,
            "cholesterol": ORDINAL_LABEL_TO_CODE,
            "gluc": ORDINAL_LABEL_TO_CODE,
            "smoke": BINARY_LABEL_TO_CODE,
            "alco": BINARY_LABEL_TO_CODE,
            "active": BINARY_LABEL_TO_CODE,
        },
    )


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


def score_input(
    pipeline: Any, values: dict[str, Any], threshold_name: str = DEFAULT_THRESHOLD
) -> dict[str, Any]:
    """Map visible diabetes labels, score the row, and apply its frozen threshold."""
    from scripts.run_experiments import FEATURES

    model_values = encode_diabetes_inputs(values)
    row = pd.DataFrame([{feature: model_values[feature] for feature in FEATURES}], columns=FEATURES)
    probability = float(pipeline.predict_proba(row)[0, 1])
    estimator = pipeline.named_steps["parsel"]
    if threshold_name not in estimator.thresholds_:
        raise ValueError(f"Unknown threshold option: {threshold_name}")
    threshold = float(estimator.thresholds_[threshold_name])
    return {
        "probability": probability,
        "threshold": threshold,
        "predicted_class": int(probability >= threshold),
        "threshold_name": threshold_name,
    }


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


def _main() -> None:
    import joblib
    import streamlit as st

    st.set_page_config(page_title="PaRSEL risk demo", page_icon="🩺")
    st.title("PaRSEL risk demo")
    st.warning(NOTICE, icon="⚠️")
    choice_model = st.selectbox("Model", ["Diabetes risk", "Heart disease risk"], index=1)
    heart = choice_model == "Heart disease risk"
    try:
        model_path, card_path = selected_heart_paths() if heart else (MODEL_PATH, CARD_PATH)
    except (OSError, ValueError, KeyError):
        st.error("The selected heart model could not be verified. Check its saved model files before use.")
        return
    if not model_path.is_file() or not card_path.is_file():
        st.error(
            f"The saved {choice_model.lower()} model is unavailable. Complete its training step first."
        )
        return
    pipeline = joblib.load(model_path)
    card = json.loads(card_path.read_text(encoding="utf-8"))
    model = pipeline if heart else pipeline.named_steps["parsel"]
    if heart:
        if card.get("model_name"):
            st.caption(card["model_name"])
        _render_heart(st, pipeline, card)
        return

    categories = card["categorical_inputs"]
    ranges = card["training_input_ranges"]
    st.subheader("Enter the eight model inputs")
    left, right = st.columns(2)
    with left:
        gender = st.selectbox(
            "Gender",
            categories["gender"],
            help="The 'Other' category is rare in the training data.",
        )
        age = st.number_input(
            "Age",
            min_value=float(ranges["age"][0]),
            max_value=float(ranges["age"][1]),
            value=float(min(max(45, ranges["age"][0]), ranges["age"][1])),
            step=1.0,
            help="Age in years.",
        )
        hypertension = st.selectbox(
            "Hypertension", ["No", "Yes"], help="Select the reported hypertension status."
        )
        heart_disease = st.selectbox(
            "Heart disease", ["No", "Yes"], help="Select the reported heart disease status."
        )
    with right:
        smoking_history = st.selectbox("Smoking history", categories["smoking_history"])
        bmi = st.number_input(
            "BMI",
            min_value=float(ranges["bmi"][0]),
            max_value=float(ranges["bmi"][1]),
            value=float(min(max(27, ranges["bmi"][0]), ranges["bmi"][1])),
            step=0.1,
            help="BMI in kg/m².",
        )
        hba1c = st.number_input(
            "HbA1c level",
            min_value=float(ranges["HbA1c_level"][0]),
            max_value=float(ranges["HbA1c_level"][1]),
            value=float(min(max(5.5, ranges["HbA1c_level"][0]), ranges["HbA1c_level"][1])),
            step=0.1,
            help="HbA1c level in the dataset's recorded units.",
        )
        glucose = st.number_input(
            "Blood glucose level",
            min_value=float(ranges["blood_glucose_level"][0]),
            max_value=float(ranges["blood_glucose_level"][1]),
            value=float(
                min(max(120, ranges["blood_glucose_level"][0]), ranges["blood_glucose_level"][1])
            ),
            step=1.0,
            help="Blood glucose in the dataset's recorded units.",
        )

    choice = st.radio(
        "Decision threshold",
        options=[DEFAULT_THRESHOLD, "recall_at_least_0.90"],
        format_func=lambda value: (
            "Default: validation max-F1"
            if value == DEFAULT_THRESHOLD
            else "Screening: validation recall ≥ 0.90"
        ),
        horizontal=True,
    )
    st.caption(f"Frozen threshold: {model.thresholds_[choice]:.6f}")
    if st.button("Estimate", type="primary"):
        raw_values = {
            "gender": gender,
            "age": age,
            "hypertension": hypertension,
            "heart_disease": heart_disease,
            "smoking_history": smoking_history,
            "bmi": bmi,
            "HbA1c_level": hba1c,
            "blood_glucose_level": glucose,
        }
        result = score_input(pipeline, raw_values, choice)
        st.metric("Estimated diabetes-risk probability", f"{result['probability']:.1%}")
        st.write(f"Chosen threshold: **{result['threshold']:.6f}**")
        st.write(f"Predicted class: **{result['predicted_class']}**")
        st.caption("The probability score is uncalibrated and is not a clinical assessment.")


def _render_heart(st: Any, pipeline: Any, card: dict[str, Any]) -> None:
    ranges = card["training_input_ranges"]
    st.subheader("Enter the eleven cardiovascular inputs")
    left, middle, right = st.columns(3)
    with left:
        gender = st.selectbox(
            "Gender",
            list(HEART_GENDER_LABEL_TO_CODE),
            help="Woman/1 and Man/2 are inferred from the dataset's numeric codes; its source does not document this mapping.",
        )
        age = st.number_input(
            "Age",
            min_value=float(ranges["age"][0]),
            max_value=float(ranges["age"][1]),
            value=50.0,
            step=1.0,
            help="Age in years.",
        )
        height = st.number_input(
            "Height",
            value=165.0,
            step=1.0,
            help="Centimeters (cm). Plausibility check: 100–250 cm.",
        )
        weight = st.number_input(
            "Weight",
            value=70.0,
            step=0.5,
            help="Kilograms (kg). Plausibility check: 20–300 kg.",
        )
    with middle:
        ap_hi = st.number_input(
            "Systolic blood pressure",
            value=120.0,
            step=1.0,
            help="Millimeters of mercury (mmHg). Plausibility check: 60–250 mmHg.",
        )
        ap_lo = st.number_input(
            "Diastolic blood pressure",
            value=80.0,
            step=1.0,
            help="Millimeters of mercury (mmHg). Plausibility check: 30–150 mmHg and below systolic pressure.",
        )
        ordinal_labels = list(ORDINAL_LABEL_TO_CODE)
        cholesterol = st.selectbox("Cholesterol", ordinal_labels)
        glucose = st.selectbox("Glucose", ordinal_labels)
    with right:
        smoking = st.selectbox("Smoking", list(BINARY_LABEL_TO_CODE))
        alcohol = st.selectbox("Alcohol use", list(BINARY_LABEL_TO_CODE))
        active = st.selectbox("Physical activity", list(BINARY_LABEL_TO_CODE))
    thresholds = list(pipeline.thresholds_)
    default = getattr(pipeline, "default_threshold_name_", DEFAULT_THRESHOLD)
    choice = st.radio(
        "Decision threshold",
        options=thresholds,
        index=thresholds.index(default),
        format_func=lambda value: {DEFAULT_THRESHOLD: "Default: validation max-F1",
                                   "recall_at_least_0.90": "Screening: validation recall ≥ 0.90"}.get(value, f"Fixed threshold: {pipeline.thresholds_[value]:.2f}"),
        horizontal=True,
    )
    st.caption(f"Frozen threshold: {pipeline.thresholds_[choice]:.6f}")
    values = {
        "age": age,
        "gender": gender,
        "height": height,
        "weight": weight,
        "ap_hi": ap_hi,
        "ap_lo": ap_lo,
        "cholesterol": cholesterol,
        "gluc": glucose,
        "smoke": smoking,
        "alco": alcohol,
        "active": active,
    }
    validation_warnings = validate_heart_inputs(values)
    for warning in validation_warnings:
        st.warning(warning)
    if st.button("Estimate", type="primary"):
        if validation_warnings:
            st.error("Prediction blocked. Correct the highlighted input values first.")
            return
        result = score_heart_input(pipeline, values, choice)
        st.metric("Estimated heart-disease risk probability", f"{result['probability']:.1%}")
        st.write(f"Chosen threshold: **{result['threshold']:.6f}**")
        st.write(f"Predicted class: **{result['predicted_class']}**")
        st.caption("The model score is uncalibrated and is not a clinical assessment.")


# Streamlit's script runner executes the file as __main__; ordinary imports stay lightweight.
if __name__ == "__main__":
    _main()
