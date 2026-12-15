# Exact demonstration inputs

## Case 01: Heart disease risk

```json
{
  "age": 53.07597535934291,
  "gender": "Woman",
  "height": 155.0,
  "weight": 59.5,
  "ap_hi": 120.0,
  "ap_lo": 85.0,
  "cholesterol": "Normal",
  "gluc": "Normal",
  "smoke": "No",
  "alco": "No",
  "active": "Yes"
}
```

Output: `{"probability": 0.29947005045400515, "threshold": 0.5, "predicted_class": 0, "threshold_name": "fixed_0.50"}`; expected validation behavior: Unknown: fixture contains no outcome labels.

## Case 02: Heart disease risk

```json
{
  "age": 57.71663244353183,
  "gender": "Woman",
  "height": 160.0,
  "weight": 59.0,
  "ap_hi": 130.0,
  "ap_lo": 90.0,
  "cholesterol": "Normal",
  "gluc": "Normal",
  "smoke": "No",
  "alco": "No",
  "active": "Yes"
}
```

Output: `{"probability": 0.5888966065396273, "threshold": 0.5, "predicted_class": 1, "threshold_name": "fixed_0.50"}`; expected validation behavior: Unknown: fixture contains no outcome labels.

## Case 03: Heart disease risk

```json
{
  "age": 41.42094455852156,
  "gender": "Man",
  "height": 175.0,
  "weight": 88.0,
  "ap_hi": 120.0,
  "ap_lo": 80.0,
  "cholesterol": "Above normal",
  "gluc": "Normal",
  "smoke": "No",
  "alco": "No",
  "active": "Yes"
}
```

Output: `{"probability": 0.447041793967568, "threshold": 0.5, "predicted_class": 0, "threshold_name": "fixed_0.50"}`; expected validation behavior: Unknown: fixture contains no outcome labels.

## Case 04: Diabetes risk

```json
{
  "gender": "Male",
  "age": 28.0,
  "hypertension": "No",
  "heart_disease": "No",
  "smoking_history": "never",
  "bmi": 23.0,
  "HbA1c_level": 5.0,
  "blood_glucose_level": 100.0
}
```

Output: `{"probability": 0.0007099389933069179, "threshold": 0.5864952594197529, "predicted_class": 0, "threshold_name": "max_f1"}`; expected validation behavior: Unknown: no independently measured outcome.

## Case 05: Diabetes risk

```json
{
  "gender": "Female",
  "age": 65.0,
  "hypertension": "Yes",
  "heart_disease": "Yes",
  "smoking_history": "former",
  "bmi": 35.0,
  "HbA1c_level": 8.5,
  "blood_glucose_level": 250.0
}
```

Output: `{"probability": 0.9977255080053812, "threshold": 0.5864952594197529, "predicted_class": 1, "threshold_name": "max_f1"}`; expected validation behavior: Unknown: no independently measured outcome.

## Case 06: Heart disease risk

```json
{
  "age": 53.07597535934291,
  "gender": "Woman",
  "height": 155.0,
  "weight": 59.5,
  "ap_hi": 120.0,
  "ap_lo": 120.0,
  "cholesterol": "Normal",
  "gluc": "Normal",
  "smoke": "No",
  "alco": "No",
  "active": "Yes"
}
```

Output: `null`; expected validation behavior: Prediction blocked.
