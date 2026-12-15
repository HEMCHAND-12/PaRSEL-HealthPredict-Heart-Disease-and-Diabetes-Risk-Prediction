# Actual inputs and outputs

| Case | Model | Positive-class probability | Class | Functional status |
|---|---|---|---|---|
| 1 | Heart disease risk | 29.9470050454% | 0 | PASS |
| 2 | Heart disease risk | 58.8896606540% | 1 | PASS |
| 3 | Heart disease risk | 44.7041793968% | 0 | PASS |
| 4 | Diabetes risk | 0.0709938993% | 0 | PASS |
| 5 | Diabetes risk | 99.7725508005% | 1 | PASS |
| 6 | Heart disease risk | Blocked | None | PASS |


## Case 01

Source: splits/heart_cardio_demo_test_rows.csv data row 1. Expected: Unknown: fixture contains no outcome labels.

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

Actual result: `{"probability": 0.29947005045400515, "threshold": 0.5, "predicted_class": 0, "threshold_name": "fixed_0.50"}`.

Measured scoring time: 0.05721959200002402 seconds. Browser response time (including screenshot overhead): 2.337 seconds.

## Case 02

Source: splits/heart_cardio_demo_test_rows.csv data row 2. Expected: Unknown: fixture contains no outcome labels.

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

Actual result: `{"probability": 0.5888966065396273, "threshold": 0.5, "predicted_class": 1, "threshold_name": "fixed_0.50"}`.

Measured scoring time: 0.019233718999998928 seconds. Browser response time (including screenshot overhead): 2.411 seconds.

## Case 03

Source: splits/heart_cardio_demo_test_rows.csv data row 3. Expected: Unknown: fixture contains no outcome labels.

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

Actual result: `{"probability": 0.447041793967568, "threshold": 0.5, "predicted_class": 0, "threshold_name": "fixed_0.50"}`.

Measured scoring time: 0.018872771000019384 seconds. Browser response time (including screenshot overhead): 1.818 seconds.

## Case 04

Source: Constructed valid demonstration profile. Expected: Unknown: no independently measured outcome.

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

Actual result: `{"probability": 0.0007099389933069179, "threshold": 0.5864952594197529, "predicted_class": 0, "threshold_name": "max_f1"}`.

Measured scoring time: 0.022507113000017398 seconds. Browser response time (including screenshot overhead): 1.758 seconds.

## Case 05

Source: Constructed valid demonstration profile. Expected: Unknown: no independently measured outcome.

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

Actual result: `{"probability": 0.9977255080053812, "threshold": 0.5864952594197529, "predicted_class": 1, "threshold_name": "max_f1"}`.

Measured scoring time: 0.023772598999983074 seconds. Browser response time (including screenshot overhead): 4.299 seconds.

## Case 06

Source: Case 01 with diastolic pressure equal to systolic pressure. Expected: Prediction blocked.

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

Actual result: `null`.

Measured scoring time: None seconds. Browser response time (including screenshot overhead): 1.284 seconds.
