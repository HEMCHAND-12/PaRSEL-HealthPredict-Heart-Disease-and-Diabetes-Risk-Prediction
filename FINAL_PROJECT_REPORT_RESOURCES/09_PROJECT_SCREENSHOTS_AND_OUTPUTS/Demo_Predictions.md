# Demo Predictions

Actual saved-model inference on explicitly synthetic values; ground-truth labels do not exist.

| example | input_json | probability | threshold | predicted_class | threshold_name | ground_truth | purpose |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Heart synthetic default | {"age": 50.0, "gender": "Woman", "height": 165.0, "weight": 70.0, "ap_hi": 120.0, "ap_lo": 80.0, "cholesterol": "Normal", "gluc": "Normal", "smoke": "No", "alco": "No", "active": "No"} | 0.1503382694296753 | 0.5 | 0 | fixed_0.50 | Unavailable: synthetic example | UI/function demonstration, not evaluation |
| Heart synthetic higher pressure | {"age": 50.0, "gender": "Woman", "height": 165.0, "weight": 70.0, "ap_hi": 160.0, "ap_lo": 95.0, "cholesterol": "Normal", "gluc": "Normal", "smoke": "No", "alco": "No", "active": "No"} | 0.9963297970624068 | 0.5 | 1 | fixed_0.50 | Unavailable: synthetic example | UI/function demonstration, not evaluation |
| Diabetes synthetic default | {"gender": "Female", "smoking_history": "No Info", "age": 45.0, "hypertension": "No", "heart_disease": "No", "bmi": 27.0, "HbA1c_level": 5.5, "blood_glucose_level": 120.0} | 0.0008910164669311492 | 0.5864952594197529 | 0 | max_f1 | Unavailable: synthetic example | UI/function demonstration, not evaluation |
