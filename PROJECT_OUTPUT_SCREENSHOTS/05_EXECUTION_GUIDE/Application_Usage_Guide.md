# Application usage

1. Open http://127.0.0.1:8501 and read the educational-use notice.
2. Choose Heart disease risk or Diabetes risk. Heart is the default.
3. Enter the exact numeric and category values from Sample_Input_Output.md. Heart requires eleven inputs, diabetes eight. Numeric controls display two decimal places even when the underlying supplied value has more precision.
4. Keep the default decision threshold for reproducing the recorded outputs. Heart uses fixed_0.50 (0.5). Diabetes defaults to max_f1 (0.5864952594197529); the separate screening option uses 0.10890595368473201. The screening option is exposed by the UI but was not part of the five recorded predictions.
5. Click Estimate. Read the positive-class probability, chosen threshold and predicted class. Class 1 means score >= threshold; class 0 means score < threshold. Probability is not certainty of correctness. Scores are uncalibrated and are not clinical assessments.
6. Change inputs and click Estimate again. Changing controls triggers Streamlit reruns and can clear output; this is normal existing behavior.
7. To demonstrate rejection, set heart systolic and diastolic pressure both to 120. The warning appears and Estimate blocks prediction. Restore valid pressure before continuing.

Heart labels map Woman/Man to 1/2; Normal/Above normal/Well above normal to 1/2/3; No/Yes to 0/1. Heart age is years, height cm, weight kg and blood pressure mmHg. Diabetes age is years and BMI kg/m²; HbA1c/glucose retain the dataset's recorded units. Diabetes categorical choices and numeric bounds come from its saved card. No file-upload, batch prediction, downloadable result dashboard or history panel exists in this interface.
