# Viva questions and answers

1. What runs the interface? Python Streamlit; one process serves the web interface and inference on local port 8501.
2. Are you training during the demo? No. Existing joblib artifacts are loaded; predict_proba generates scores.
3. Which heart model is used? The artifact selected by models/heart_paper_selected.json, with its SHA-256 verified by app.py. The fallback pipeline is not selected while the pointer exists.
4. What does class 1 mean? The positive-class probability meets or exceeds the selected frozen threshold.
5. Is the percentage diagnostic confidence? No. The application explicitly reports an uncalibrated model score.
6. How are thresholds chosen? They are already saved. The selected heart default is fixed 0.50; diabetes has validation max-F1 and recall-oriented alternatives. This execution did not tune them.
7. What constitutes a passing test here? A genuine UI response agrees with the saved scoring function, or the invalid pair is blocked as implemented. It does not establish accuracy.
8. Why no accuracy from these examples? Their independently established outcome labels are unavailable; five demonstrations cannot establish generalization.
9. What invalid input was demonstrated? Equal systolic and diastolic pressure; the app warns and blocks Estimate.
10. Are datasets needed to predict? No; artifacts, cards and imported project modules are needed. A heart fixture supplies reproducible example inputs.
11. Are the two models identical? No. Their model cards specify different saved implementations and input schemas. The heart card describes true LogitBoost; diabetes describes a GradientBoostingClassifier meta learner in a LogitBoost-style stack.
12. What are the main limitations? Uncalibrated scores, no clinical assessment, inferred heart gender-code labels, and no diagnostic correctness evaluation in this execution.
