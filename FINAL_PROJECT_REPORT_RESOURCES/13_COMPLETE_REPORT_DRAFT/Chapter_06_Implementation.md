# Chapter 6: Implementation

## Complete Methodology

The project is a local Streamlit educational demonstration of heart-disease and diabetes classification. It combines saved machine-learning pipelines with offline experiment scripts, fixed configuration files, dataset provenance and saved evaluation evidence. It does not implement patient registration, a relational database, a REST API or clinical deployment.

For the selected heart configuration, identical raw predictor tuples define grouped folds. Preprocessing, RFE and balancing are fitted within the fitting side of each fold. Out-of-fold scores form an n-by-4 meta-feature matrix; true LogitBoost is trained on that matrix. Full training data then fit the final preprocessing and base learners. At inference, saved transforms generate the four-score vector and the meta learner returns the positive-class score. The exact-balance ProWRAS path is explicitly a project re-implementation. No claim of author-code equivalence follows.

The diabetes branch loads models/final_model.joblib. Its FinalPaRSEL estimator trains four base learners with SMOTE within each out-of-fold training partition. Continuous features receive train-fitted IQR clipping; the linear-model path is scaled and the XGBoost path is unscaled. Categoricals use ordinal encoding. Its meta learner is GradientBoostingClassifier(loss="log_loss", n_estimators=100), described as a LogitBoost-style surrogate rather than canonical LogitBoost. The deployed max-F1 and screening thresholds were selected on an internal validation partition and are frozen in the saved artifact.

At run time the user chooses a task, enters the required fields, and requests an estimate. app.py performs readable-label encoding, constructs the ordered DataFrame, invokes predict_proba, applies a saved threshold and renders the result. Heart plausibility warnings block scoring. No inference call updates the model.

## Algorithm Explanation

PAC updates a linear decision function when a sample violates its margin. Ridge classification regularizes linear weights. SGD incrementally optimizes a linear objective; the selected heart candidate uses perceptron loss. XGBoost combines nonlinear trees. The heart stack uses their scores as four meta features, then applies true LogitBoost. RFE selects a subset through repeated random-forest ranking. These descriptions follow the configured estimators and do not imply all base scores are calibrated probabilities.

## Mathematical Formulations

For each numerical feature, IQR = Q3 − Q1 and the saved clip interval is [Q1 − 1.5 IQR, Q3 + 1.5 IQR]. Standardization uses z = (x − μ_train)/σ_train. For four base learners, the OOF meta row is Z_i = [s_PAC(x_i), s_Ridge(x_i), s_SGD(x_i), s_XGB(x_i)], with each score produced by a model that excluded that OOF row from fitting.

True binary LogitBoost in logitboost.py starts with F = 0 and p = sigmoid(2F). Each iteration computes w = max(p(1−p), ε), a clipped working response z = clip((y−p)/w, −4, 4), and a weighted regression tree h. It updates F ← F + (η/2)h. The final probability is sigmoid(2F). The stored implementation uses stable logaddexp for the logistic loss.

At a frozen threshold τ, ŷ = 1[s ≥ τ]. Accuracy = (TP+TN)/N; precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2TP/(2TP+FP+FN). Balanced accuracy = (TPR+TNR)/2. AP is a recall-increment weighted sum of precision; it differs from trapezoidal PR area. Undefined precision/recall denominators use zero_division=0 in exported classification reports.

## Model Training Methodology

For the selected heart configuration, identical raw predictor tuples define grouped folds. Preprocessing, RFE and balancing are fitted within the fitting side of each fold. Out-of-fold scores form an n-by-4 meta-feature matrix; true LogitBoost is trained on that matrix. Full training data then fit the final preprocessing and base learners. At inference, saved transforms generate the four-score vector and the meta learner returns the positive-class score. The exact-balance ProWRAS path is explicitly a project re-implementation. No claim of author-code equivalence follows.

The selected heart candidate uses 50 depth-1 LogitBoost trees and the exact candidate base parameters copied in its card. The artifact is a deterministic training-only refit of the selected configuration. Diabetes uses five-fold stratified OOF stacking and separate scaled/unscaled sampling paths. The source describes training, but no training or tuning was performed to generate these report resources.

## Model Testing Methodology

There are three distinct reporting scopes: current heart configuration metrics recorded in its model card and tuning ledger; legacy heart pipeline scores saved for 14,000 rows; and diabetes deployment scores saved for 20,001 rows. The current heart card describes a training-only deterministic packaged refit whose earlier configuration was assessed on 14,001 held-out rows. Its recorded metrics do not constitute a new assessment of the serialized refit. A confusion matrix for the legacy pipeline cannot be attached to the current model.

This package recalculates metrics from existing saved scores and frozen thresholds. It validates matrix totals and class-report consistency. Application tests exercise inference and encoding only; no model fit is part of the chosen test file. Timing charts use recorded durations, not a newly run training benchmark.

## Implementation Details

The heart branch of app.py calls selected_heart_paths(). Because models/heart_paper_selected.json exists, the active artifact is PaperHeartPaRSEL, not models/heart_pipeline.joblib. The pointer verifies the artifact SHA-256 and confines both artifact and card paths to models/heart_paper_models. Its base learners are PAC, Ridge, SGD and XGBoost; Random-Forest RFE follows saved numeric scaling and one-hot encoding. A project implementation of true binary LogitBoost combines the four base scores. The current threshold is fixed_0.50.

The diabetes branch loads models/final_model.joblib. Its FinalPaRSEL estimator trains four base learners with SMOTE within each out-of-fold training partition. Continuous features receive train-fitted IQR clipping; the linear-model path is scaled and the XGBoost path is unscaled. Categoricals use ordinal encoding. Its meta learner is GradientBoostingClassifier(loss="log_loss", n_estimators=100), described as a LogitBoost-style surrogate rather than canonical LogitBoost. The deployed max-F1 and screening thresholds were selected on an internal validation partition and are frozen in the saved artifact.

Heart gender maps Woman to 1 and Man to 2, with a source-uncertainty help message. Cholesterol/glucose map Normal/Above normal/Well above normal to 1/2/3. Binary visible controls map No/Yes to 0/1. The heart validation rules accept height 100–250 cm, weight 20–300 kg, systolic pressure 60–250 mmHg, diastolic pressure 30–150 mmHg and require diastolic < systolic.

## Module Wise Implementation

Follow the execution chain app.py → selected_heart_paths → joblib.load → score_heart_input → PaperHeartPaRSEL.predict_proba → saved HeartPreprocessor/RFE → four base estimators → LogitBoostClassifier. The diabetes chain app.py → score_input → Pipeline[parsel] → FinalPaRSEL → saved dual transforms → four base estimators → gradient-boosting meta learner. Supporting Module_Inventory.csv contains purposes, function names, classes and line counts for every script.

## Pseudocode

```text
select task
if heart: verify pointer location and SHA-256; load selected heart model and card
else: load saved diabetes pipeline and card
read widgets and encode categorical labels
if heart and plausibility warnings exist: show warnings and block Estimate
construct DataFrame in model feature order
score = saved_pipeline.predict_proba(row)[0, 1]
threshold = saved_thresholds[selected_option]
class = integer(score >= threshold)
display score, threshold, class and educational notice
```

Training pseudocode: create declared outer split; select candidates using training CV; construct fold-local OOF base scores; fit meta learner on OOF matrix; refit base transforms/models on training rows; assess held-out configuration once; save provenance. This describes existing source, not work performed here.

## Input Output Description

Input is one ordered pandas DataFrame with eleven heart or eight diabetes predictors. Visible labels are encoded before this boundary. Output from the score helper is a dictionary containing probability, threshold, predicted_class and threshold_name. Positive class 1 is the dataset’s positive outcome, not a prospective diagnosis. Current heart uses only fixed_0.50; diabetes offers max_f1 and recall_at_least_0.90. The validation-recall threshold name does not guarantee 90% recall on unseen cohorts.

## Technology Integration

Streamlit widgets feed pandas DataFrames to joblib-loaded sklearn-compatible objects. NumPy carries transformed arrays and OOF matrices. scikit-learn preprocessing, RFE and base estimators integrate with XGBoost and sampler adapters. JSON cards expose thresholds, candidate identity and provenance; CSV ledgers preserve metrics and failures. The UI invokes inference directly in the same Python process, without an intermediate API server.

## Project Execution Guide

From the original project root, use the existing environment:

```bash
source .venv/bin/activate
streamlit run app.py
```

Open the displayed local URL. Select a model, enter plausible values and click Estimate. The report package is documentation, not a full redistribution of the original data and model binaries. Do not run training, queue, tuning, fetch or cleanup commands to review this package. For report regeneration, use the documented supporting script from the original workspace.
