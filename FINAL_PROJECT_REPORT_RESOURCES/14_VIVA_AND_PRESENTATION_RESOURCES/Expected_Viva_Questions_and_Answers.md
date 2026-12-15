# Expected Viva Questions and Answers

## What does the system do?

The project is a local Streamlit educational demonstration of heart-disease and diabetes classification. It combines saved machine-learning pipelines with offline experiment scripts, fixed configuration files, dataset provenance and saved evaluation evidence. It does not implement patient registration, a relational database, a REST API or clinical deployment.

## Which heart model does the UI use?

The heart branch of app.py calls selected_heart_paths(). Because models/heart_paper_selected.json exists, the active artifact is PaperHeartPaRSEL, not models/heart_pipeline.joblib. The pointer verifies the artifact SHA-256 and confines both artifact and card paths to models/heart_paper_models. Its base learners are PAC, Ridge, SGD and XGBoost; Random-Forest RFE follows saved numeric scaling and one-hot encoding. A project implementation of true binary LogitBoost combines the four base scores. The current threshold is fixed_0.50.

## How does stacking avoid fitting the meta learner on in-sample base scores?

The heart estimator builds a four-column out-of-fold matrix with group-isolated fold-local transforms. Its meta learner fits on those OOF scores. Diabetes also uses OOF scoring but internal folds are stratified rather than grouped.

## Is the diabetes meta learner true LogitBoost?

No. It is GradientBoostingClassifier with logistic loss. Only the selected heart stack uses the project’s true Newton/IRLS LogitBoost implementation.

## Why use several base learners?

They expose different inductive biases: regularized linear margins and nonlinear boosted trees. Diversity is a design rationale; benefit must be verified within the same protocol.

## What is leakage?

Information from evaluation rows influences fitted transforms, selection or thresholds. Some historical protocol experiments intentionally test leaky reduction and must be labelled as such.

## Why report precision and recall?

They distinguish false-positive and false-negative behavior, particularly when diabetes has a minority positive class.

## Does screening threshold guarantee 90% recall?

No. The name describes threshold selection on validation data, not a promise on a new cohort.

## How is heart input validated?

Height, weight and blood pressures have explicit plausibility bounds; diastolic must be less than systolic. Warnings block Estimate.

## Why is there no ER diagram?

There is no relational database or persistent patient entity model in this implementation.

## Can a legacy confusion matrix describe the selected heart model?

No. Artifact identity, threshold and holdout partition differ.

## Is the paper’s 98% reproduced?

The user’s approximate 76% figure is not the current selected heart configuration measurement: its saved card records approximately 73.30%. The legacy pipeline has a different threshold and partition, and the clinical UCI extension is another task. Neither 97% abstract accuracy nor a table-specific 98% claim establishes a controlled comparison with the available implementation. Dataset identity, label definition, feature panel, split unit, preprocessing order and model-selection procedure must match before a numerical improvement or degradation can be attributed to the algorithm.

## Why does outer grouping not solve all diabetes OOF leakage?

The deployed FinalPaRSEL internal splitter is StratifiedKFold; repeated predictor tuples can still cross those internal folds even though the outer test boundary is grouped.

## Are scores clinical probabilities?

They are uncalibrated model scores. The UI explicitly warns that the tool is educational and is not a medical diagnosis.

## What changed during report generation?

Only the new report folder and ZIP were written. Existing code, data, model binaries and experiment ledgers were read without retraining or tuning.

## What should be improved next?

Verify source snapshots, group internal diabetes folds, evaluate calibration using training-only validation and conduct independent cohort validation as future work.
