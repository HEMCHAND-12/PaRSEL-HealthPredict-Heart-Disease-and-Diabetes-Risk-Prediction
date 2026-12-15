# Technical Viva Questions

## Which heart model does the UI use?

The heart branch of app.py calls selected_heart_paths(). Because models/heart_paper_selected.json exists, the active artifact is PaperHeartPaRSEL, not models/heart_pipeline.joblib. The pointer verifies the artifact SHA-256 and confines both artifact and card paths to models/heart_paper_models. Its base learners are PAC, Ridge, SGD and XGBoost; Random-Forest RFE follows saved numeric scaling and one-hot encoding. A project implementation of true binary LogitBoost combines the four base scores. The current threshold is fixed_0.50.

## How does stacking avoid fitting the meta learner on in-sample base scores?

The heart estimator builds a four-column out-of-fold matrix with group-isolated fold-local transforms. Its meta learner fits on those OOF scores. Diabetes also uses OOF scoring but internal folds are stratified rather than grouped.

## What is leakage?

Information from evaluation rows influences fitted transforms, selection or thresholds. Some historical protocol experiments intentionally test leaky reduction and must be labelled as such.

## How is heart input validated?

Height, weight and blood pressures have explicit plausibility bounds; diastolic must be less than systolic. Warnings block Estimate.

## Why is there no ER diagram?

There is no relational database or persistent patient entity model in this implementation.

## Can a legacy confusion matrix describe the selected heart model?

No. Artifact identity, threshold and holdout partition differ.

## Why does outer grouping not solve all diabetes OOF leakage?

The deployed FinalPaRSEL internal splitter is StratifiedKFold; repeated predictor tuples can still cross those internal folds even though the outer test boundary is grouped.
