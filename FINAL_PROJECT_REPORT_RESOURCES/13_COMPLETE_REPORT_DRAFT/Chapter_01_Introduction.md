# Chapter 1: Introduction

## Abstract

The project is a local Streamlit educational demonstration of heart-disease and diabetes classification. It combines saved machine-learning pipelines with offline experiment scripts, fixed configuration files, dataset provenance and saved evaluation evidence. It does not implement patient registration, a relational database, a REST API or clinical deployment.

The heart branch of app.py calls selected_heart_paths(). Because models/heart_paper_selected.json exists, the active artifact is PaperHeartPaRSEL, not models/heart_pipeline.joblib. The pointer verifies the artifact SHA-256 and confines both artifact and card paths to models/heart_paper_models. Its base learners are PAC, Ridge, SGD and XGBoost; Random-Forest RFE follows saved numeric scaling and one-hot encoding. A project implementation of true binary LogitBoost combines the four base scores. The current threshold is fixed_0.50.

The diabetes branch loads models/final_model.joblib. Its FinalPaRSEL estimator trains four base learners with SMOTE within each out-of-fold training partition. Continuous features receive train-fitted IQR clipping; the linear-model path is scaled and the XGBoost path is unscaled. Categoricals use ordinal encoding. Its meta learner is GradientBoostingClassifier(loss="log_loss", n_estimators=100), described as a LogitBoost-style surrogate rather than canonical LogitBoost. The deployed max-F1 and screening thresholds were selected on an internal validation partition and are frozen in the saved artifact.

The report examines architecture, preprocessing, ensemble integration and traceable evaluation rather than treating one aggregate score as the project outcome. The implemented interface supports readable input labels, saved threshold selection and cardiovascular plausibility checks. Existing datasets and scores support descriptive analysis without retraining. The returned scores are uncalibrated and are not medical diagnoses. Public dataset provenance is stronger for native Pima and UCI cohorts than for the two large app CSV snapshots. Cardiovascular raw records include implausible pressures and body measurements. Numeric gender labels in the cardio UI are inferred and not authenticated by an original codebook. Identical-predictor grouping reduces a leakage route but cannot establish patient-level independence without patient identifiers. Historical exploratory and intentionally leaky protocol results must not be presented as clean deployment estimates.

## Introduction

The project is a local Streamlit educational demonstration of heart-disease and diabetes classification. It combines saved machine-learning pipelines with offline experiment scripts, fixed configuration files, dataset provenance and saved evaluation evidence. It does not implement patient registration, a relational database, a REST API or clinical deployment.

Tabular prediction systems require more than a fitted classifier. They must preserve feature order and units, isolate fitted transforms from evaluation data, identify the model actually used by the interface, and explain the decision threshold. This project exposes those concerns in one reproducible Python workspace.

The heart branch of app.py calls selected_heart_paths(). Because models/heart_paper_selected.json exists, the active artifact is PaperHeartPaRSEL, not models/heart_pipeline.joblib. The pointer verifies the artifact SHA-256 and confines both artifact and card paths to models/heart_paper_models. Its base learners are PAC, Ridge, SGD and XGBoost; Random-Forest RFE follows saved numeric scaling and one-hot encoding. A project implementation of true binary LogitBoost combines the four base scores. The current threshold is fixed_0.50.

The diabetes branch loads models/final_model.joblib. Its FinalPaRSEL estimator trains four base learners with SMOTE within each out-of-fold training partition. Continuous features receive train-fitted IQR clipping; the linear-model path is scaled and the XGBoost path is unscaled. Categoricals use ordinal encoding. Its meta learner is GradientBoostingClassifier(loss="log_loss", n_estimators=100), described as a LogitBoost-style surrogate rather than canonical LogitBoost. The deployed max-F1 and screening thresholds were selected on an internal validation partition and are frozen in the saved artifact.

## Problem Statement

Build and explain an educational software system that accepts the feature sets used by two saved public-data classifiers, applies the corresponding frozen preprocessing and ensemble, and displays a traceable score and class. The engineering problem includes imbalance handling in diabetes, mixed numerical and categorical inputs, leakage-aware model selection, and consistent UI-to-model encoding. It does not establish prospective clinical effectiveness.

## Project Objectives

1. Provide one interface for two distinct prediction tasks.
2. Reuse serialized preprocessing and classifiers with their original feature schemas.
3. Integrate four complementary base learners and a meta learner.
4. Preserve fixed thresholds, model identity and historical result provenance.
5. Explain errors and class imbalance using saved prediction evidence.
6. Prevent implausible cardiovascular submissions and display educational-use notices.

## Motivation

An ensemble demonstration is useful only if users can understand how inputs become outputs and which evidence supports the output. The project makes this connection visible through an interactive form, model cards, fixed configurations and saved ledgers. Comparing its true heart LogitBoost implementation with the diabetes surrogate also offers a concrete lesson in implementation fidelity.

## Scope of Project

The project is a local Streamlit educational demonstration of heart-disease and diabetes classification. It combines saved machine-learning pipelines with offline experiment scripts, fixed configuration files, dataset provenance and saved evaluation evidence. It does not implement patient registration, a relational database, a REST API or clinical deployment.

Included: local inference, threshold selection where the saved model supports it, plausibility warnings for heart input, historical experiment analysis, dataset profiling and separate UCI/Pima benchmark investigation. Excluded from demonstrated scope: prospective patient validation, hospital integration, automatic treatment advice and model updates.

## Project Applications

Supported application: classroom demonstration of ensemble classification, input encoding, preprocessing and model evaluation. The code can also support reproducibility exercises and comparison of historical experimental protocols. Hospital decision support would require separate governance, calibration and external validation; it is a future possibility, not a delivered capability.

## Key Contributions

The implemented engineering contributions are a dual-task Streamlit interface; frozen, serializable pipelines; a verified heart artifact pointer; explicit differentiation of true LogitBoost and its historical surrogate; configurable offline experiment tracking; and separately scoped clinical extensions. These are project contributions, not claims of a new published algorithm.
