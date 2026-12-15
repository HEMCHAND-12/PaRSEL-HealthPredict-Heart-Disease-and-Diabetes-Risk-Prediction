# PaRSEL-Based Educational Heart Disease and Diabetes Prediction System

B.Tech final-year technical report draft. Generated from existing implementation and evidence on 11 December 2026. Team and institutional front matter must be completed by the authors.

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


# Chapter 2: Literature Survey

## Base Paper Summary

Verified base-paper identity: A. Noor, N. Javaid, N. Alrajeh, B. Mansoor, A. Khaqan and S. H. Bouk, IEEE Access 11, 116026–116045 (2023), DOI 10.1109/ACCESS.2023.3325681. The institutional abstract supports the four-base-learner stacking design, LogitBoost, feature reduction and oversampling. It reports 97% accuracy and 98% ROC-AUC. The requested 98% accuracy comparison requires a specific full-paper table; the local configuration notes refer to Table 12 but its exact dataset snapshot is unverified. [Verified institutional record](https://digitalcommons.odu.edu/cybersecurity-pubs/2/).

## Literature Survey

This is a focused evidence-based survey, not an exhaustive systematic review. The verified PaRSEL article is the principal reference; its methodological relationship is summarized in Base_Paper_Summary.md. UCI Heart Disease supplies a documented independent clinical data source, while OpenML dataset 37 establishes native Pima provenance. These sources address different needs: ensemble design, cohort definition and dataset identity. The implemented repository contributes a user interface and auditable experiment infrastructure around those ideas.

The report deliberately does not compare unrelated papers by headline accuracy because cohort and protocol differences dominate interpretation.

## Existing System

The reference design is an offline PaRSEL stacking approach. For the verified bibliographic and abstract-level account, see Base_Paper_Summary.md. The local repository additionally contains older heart-pipeline and diabetes-surrogate implementations; these should be described as historical project variants rather than literature baselines.

## Limitations of Existing System

The exact base-paper snapshot and executable author pipeline were not supplied. Therefore reproducibility of its table-specific claims cannot be established. These are limitations of the available evidence, not proof of a flaw in the published study. Within the local legacy system, an older heart card and a surrogate meta learner can also cause confusion if not tied to their own artifacts.

## Research Gap

The tractable project gap is deployment transparency and reproducibility: translating an ensemble concept into a runnable form while preserving feature schemas, transformation boundaries and result provenance. A separate open question is generalization across dataset snapshots and hospitals. Existing code investigates this through grouped evaluation and independent UCI cohorts, without establishing clinical reliability.

## Proposed System

The heart branch of app.py calls selected_heart_paths(). Because models/heart_paper_selected.json exists, the active artifact is PaperHeartPaRSEL, not models/heart_pipeline.joblib. The pointer verifies the artifact SHA-256 and confines both artifact and card paths to models/heart_paper_models. Its base learners are PAC, Ridge, SGD and XGBoost; Random-Forest RFE follows saved numeric scaling and one-hot encoding. A project implementation of true binary LogitBoost combines the four base scores. The current threshold is fixed_0.50.

The diabetes branch loads models/final_model.joblib. Its FinalPaRSEL estimator trains four base learners with SMOTE within each out-of-fold training partition. Continuous features receive train-fitted IQR clipping; the linear-model path is scaled and the XGBoost path is unscaled. Categoricals use ordinal encoding. Its meta learner is GradientBoostingClassifier(loss="log_loss", n_estimators=100), described as a LogitBoost-style surrogate rather than canonical LogitBoost. The deployed max-F1 and screening thresholds were selected on an internal validation partition and are frozen in the saved artifact.

The word proposed in this report refers to this implemented student system, not planned features.

## Advantages of Proposed System

Verified practical advantages are readable input labels, an educational warning, heart plausibility checks, integrity verification for the selected heart artifact and the ability to reuse frozen pipelines. The evidence ledger supports traceable reporting. No advantage in clinical outcomes or matched-protocol predictive performance is established.


# Chapter 3: System Analysis

## Hardware Requirements

The delivered application uses CPU inference. A Python-capable workstation, local disk for model files and a browser are required. No measured minimum RAM or CPU requirement is established. Existing experiment configurations impose 600-second standalone and 1,800-second stacking fit limits with 2 GiB RSS for specified extension fits; these are execution budgets rather than proven application hardware minima. A GPU is not required by the demonstrated inference path.

## Software Requirements

The project metadata declares Python >=3.11. requirements.txt records a specific reproduction environment, including scikit-learn, imbalanced-learn, XGBoost and Streamlit. Model cards record Python 3.14.4 and package versions from serialization time. Package availability for a different Python release is not guaranteed. Use the supplied environment for inference; do not claim the pinned environment has been tested across operating systems.

## Functional Requirements

FR1: Select heart or diabetes. FR2: Enter the relevant feature schema. FR3: Convert readable labels to saved codes. FR4: Verify and load the selected heart artifact. FR5: Display frozen threshold choices supported by that artifact. FR6: Block implausible heart inputs. FR7: Return the score, threshold and binary class. FR8: Display the educational notice. Offline experiment and reporting workflows are separate from these runtime requirements.

## Non Functional Requirements

Traceability is supported by JSON cards and checksums. Reproducibility is supported by fixed configurations and seeds. Input consistency is supported by explicit feature order and mappings. Usability is supported by labelled widgets and units. Clinical calibration, concurrency load limits, accessibility conformance, authentication and service-level availability have not been demonstrated and must remain unverified.

## Technologies Used

Python implements all inference and experiment code. pandas and NumPy represent tables and score matrices. scikit-learn supplies transformations, linear classifiers and feature reduction. imbalanced-learn supplies SMOTE and other standard samplers. XGBoost provides the nonlinear base learner. Streamlit supplies the local UI. joblib serializes fitted objects. JSON/CSV provide configuration and evidence persistence. matplotlib produces this report’s figures.

## Libraries and Dependencies

See the copied requirements.txt for exact declarations. pyproject.toml has an empty dependencies array, so installing the package metadata alone does not install the runtime stack. The requirements file pins most direct packages but allows Streamlit >=1.41,<2.0. Model cards include joblib, which is a transitive dependency rather than a direct line in requirements.txt. Version compatibility matters when loading pickles.

## Feasibility Study

Technical feasibility is supported by the presence of loadable saved pipelines and a local Streamlit interface. Operational feasibility is suitable for supervised academic demonstration with explicit input schemas. Financial feasibility has no recorded cost study; open-source libraries and local CPU execution reduce service dependencies but do not prove zero cost. Clinical and institutional deployment feasibility remains outside the evidence.


# Chapter 4: System Design

## System Design Explanation

The project is a local Streamlit educational demonstration of heart-disease and diabetes classification. It combines saved machine-learning pipelines with offline experiment scripts, fixed configuration files, dataset provenance and saved evaluation evidence. It does not implement patient registration, a relational database, a REST API or clinical deployment.

The heart branch of app.py calls selected_heart_paths(). Because models/heart_paper_selected.json exists, the active artifact is PaperHeartPaRSEL, not models/heart_pipeline.joblib. The pointer verifies the artifact SHA-256 and confines both artifact and card paths to models/heart_paper_models. Its base learners are PAC, Ridge, SGD and XGBoost; Random-Forest RFE follows saved numeric scaling and one-hot encoding. A project implementation of true binary LogitBoost combines the four base scores. The current threshold is fixed_0.50.

The diabetes branch loads models/final_model.joblib. Its FinalPaRSEL estimator trains four base learners with SMOTE within each out-of-fold training partition. Continuous features receive train-fitted IQR clipping; the linear-model path is scaled and the XGBoost path is unscaled. Categoricals use ordinal encoding. Its meta learner is GradientBoostingClassifier(loss="log_loss", n_estimators=100), described as a LogitBoost-style surrogate rather than canonical LogitBoost. The deployed max-F1 and screening thresholds were selected on an internal validation partition and are frozen in the saved artifact.

## Architecture Explanation

The online application loads an already-fitted pipeline and never fits on a user submission. The offline development layer holds source data, split manifests, candidate configurations and append-only ledgers. This separation is central to interpreting results: the newest experiment winner is not automatically the UI model. The pointer, rather than file modification time or highest score, determines the heart UI artifact.

There are three distinct reporting scopes: current heart configuration metrics recorded in its model card and tuning ledger; legacy heart pipeline scores saved for 14,000 rows; and diabetes deployment scores saved for 20,001 rows. The current heart card describes a training-only deterministic packaged refit whose earlier configuration was assessed on 14,001 held-out rows. Its recorded metrics do not constitute a new assessment of the serialized refit. A confusion matrix for the legacy pipeline cannot be attached to the current model.

## UML Diagrams Explanation

The editable SVG and Mermaid files describe actual modules, user actions, control flow and class composition. Use-case, sequence, class, component and deployment figures are compact relationship views; they are not claimed to be formally validated UML metamodel exports. DFD levels decompose inference from context to saved transformations. No ER diagram is applicable because the implementation has no relational database.

## Module Descriptions

app.py owns encoding, plausibility validation, artifact selection and output rendering. paper_heart_model.py implements the selected heart estimator. final_model.py implements the deployed diabetes stack. heart_track.py supplies heart preprocessing and legacy inference. logitboost.py implements binary Newton/IRLS boosting. run_experiments.py supplies base learners, preprocessing and shared metrics. training_search.py implements fixed grouped candidate search. heart_extension.py and heart_models_v2.py implement separately scoped clinical evaluation. The complete per-script inventory is under supporting resources.

![Application architecture](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/System_Architecture.png)

Figure 20. Application architecture. Arrows describe implemented control or data flow.

![Implemented PaRSEL system and evidence boundary](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Proposed_System_Architecture.png)

Figure 21. Implemented PaRSEL system and evidence boundary. Offline training is existing project functionality and was not executed for this package.

![Existing development-to-demonstration workflow](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Complete_Project_Workflow.png)

Figure 22. Existing development-to-demonstration workflow. Arrows describe implemented control or data flow.

![Runtime processing blocks](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/System_Block_Diagram.png)

Figure 23. Runtime processing blocks. Arrows describe implemented control or data flow.

![Current heart stack: inference architecture](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Model_Architecture.png)

Figure 24. Current heart stack: inference architecture. Current heart model only. Diabetes instead uses SMOTE and a GradientBoostingClassifier meta learner.

![DFD level 0: inference context](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Data_Flow_Diagram_Level_0.png)

Figure 25. DFD level 0: inference context. Arrows describe implemented control or data flow.

![DFD level 1: input-to-output decomposition](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Data_Flow_Diagram_Level_1.png)

Figure 26. DFD level 1: input-to-output decomposition. Arrows describe implemented control or data flow.

![DFD level 2: heart scoring process](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Data_Flow_Diagram_Level_2.png)

Figure 27. DFD level 2: heart scoring process. Arrows describe implemented control or data flow.

![Use cases supported by the demo](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Use_Case_Diagram.png)

Figure 28. Use cases supported by the demo. Use-case relationship view; no registration, clinician role or patient database exists.

![Inference interaction sequence](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Sequence_Diagram.png)

Figure 29. Inference interaction sequence. Numbered interaction view; heart validation blocks invalid input before scoring.

![Heart UI activity and validation branch](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Activity_Diagram.png)

Figure 30. Heart UI activity and validation branch. Arrows describe implemented control or data flow.

![Implemented estimator relationships](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Class_Diagram.png)

Figure 31. Implemented estimator relationships. Composition relationships from actual Python classes; layout is a compact class relationship view.

![Project implementation components](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Component_Diagram.png)

Figure 32. Project implementation components. Arrows describe implemented control or data flow.

![Local deployment supported by the repository](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Deployment_Diagram.png)

Figure 33. Local deployment supported by the repository. Documented local deployment; no verified cloud, REST API or database service is added.

![Current heart stacking algorithm: existing training logic](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Algorithm_Flowchart.png)

Figure 34. Current heart stacking algorithm: existing training logic. Training is explained from source only; this generator never invokes fit.


# Chapter 5: Methodology

## Dataset Description

The package profiles every locally available dataset, including the two app CSVs, native Pima, and four UCI site files. Dataset_Statistics.csv reports raw rows, columns, null cells, duplicate rows and binary outcome counts. Cardio contains an id field that is not a predictor. Its raw age is stored in days and is converted to years for the app. The diabetes CSV has categorical gender and smoking history plus six numeric/binary predictors.

The clinical UCI extension is separate from the eleven-input app. Cleveland provides development records, Hungary is an earlier independent cohort, and the later native-v2 search assesses the pooled Swiss/VA cohorts once. Native-v2 permits twelve non-angiographic predictors, excludes ca and the target from predictors, and uses a twelve-candidate fixed budget. Its saved summary reports 249 correct predictions among 323 pooled external records for the selected CatBoost model and balanced accuracy 0.6624. The external positive-class fraction is 0.8173; it is descriptive, not an externally fitted baseline. The training-majority constant class is 0 and scores 0.1827 on that external cohort. These values must not be advertised as app accuracy.

Dataset_Sample.csv intentionally contains grouped counts rather than individual health records.

## Feature Descriptions

Heart inputs: age in years, coded gender, height in cm, weight in kg, systolic and diastolic blood pressure in mmHg, cholesterol and glucose categories, smoking, alcohol use and physical activity. Diabetes inputs: gender, smoking history, age, hypertension, heart_disease, BMI, HbA1c_level and blood_glucose_level. The latter two retain dataset units without an independently verified measurement codebook. UCI fields describe a different clinical feature panel and angiographic outcome. Dataset_Attributes.csv enumerates raw schemas and observed ranges. No association plot should be interpreted as causal feature importance.

## Data Preprocessing Explanation

For the selected heart configuration, identical raw predictor tuples define grouped folds. Preprocessing, RFE and balancing are fitted within the fitting side of each fold. Out-of-fold scores form an n-by-4 meta-feature matrix; true LogitBoost is trained on that matrix. Full training data then fit the final preprocessing and base learners. At inference, saved transforms generate the four-score vector and the meta learner returns the positive-class score. The exact-balance ProWRAS path is explicitly a project re-implementation. No claim of author-code equivalence follows.

The diabetes branch loads models/final_model.joblib. Its FinalPaRSEL estimator trains four base learners with SMOTE within each out-of-fold training partition. Continuous features receive train-fitted IQR clipping; the linear-model path is scaled and the XGBoost path is unscaled. Categoricals use ordinal encoding. Its meta learner is GradientBoostingClassifier(loss="log_loss", n_estimators=100), described as a LogitBoost-style surrogate rather than canonical LogitBoost. The deployed max-F1 and screening thresholds were selected on an internal validation partition and are frozen in the saved artifact.

HeartPreprocessor uses 1.5-IQR clipping, median numeric imputation, StandardScaler, most-frequent categorical imputation and dense one-hot encoding with unknown-category tolerance. These fitted objects are reused at inference. Some historical protocol experiments deliberately fit a reducer on full data; their filenames and status must remain distinct from leakage-controlled training.

## Training Testing Methodology

There are three distinct reporting scopes: current heart configuration metrics recorded in its model card and tuning ledger; legacy heart pipeline scores saved for 14,000 rows; and diabetes deployment scores saved for 20,001 rows. The current heart card describes a training-only deterministic packaged refit whose earlier configuration was assessed on 14,001 held-out rows. Its recorded metrics do not constitute a new assessment of the serialized refit. A confusion matrix for the legacy pipeline cannot be attached to the current model.

The current heart configuration has 55,999 training and 14,001 assessment rows under a grouped split. Diabetes deployment uses 79,999 training and 20,001 test rows retaining source duplicates in the paper-faithful grouped outer partition. Its internal stack uses StratifiedKFold, not StratifiedGroupKFold, so the outer grouped boundary does not guarantee duplicate-predictor isolation within every internal OOF fold. Legacy cardio uses a stratified 56,000/14,000 split. Deduplicated diabetes experiments use additional distinct partitions and are not the deployed diabetes artifact.

![Available datasets and cohort sizes](../05_DATASET_AND_PREPROCESSING/Dataset_Distribution.png)

Figure 1. Available datasets and cohort sizes. Log scale accommodates distinct dataset sizes; cohorts remain separate.

![Class balance of application datasets](../05_DATASET_AND_PREPROCESSING/Class_Distribution.png)

Figure 2. Class balance of application datasets. Diabetes has a much smaller positive class than cardio.

![Raw cardiovascular feature distributions](../05_DATASET_AND_PREPROCESSING/Feature_Distribution.png)

Figure 3. Raw cardiovascular feature distributions. Extreme raw blood-pressure values are retained; no data were edited.

![Cardiovascular numeric-code correlations](../05_DATASET_AND_PREPROCESSING/Feature_Correlation_Heatmap.png)

Figure 4. Cardiovascular numeric-code correlations. Categorical-code correlations are descriptive and do not imply ordinal or causal relationships.

![Observed missing cells by dataset](../05_DATASET_AND_PREPROCESSING/Missing_Values_Analysis.png)

Figure 5. Observed missing cells by dataset. Missing markers in UCI files are parsed as nulls; zero-valued Pima measurements are not counted as nulls.

![Distinct partitions used by saved model tracks](../05_DATASET_AND_PREPROCESSING/Training_Testing_Split.png)

Figure 6. Distinct partitions used by saved model tracks. Do not substitute one track’s holdout for another.

![Saved cardiovascular clipping transformation](../05_DATASET_AND_PREPROCESSING/Data_Before_and_After_Preprocessing.png)

Figure 7. Saved cardiovascular clipping transformation. Demonstrates the frozen transform only; clipping parameters were not fitted again.

![Current heart preprocessing boundary](../05_DATASET_AND_PREPROCESSING/Data_Preprocessing_Pipeline.png)

Figure 35. Current heart preprocessing boundary. Arrows describe implemented control or data flow.

## Table 3

# Dataset Statistics

Calculated directly from data/*.csv and the four original UCI processed files; UCI num > 0 is the binary target.

| dataset | rows | columns | missing_cells | exact_duplicate_rows | class_0 | class_1 |
| --- | --- | --- | --- | --- | --- | --- |
| cardio | 70000 | 13 | 0 | 0 | 35021 | 34979 |
| diabetes | 100000 | 9 | 0 | 3854 | 91500 | 8500 |
| pima | 768 | 9 | 0 | 0 | 500 | 268 |
| uci_cleveland | 303 | 14 | 6 | 0 | 164 | 139 |
| uci_hungarian | 294 | 14 | 782 | 1 | 188 | 106 |
| uci_switzerland | 123 | 14 | 273 | 0 | 8 | 115 |
| uci_va | 200 | 14 | 698 | 1 | 51 | 149 |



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


# Chapter 7: Testing and Results

## Evaluation Methodology

There are three distinct reporting scopes: current heart configuration metrics recorded in its model card and tuning ledger; legacy heart pipeline scores saved for 14,000 rows; and diabetes deployment scores saved for 20,001 rows. The current heart card describes a training-only deterministic packaged refit whose earlier configuration was assessed on 14,001 held-out rows. Its recorded metrics do not constitute a new assessment of the serialized refit. A confusion matrix for the legacy pipeline cannot be attached to the current model.

Saved probabilities are thresholded at their corresponding frozen max-F1 values. Labels and scores are sufficient to reconstruct confusion matrices, ROC and PR curves. The current-heart card supports its recorded summary metrics only. We do not rescore a holdout or infer its missing confusion matrix. Scores-only copies omit clinical feature rows.

## Performance Analysis

Use Performance_Metrics.csv as the canonical numeric summary. The two reconstructed confusion matrices, their row-normalized variants, class-wise F1 and precision–recall curves show different aspects of classifier behavior. A large negative class can increase diabetes accuracy while positive recall remains lower. Cross-task figures are descriptive and do not establish that one algorithm is superior.

The user’s approximate 76% figure is not the current selected heart configuration measurement: its saved card records approximately 73.30%. The legacy pipeline has a different threshold and partition, and the clinical UCI extension is another task. Neither 97% abstract accuracy nor a table-specific 98% claim establishes a controlled comparison with the available implementation. Dataset identity, label definition, feature panel, split unit, preprocessing order and model-selection procedure must match before a numerical improvement or degradation can be attributed to the algorithm.

## Error Analysis

For the legacy heart pipeline and deployed diabetes, false positives and false negatives are exactly the off-diagonal entries of the exported confusion matrices. Review class 1 recall to discuss missed positive records and precision to discuss positive predictions that disagree with the label. Existing data do not reveal causal explanations for these errors. Current-heart individual errors cannot be reconstructed from its summary metrics. No fabricated patient narratives are included.

## Results Interpretation

There are three distinct reporting scopes: current heart configuration metrics recorded in its model card and tuning ledger; legacy heart pipeline scores saved for 14,000 rows; and diabetes deployment scores saved for 20,001 rows. The current heart card describes a training-only deterministic packaged refit whose earlier configuration was assessed on 14,001 held-out rows. Its recorded metrics do not constitute a new assessment of the serialized refit. A confusion matrix for the legacy pipeline cannot be attached to the current model.

The returned scores are uncalibrated and are not medical diagnoses. Public dataset provenance is stronger for native Pima and UCI cohorts than for the two large app CSV snapshots. Cardiovascular raw records include implausible pressures and body measurements. Numeric gender labels in the cardio UI are inferred and not authenticated by an original codebook. Identical-predictor grouping reduces a leakage route but cannot establish patient-level independence without patient identifiers. Historical exploratory and intentionally leaky protocol results must not be presented as clean deployment estimates.

## Base Paper vs Implemented System

The user’s approximate 76% figure is not the current selected heart configuration measurement: its saved card records approximately 73.30%. The legacy pipeline has a different threshold and partition, and the clinical UCI extension is another task. Neither 97% abstract accuracy nor a table-specific 98% claim establishes a controlled comparison with the available implementation. Dataset identity, label definition, feature panel, split unit, preprocessing order and model-selection procedure must match before a numerical improvement or degradation can be attributed to the algorithm.

The verified base-paper reference is in 02_LITERATURE_SURVEY/Base_Paper_Summary.md. Current heart implements true LogitBoost, whereas deployed diabetes uses a gradient-boosting surrogate. Local ProWRAS variants must be labelled re-implementations. Differences in source cohorts and fitting order prevent a controlled accuracy comparison.

## Comparative Analysis

The comparison tables separate method, data provenance, software capabilities and available evaluation evidence. They do not turn a lack of access to the base paper’s code into a negative finding about its algorithm. Current heart, legacy heart, diabetes and UCI external clinical evaluation remain separate rows or scopes. Quantitative paper-versus-project bar charts are omitted because the experimental conditions are not matched.

## Screenshot Explanations

Screenshots, when present, are captured from the running local Streamlit application with synthetic demonstration inputs. They are not mockups and are not held-out evaluations. Screen captures are stored at a 300-DPI metadata setting without claiming an increase in browser pixel resolution. Each prediction screenshot must be interpreted with its model selector and threshold. Dataset preview, experiment execution screens and a dashboard are not implemented app pages.

## Sample Input Output

Use synthetic demonstration values rather than export individual health records. Heart example: age 50, gender Woman, height 165 cm, weight 70 kg, pressure 120/80, cholesterol Normal, glucose Normal, smoking No, alcohol No and active No. Diabetes example: Female, age 45, No hypertension, No heart disease, No Info smoking, BMI 27, HbA1c 5.5 and glucose 120. Actual scores are captured in Demo_Predictions.csv after inference; no expected probability is invented.

## Functional Testing Report

The existing tests/test_app.py checks module import behavior, helper-to-pipeline consistency, visible label encoding, cardiovascular bounds and invalid values, default threshold handling and artifact-pointer checksum enforcement. The selected test command disables pytest cache and bytecode writes. The raw outcome is in supporting Functional_Test_Output.txt. A passing unit test is not evidence of a medical effect or prospective predictive validity.

## Experimental Results

There are three distinct reporting scopes: current heart configuration metrics recorded in its model card and tuning ledger; legacy heart pipeline scores saved for 14,000 rows; and diabetes deployment scores saved for 20,001 rows. The current heart card describes a training-only deterministic packaged refit whose earlier configuration was assessed on 14,001 held-out rows. Its recorded metrics do not constitute a new assessment of the serialized refit. A confusion matrix for the legacy pipeline cannot be attached to the current model.

The clinical UCI extension is separate from the eleven-input app. Cleveland provides development records, Hungary is an earlier independent cohort, and the later native-v2 search assesses the pooled Swiss/VA cohorts once. Native-v2 permits twelve non-angiographic predictors, excludes ca and the target from predictors, and uses a twelve-candidate fixed budget. Its saved summary reports 249 correct predictions among 323 pooled external records for the selected CatBoost model and balanced accuracy 0.6624. The external positive-class fraction is 0.8173; it is descriptive, not an externally fitted baseline. The training-majority constant class is 0 and scores 0.1827 on that external cohort. These values must not be advertised as app accuracy.

## Results and Discussion

The project successfully integrates mixed-type inputs, preprocessing, a four-learner stack and a local interface with frozen decision thresholds. Its value lies in the complete software path and the ability to trace claims to artifacts and ledgers. Saved prediction evidence enables reproducible error analysis; the remaining gaps include calibration, matched base-paper replication and clinical generalization.

The returned scores are uncalibrated and are not medical diagnoses. Public dataset provenance is stronger for native Pima and UCI cohorts than for the two large app CSV snapshots. Cardiovascular raw records include implausible pressures and body measurements. Numeric gender labels in the cardio UI are inferred and not authenticated by an original codebook. Identical-predictor grouping reduces a leakage route but cannot establish patient-level independence without patient identifiers. Historical exploratory and intentionally leaky protocol results must not be presented as clean deployment estimates.

## Overall Performance Summary

The canonical standard evaluation summary is 07_PERFORMANCE_AND_EVALUATION/Performance_Metrics.csv. Pair it with the appropriate confusion matrix and threshold. Use architecture and workflow figures as the primary technical narrative. A single accuracy value does not summarize model identity, imbalance, external cohort shift or UI functionality.

## System Strengths

Concrete strengths include two saved task-specific pipelines, explicit input labels, cardiovascular plausibility checks, current-heart artifact integrity verification, preserved dataset partitions, fixed experiment specifications and separately scoped external cohorts. The package also makes unsupported claims visible rather than filling gaps with estimates.

## Project Achievements

The code implements online inference for both tasks and offline experimentation infrastructure. The heart stack contains a true LogitBoost implementation with saved training loss. Diabetes integrates fold-local preprocessing and SMOTE with four base learners. Provenance files identify native Pima and UCI cohorts. These are verified implementation achievements; publication novelty and clinical readiness are not established.

## Practical Applications

The system supports academic demonstration, technical review, comparative algorithm teaching and reproducibility exercises. Separate UCI cohorts support study of domain shift. Any patient-facing use would require a different validation and operational process; no such deployment is evidenced.

## Limitations

The returned scores are uncalibrated and are not medical diagnoses. Public dataset provenance is stronger for native Pima and UCI cohorts than for the two large app CSV snapshots. Cardiovascular raw records include implausible pressures and body measurements. Numeric gender labels in the cardio UI are inferred and not authenticated by an original codebook. Identical-predictor grouping reduces a leakage route but cannot establish patient-level independence without patient identifiers. Historical exploratory and intentionally leaky protocol results must not be presented as clean deployment estimates.

The user’s approximate 76% figure is not the current selected heart configuration measurement: its saved card records approximately 73.30%. The legacy pipeline has a different threshold and partition, and the clinical UCI extension is another task. Neither 97% abstract accuracy nor a table-specific 98% claim establishes a controlled comparison with the available implementation. Dataset identity, label definition, feature panel, split unit, preprocessing order and model-selection procedure must match before a numerical improvement or degradation can be attributed to the algorithm.

![Diabetes deployed: confusion matrix](../07_PERFORMANCE_AND_EVALUATION/Diabetes_Confusion_Matrix.png)

Figure 8. Diabetes deployed: confusion matrix. Frozen threshold = 0.586495; n = 20001.

![Diabetes deployed: normalized confusion matrix](../07_PERFORMANCE_AND_EVALUATION/Diabetes_Normalized_Confusion_Matrix.png)

Figure 9. Diabetes deployed: normalized confusion matrix. Frozen threshold = 0.586495; n = 20001.

![Heart legacy pipeline: confusion matrix](../07_PERFORMANCE_AND_EVALUATION/Confusion_Matrix.png)

Figure 10. Heart legacy pipeline: confusion matrix. Frozen threshold = 0.369733; n = 14000.

![Heart legacy pipeline: normalized confusion matrix](../07_PERFORMANCE_AND_EVALUATION/Normalized_Confusion_Matrix.png)

Figure 11. Heart legacy pipeline: normalized confusion matrix. Frozen threshold = 0.369733; n = 14000.

![ROC curves for saved prediction evidence](../07_PERFORMANCE_AND_EVALUATION/ROC_Curve.png)

Figure 12. ROC curves for saved prediction evidence. Distinct datasets are shown descriptively; this is not a head-to-head model benchmark.

![Precision–recall curves from saved predictions](../07_PERFORMANCE_AND_EVALUATION/Precision_Recall_Curve.png)

Figure 13. Precision–recall curves from saved predictions. Average precision is the step-weighted AP definition, not trapezoidal PR area.

![Positive-class quality at frozen thresholds](../07_PERFORMANCE_AND_EVALUATION/Precision_Recall_F1Score.png)

Figure 14. Positive-class quality at frozen thresholds. Use precision and recall together to explain false alarms and missed positives.

![Class-wise F1 scores](../07_PERFORMANCE_AND_EVALUATION/Class_Wise_Performance.png)

Figure 15. Class-wise F1 scores. Class-specific F1 reveals asymmetric errors without relying on overall accuracy.

![Saved probability-score distributions](../07_PERFORMANCE_AND_EVALUATION/Prediction_Distribution.png)

Figure 16. Saved probability-score distributions. Scores are uncalibrated; the threshold produces a class decision.

![Prediction outcomes within each saved holdout](../07_PERFORMANCE_AND_EVALUATION/Correct_vs_Incorrect_Predictions.png)

Figure 17. Prediction outcomes within each saved holdout. Record counts have different denominators across tracks.

![Saved current-heart LogitBoost training loss](../07_PERFORMANCE_AND_EVALUATION/Meta_Learner_Training_Loss.png)

Figure 18. Saved current-heart LogitBoost training loss. Training loss on OOF meta-features is not held-out or validation loss.

![Historical fit durations with different work scopes](../07_PERFORMANCE_AND_EVALUATION/Execution_Time_Analysis.png)

Figure 19. Historical fit durations with different work scopes. Durations are descriptive historical measurements; no hardware-normalized speed claim is made.

![Evidence-backed capability comparison](../08_COMPARATIVE_ANALYSIS/System_Capabilities_Comparison.png)

Figure 36. Evidence-backed capability comparison. Unknown paper capabilities remain unknown rather than being scored as absent.

## Table 5

# Performance Metrics

Metrics are proportions in [0,1]. Current heart card and legacy heart predictions describe different artifacts and partitions.

| assessment | scope | test_rows | threshold | accuracy | precision | recall | f1 | roc_auc | average_precision | balanced_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diabetes deployed | recomputed from existing saved scores | 20001 | 0.5864952594197529 | 0.9694515274236288 | 0.9689922480620154 | 0.6617647058823529 | 0.7864383082838169 | 0.9709521176920578 | 0.85637447392162 | 0.8298988001298546 |
| Heart legacy pipeline | recomputed from existing saved scores | 14000 | 0.3697332228393231 | 0.7052857142857143 | 0.6707520228462637 | 0.8057461406518011 | 0.7320779220779221 | 0.7878264919433444 | 0.7679316754077494 | 0.7053430874589673 |
| Heart currently selected configuration | historical configuration measurement; packaged refit not re-evaluated | 14001 | 0.5 | 0.7330190700664239 | 0.7734138972809668 | 0.6586620926243568 | 0.7114404817044928 | 0.799329738335233 | nan | nan |



# Chapter 8: Conclusion and Future Scope

## Conclusion

The project delivers an inspectable educational prediction system with a working inference interface and multiple auditable experiment tracks. Its central technical result is the integration of saved transforms, four base learners, a task-specific meta learner and explicit output thresholds. The report’s evidence boundaries distinguish the active heart stack, historical pipelines and separate clinical extensions. Further claims require better data provenance, matched protocols and independent validation.

## Future Scope

Future work could verify the exact base-paper dataset and author implementation, group internal diabetes OOF partitions by identical predictors, validate category codebooks, calibrate scores using training-only validation, add independent contemporary cohorts and evaluate fairness across documented groups. These items are proposals; none was implemented by this resource-generation task.

## Recommended Enhancements

Prioritize provenance receipts and explicit model-to-evaluation linkage, then address internal diabetes grouping and score calibration. Consider accessible error messages, structured inference logs without health identifiers, and prospective performance monitoring only after a deployment scope has been approved. Do not tune on previously observed external labels.

## Potential Real World Applications

With appropriate future validation, such a system could become part of a supervised screening research platform or educational clinical-data tool. The current artifact supports learning and demonstration only. No treatment recommendation, regulatory authorization or hospital integration is claimed.


# References

[1] A. Noor, N. Javaid, N. Alrajeh, B. Mansoor, A. Khaqan, and S. H. Bouk, “Heart Disease Prediction Using Stacking Model With Balancing Techniques and Dimensionality Reduction,” IEEE Access, vol. 11, pp. 116026–116045, 2023. DOI: [10.1109/ACCESS.2023.3325681](https://doi.org/10.1109/ACCESS.2023.3325681). Verified through the [ODU institutional record](https://digitalcommons.odu.edu/cybersecurity-pubs/2/), accessed 11 December 2026.

[2] A. Janosi, W. Steinbrunn, M. Pfisterer and R. Detrano, “Heart Disease,” UCI Machine Learning Repository, 1989. DOI: [10.24432/C52P4X](https://doi.org/10.24432/C52P4X). [Repository](https://archive.ics.uci.edu/dataset/45/heart+disease). Accessed 11 December 2026; CC BY 4.0.

[3] OpenML, “diabetes,” dataset 37, version 1. [Metadata](https://www.openml.org/api/v1/json/data/37). Local provenance records the exact source, checksums and native conversion. Repository reference; no invented article citation.

The provenance of the large cardio and diabetes CSV snapshots is not independently established by a local original publisher receipt. Do not cite UCI Heart Disease as the source of cardio_train.csv.


## Interpretation of the saved meta-training loss

The saved current-heart meta-training loss is non-monotonic and rises over later iterations. This observed trace does not establish optimization convergence or validation improvement. It was retained exactly as stored, without retraining or correction. The figure describes the meta-training OOF matrix rather than a test-set trajectory.

# Appendix: Actual Application Evidence

These are actual UI captures with synthetic values. They are demonstrations rather than medical or held-out evaluation results.

![Actual default heart interface with synthetic default values.](../09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Application_Home_Page.png)

Actual default heart interface with synthetic default values.

![Current heart model prediction for synthetic default values; fixed 0.50 threshold.](../09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Prediction_Output_01.png)

Current heart model prediction for synthetic default values; fixed 0.50 threshold.

![Synthetic heart input with pressure 160/95; no label or correctness claim.](../09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Prediction_Output_02.png)

Synthetic heart input with pressure 160/95; no label or correctness claim.

![Actual validation blocking for synthetic invalid diastolic pressure.](../09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Sample_Test_Cases.png)

Actual validation blocking for synthetic invalid diastolic pressure.

![Actual diabetes interface before estimation; synthetic defaults.](../09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Input_Interface.png)

Actual diabetes interface before estimation; synthetic defaults.

![Deployed diabetes model with synthetic defaults and frozen max-F1 threshold.](../09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Prediction_Output_03.png)

Deployed diabetes model with synthetic defaults and frozen max-F1 threshold.

# Functional Testing Report

12 existing application tests passed (one dependency deprecation warning); no fitting was invoked. Five additional result rows in Test_Cases.csv cover three synthetic inferences, invalid heart pressure and the existing test result. All passed. Screenshot captures show actual Streamlit execution. Tests establish software behavior only, not predictive or clinical validity. See supporting Functional_Test_Output.txt for the exact pytest output.

# Test Cases

Executed synthetic-input helper checks and existing application tests; all observed statuses are recorded.

| test | expected | observed | status |
| --- | --- | --- | --- |
| Heart synthetic default | Score in [0,1]; decision equals score >= threshold | {'probability': 0.1503382694296753, 'threshold': 0.5, 'predicted_class': 0, 'threshold_name': 'fixed_0.50'} | PASS |
| Heart synthetic higher pressure | Score in [0,1]; decision equals score >= threshold | {'probability': 0.9963297970624068, 'threshold': 0.5, 'predicted_class': 1, 'threshold_name': 'fixed_0.50'} | PASS |
| Diabetes synthetic default | Score in [0,1]; decision equals score >= threshold | {'probability': 0.0008910164669311492, 'threshold': 0.5864952594197529, 'predicted_class': 0, 'threshold_name': 'max_f1'} | PASS |
| Invalid heart pressure | Nonempty warnings; source blocks UI estimate | Diastolic blood pressure must be between 30 and 150 mmHg.; Diastolic blood pressure must be lower than systolic blood pressure. | PASS |
| Existing application tests | 12 tests pass | 12 passed, 1 warning in 4.84s | PASS |

# Demo Predictions

Actual saved-model inference on explicitly synthetic values; ground-truth labels do not exist.

| example | input_json | probability | threshold | predicted_class | threshold_name | ground_truth | purpose |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Heart synthetic default | {"age": 50.0, "gender": "Woman", "height": 165.0, "weight": 70.0, "ap_hi": 120.0, "ap_lo": 80.0, "cholesterol": "Normal", "gluc": "Normal", "smoke": "No", "alco": "No", "active": "No"} | 0.1503382694296753 | 0.5 | 0 | fixed_0.50 | Unavailable: synthetic example | UI/function demonstration, not evaluation |
| Heart synthetic higher pressure | {"age": 50.0, "gender": "Woman", "height": 165.0, "weight": 70.0, "ap_hi": 160.0, "ap_lo": 95.0, "cholesterol": "Normal", "gluc": "Normal", "smoke": "No", "alco": "No", "active": "No"} | 0.9963297970624068 | 0.5 | 1 | fixed_0.50 | Unavailable: synthetic example | UI/function demonstration, not evaluation |
| Diabetes synthetic default | {"gender": "Female", "smoking_history": "No Info", "age": 45.0, "hypertension": "No", "heart_disease": "No", "bmi": 27.0, "HbA1c_level": 5.5, "blood_glucose_level": 120.0} | 0.0008910164669311492 | 0.5864952594197529 | 0 | max_f1 | Unavailable: synthetic example | UI/function demonstration, not evaluation |
