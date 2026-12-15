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
