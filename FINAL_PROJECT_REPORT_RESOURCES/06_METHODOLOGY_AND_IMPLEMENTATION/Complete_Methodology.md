# Complete Methodology

The project is a local Streamlit educational demonstration of heart-disease and diabetes classification. It combines saved machine-learning pipelines with offline experiment scripts, fixed configuration files, dataset provenance and saved evaluation evidence. It does not implement patient registration, a relational database, a REST API or clinical deployment.

For the selected heart configuration, identical raw predictor tuples define grouped folds. Preprocessing, RFE and balancing are fitted within the fitting side of each fold. Out-of-fold scores form an n-by-4 meta-feature matrix; true LogitBoost is trained on that matrix. Full training data then fit the final preprocessing and base learners. At inference, saved transforms generate the four-score vector and the meta learner returns the positive-class score. The exact-balance ProWRAS path is explicitly a project re-implementation. No claim of author-code equivalence follows.

The diabetes branch loads models/final_model.joblib. Its FinalPaRSEL estimator trains four base learners with SMOTE within each out-of-fold training partition. Continuous features receive train-fitted IQR clipping; the linear-model path is scaled and the XGBoost path is unscaled. Categoricals use ordinal encoding. Its meta learner is GradientBoostingClassifier(loss="log_loss", n_estimators=100), described as a LogitBoost-style surrogate rather than canonical LogitBoost. The deployed max-F1 and screening thresholds were selected on an internal validation partition and are frozen in the saved artifact.

At run time the user chooses a task, enters the required fields, and requests an estimate. app.py performs readable-label encoding, constructs the ordered DataFrame, invokes predict_proba, applies a saved threshold and renders the result. Heart plausibility warnings block scoring. No inference call updates the model.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.
