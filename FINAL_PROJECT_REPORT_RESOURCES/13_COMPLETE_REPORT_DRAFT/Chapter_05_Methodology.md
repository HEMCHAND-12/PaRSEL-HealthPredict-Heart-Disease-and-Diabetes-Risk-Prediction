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

