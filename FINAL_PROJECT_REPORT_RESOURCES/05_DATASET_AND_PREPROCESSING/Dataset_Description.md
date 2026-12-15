# Dataset Description

The package profiles every locally available dataset, including the two app CSVs, native Pima, and four UCI site files. Dataset_Statistics.csv reports raw rows, columns, null cells, duplicate rows and binary outcome counts. Cardio contains an id field that is not a predictor. Its raw age is stored in days and is converted to years for the app. The diabetes CSV has categorical gender and smoking history plus six numeric/binary predictors.

The clinical UCI extension is separate from the eleven-input app. Cleveland provides development records, Hungary is an earlier independent cohort, and the later native-v2 search assesses the pooled Swiss/VA cohorts once. Native-v2 permits twelve non-angiographic predictors, excludes ca and the target from predictors, and uses a twelve-candidate fixed budget. Its saved summary reports 249 correct predictions among 323 pooled external records for the selected CatBoost model and balanced accuracy 0.6624. The external positive-class fraction is 0.8173; it is descriptive, not an externally fitted baseline. The training-majority constant class is 0 and scores 0.1827 on that external cohort. These values must not be advertised as app accuracy.

Dataset_Sample.csv intentionally contains grouped counts rather than individual health records.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.
