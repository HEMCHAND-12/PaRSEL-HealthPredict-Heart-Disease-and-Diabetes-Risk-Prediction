# Presentation Slide Content

## Slide 1: Title and objective

Use the proposed title and add team details.

## Slide 2: Problem and scope

Build and explain an educational software system that accepts the feature sets used by two saved public-data classifiers, applies the corresponding frozen preprocessing and ensemble, and displays a traceable score and class. The engineering problem includes imbalance handling in diabetes, mixed numerical and categorical inputs, leakage-aware model selection, and consistent UI-to-model encoding. It does not establish prospective clinical effectiveness.

## Slide 3: Dataset evidence

Insert Dataset_Statistics and Class_Distribution.

## Slide 4: Architecture

Insert System_Architecture and explain online/offline boundaries.

## Slide 5: Current heart ensemble

The heart branch of app.py calls selected_heart_paths(). Because models/heart_paper_selected.json exists, the active artifact is PaperHeartPaRSEL, not models/heart_pipeline.joblib. The pointer verifies the artifact SHA-256 and confines both artifact and card paths to models/heart_paper_models. Its base learners are PAC, Ridge, SGD and XGBoost; Random-Forest RFE follows saved numeric scaling and one-hot encoding. A project implementation of true binary LogitBoost combines the four base scores. The current threshold is fixed_0.50.

## Slide 6: Diabetes method

The diabetes branch loads models/final_model.joblib. Its FinalPaRSEL estimator trains four base learners with SMOTE within each out-of-fold training partition. Continuous features receive train-fitted IQR clipping; the linear-model path is scaled and the XGBoost path is unscaled. Categoricals use ordinal encoding. Its meta learner is GradientBoostingClassifier(loss="log_loss", n_estimators=100), described as a LogitBoost-style surrogate rather than canonical LogitBoost. The deployed max-F1 and screening thresholds were selected on an internal validation partition and are frozen in the saved artifact.

## Slide 7: Preprocessing

Insert the preprocessing pipeline; explain fitted boundaries.

## Slide 8: Application demonstration

Show actual form and prediction screenshots.

## Slide 9: Evaluation

Use the canonical metric table and correctly scoped matrices.

## Slide 10: Comparison and limitations

The user’s approximate 76% figure is not the current selected heart configuration measurement: its saved card records approximately 73.30%. The legacy pipeline has a different threshold and partition, and the clinical UCI extension is another task. Neither 97% abstract accuracy nor a table-specific 98% claim establishes a controlled comparison with the available implementation. Dataset identity, label definition, feature panel, split unit, preprocessing order and model-selection procedure must match before a numerical improvement or degradation can be attributed to the algorithm.

## Slide 11: Future work

Future work could verify the exact base-paper dataset and author implementation, group internal diabetes OOF partitions by identical predictors, validate category codebooks, calibrate scores using training-only validation, add independent contemporary cohorts and evaluate fairness across documented groups. These items are proposals; none was implemented by this resource-generation task.

## Slide 12: Conclusion

The project delivers an inspectable educational prediction system with a working inference interface and multiple auditable experiment tracks. Its central technical result is the integration of saved transforms, four base learners, a task-specific meta learner and explicit output thresholds. The report’s evidence boundaries distinguish the active heart stack, historical pipelines and separate clinical extensions. Further claims require better data provenance, matched protocols and independent validation.
