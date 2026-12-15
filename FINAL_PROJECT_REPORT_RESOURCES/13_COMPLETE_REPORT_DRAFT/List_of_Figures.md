# List of Figures

**Figure 1. Available datasets and cohort sizes**

Filename: `05_DATASET_AND_PREPROCESSING/Dataset_Distribution.png`. Recommended chapter: 5. Purpose: Log scale accommodates distinct dataset sizes; cohorts remain separate. Source: Dataset_Statistics.csv. Suggested caption: Available datasets and cohort sizes. Log scale accommodates distinct dataset sizes; cohorts remain separate.

**Figure 2. Class balance of application datasets**

Filename: `05_DATASET_AND_PREPROCESSING/Class_Distribution.png`. Recommended chapter: 5. Purpose: Diabetes has a much smaller positive class than cardio. Source: Original target columns. Suggested caption: Class balance of application datasets. Diabetes has a much smaller positive class than cardio.

**Figure 3. Raw cardiovascular feature distributions**

Filename: `05_DATASET_AND_PREPROCESSING/Feature_Distribution.png`. Recommended chapter: 5. Purpose: Extreme raw blood-pressure values are retained; no data were edited. Source: data/cardio_train.csv. Suggested caption: Raw cardiovascular feature distributions. Extreme raw blood-pressure values are retained; no data were edited.

**Figure 4. Cardiovascular numeric-code correlations**

Filename: `05_DATASET_AND_PREPROCESSING/Feature_Correlation_Heatmap.png`. Recommended chapter: 5. Purpose: Categorical-code correlations are descriptive and do not imply ordinal or causal relationships. Source: data/cardio_train.csv. Suggested caption: Cardiovascular numeric-code correlations. Categorical-code correlations are descriptive and do not imply ordinal or causal relationships.

**Figure 5. Observed missing cells by dataset**

Filename: `05_DATASET_AND_PREPROCESSING/Missing_Values_Analysis.png`. Recommended chapter: 5. Purpose: Missing markers in UCI files are parsed as nulls; zero-valued Pima measurements are not counted as nulls. Source: Dataset_Statistics.csv. Suggested caption: Observed missing cells by dataset. Missing markers in UCI files are parsed as nulls; zero-valued Pima measurements are not counted as nulls.

**Figure 6. Distinct partitions used by saved model tracks**

Filename: `05_DATASET_AND_PREPROCESSING/Training_Testing_Split.png`. Recommended chapter: 5. Purpose: Do not substitute one track’s holdout for another. Source: Model cards and tuning_results.csv. Suggested caption: Distinct partitions used by saved model tracks. Do not substitute one track’s holdout for another.

**Figure 7. Saved cardiovascular clipping transformation**

Filename: `05_DATASET_AND_PREPROCESSING/Data_Before_and_After_Preprocessing.png`. Recommended chapter: 5. Purpose: Demonstrates the frozen transform only; clipping parameters were not fitted again. Source: Current heart artifact bounds; existing heart training split. Suggested caption: Saved cardiovascular clipping transformation. Demonstrates the frozen transform only; clipping parameters were not fitted again.

**Figure 8. Diabetes deployed: confusion matrix**

Filename: `07_PERFORMANCE_AND_EVALUATION/Diabetes_Confusion_Matrix.png`. Recommended chapter: 7. Purpose: Frozen threshold = 0.586495; n = 20001. Source: results/final_model_test_predictions.csv. Suggested caption: Diabetes deployed: confusion matrix. Frozen threshold = 0.586495; n = 20001.

**Figure 9. Diabetes deployed: normalized confusion matrix**

Filename: `07_PERFORMANCE_AND_EVALUATION/Diabetes_Normalized_Confusion_Matrix.png`. Recommended chapter: 7. Purpose: Frozen threshold = 0.586495; n = 20001. Source: results/final_model_test_predictions.csv. Suggested caption: Diabetes deployed: normalized confusion matrix. Frozen threshold = 0.586495; n = 20001.

**Figure 10. Heart legacy pipeline: confusion matrix**

Filename: `07_PERFORMANCE_AND_EVALUATION/Confusion_Matrix.png`. Recommended chapter: 7. Purpose: Frozen threshold = 0.369733; n = 14000. Source: results/heart_model_test_predictions.csv. Suggested caption: Heart legacy pipeline: confusion matrix. Frozen threshold = 0.369733; n = 14000.

**Figure 11. Heart legacy pipeline: normalized confusion matrix**

Filename: `07_PERFORMANCE_AND_EVALUATION/Normalized_Confusion_Matrix.png`. Recommended chapter: 7. Purpose: Frozen threshold = 0.369733; n = 14000. Source: results/heart_model_test_predictions.csv. Suggested caption: Heart legacy pipeline: normalized confusion matrix. Frozen threshold = 0.369733; n = 14000.

**Figure 12. ROC curves for saved prediction evidence**

Filename: `07_PERFORMANCE_AND_EVALUATION/ROC_Curve.png`. Recommended chapter: 7. Purpose: Distinct datasets are shown descriptively; this is not a head-to-head model benchmark. Source: Scores-only CSV files in Evaluation_Source_Data. Suggested caption: ROC curves for saved prediction evidence. Distinct datasets are shown descriptively; this is not a head-to-head model benchmark.

**Figure 13. Precision–recall curves from saved predictions**

Filename: `07_PERFORMANCE_AND_EVALUATION/Precision_Recall_Curve.png`. Recommended chapter: 7. Purpose: Average precision is the step-weighted AP definition, not trapezoidal PR area. Source: Scores-only CSV files. Suggested caption: Precision–recall curves from saved predictions. Average precision is the step-weighted AP definition, not trapezoidal PR area.

**Figure 14. Positive-class quality at frozen thresholds**

Filename: `07_PERFORMANCE_AND_EVALUATION/Precision_Recall_F1Score.png`. Recommended chapter: 7. Purpose: Use precision and recall together to explain false alarms and missed positives. Source: Performance_Metrics.csv. Suggested caption: Positive-class quality at frozen thresholds. Use precision and recall together to explain false alarms and missed positives.

**Figure 15. Class-wise F1 scores**

Filename: `07_PERFORMANCE_AND_EVALUATION/Class_Wise_Performance.png`. Recommended chapter: 7. Purpose: Class-specific F1 reveals asymmetric errors without relying on overall accuracy. Source: Classification_Report.csv. Suggested caption: Class-wise F1 scores. Class-specific F1 reveals asymmetric errors without relying on overall accuracy.

**Figure 16. Saved probability-score distributions**

Filename: `07_PERFORMANCE_AND_EVALUATION/Prediction_Distribution.png`. Recommended chapter: 7. Purpose: Scores are uncalibrated; the threshold produces a class decision. Source: Scores-only CSV files. Suggested caption: Saved probability-score distributions. Scores are uncalibrated; the threshold produces a class decision.

**Figure 17. Prediction outcomes within each saved holdout**

Filename: `07_PERFORMANCE_AND_EVALUATION/Correct_vs_Incorrect_Predictions.png`. Recommended chapter: 7. Purpose: Record counts have different denominators across tracks. Source: Scores-only CSV files. Suggested caption: Prediction outcomes within each saved holdout. Record counts have different denominators across tracks.

**Figure 18. Saved current-heart LogitBoost training loss**

Filename: `07_PERFORMANCE_AND_EVALUATION/Meta_Learner_Training_Loss.png`. Recommended chapter: 7. Purpose: Training loss on OOF meta-features is not held-out or validation loss. Source: Serialized current heart meta_.train_loss_. Suggested caption: Saved current-heart LogitBoost training loss. Training loss on OOF meta-features is not held-out or validation loss.

**Figure 19. Historical fit durations with different work scopes**

Filename: `07_PERFORMANCE_AND_EVALUATION/Execution_Time_Analysis.png`. Recommended chapter: 7. Purpose: Durations are descriptive historical measurements; no hardware-normalized speed claim is made. Source: tuning_results.csv and final_model_card.json. Suggested caption: Historical fit durations with different work scopes. Durations are descriptive historical measurements; no hardware-normalized speed claim is made.

**Figure 20. Application architecture**

Filename: `04_SYSTEM_DESIGN_AND_ARCHITECTURE/System_Architecture.png`. Recommended chapter: 4. Purpose: Arrows describe implemented control or data flow. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: Application architecture. Arrows describe implemented control or data flow.

**Figure 21. Implemented PaRSEL system and evidence boundary**

Filename: `04_SYSTEM_DESIGN_AND_ARCHITECTURE/Proposed_System_Architecture.png`. Recommended chapter: 4. Purpose: Offline training is existing project functionality and was not executed for this package. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: Implemented PaRSEL system and evidence boundary. Offline training is existing project functionality and was not executed for this package.

**Figure 22. Existing development-to-demonstration workflow**

Filename: `04_SYSTEM_DESIGN_AND_ARCHITECTURE/Complete_Project_Workflow.png`. Recommended chapter: 4. Purpose: Arrows describe implemented control or data flow. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: Existing development-to-demonstration workflow. Arrows describe implemented control or data flow.

**Figure 23. Runtime processing blocks**

Filename: `04_SYSTEM_DESIGN_AND_ARCHITECTURE/System_Block_Diagram.png`. Recommended chapter: 4. Purpose: Arrows describe implemented control or data flow. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: Runtime processing blocks. Arrows describe implemented control or data flow.

**Figure 24. Current heart stack: inference architecture**

Filename: `04_SYSTEM_DESIGN_AND_ARCHITECTURE/Model_Architecture.png`. Recommended chapter: 4. Purpose: Current heart model only. Diabetes instead uses SMOTE and a GradientBoostingClassifier meta learner. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: Current heart stack: inference architecture. Current heart model only. Diabetes instead uses SMOTE and a GradientBoostingClassifier meta learner.

**Figure 25. DFD level 0: inference context**

Filename: `04_SYSTEM_DESIGN_AND_ARCHITECTURE/Data_Flow_Diagram_Level_0.png`. Recommended chapter: 4. Purpose: Arrows describe implemented control or data flow. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: DFD level 0: inference context. Arrows describe implemented control or data flow.

**Figure 26. DFD level 1: input-to-output decomposition**

Filename: `04_SYSTEM_DESIGN_AND_ARCHITECTURE/Data_Flow_Diagram_Level_1.png`. Recommended chapter: 4. Purpose: Arrows describe implemented control or data flow. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: DFD level 1: input-to-output decomposition. Arrows describe implemented control or data flow.

**Figure 27. DFD level 2: heart scoring process**

Filename: `04_SYSTEM_DESIGN_AND_ARCHITECTURE/Data_Flow_Diagram_Level_2.png`. Recommended chapter: 4. Purpose: Arrows describe implemented control or data flow. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: DFD level 2: heart scoring process. Arrows describe implemented control or data flow.

**Figure 28. Use cases supported by the demo**

Filename: `04_SYSTEM_DESIGN_AND_ARCHITECTURE/Use_Case_Diagram.png`. Recommended chapter: 4. Purpose: Use-case relationship view; no registration, clinician role or patient database exists. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: Use cases supported by the demo. Use-case relationship view; no registration, clinician role or patient database exists.

**Figure 29. Inference interaction sequence**

Filename: `04_SYSTEM_DESIGN_AND_ARCHITECTURE/Sequence_Diagram.png`. Recommended chapter: 4. Purpose: Numbered interaction view; heart validation blocks invalid input before scoring. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: Inference interaction sequence. Numbered interaction view; heart validation blocks invalid input before scoring.

**Figure 30. Heart UI activity and validation branch**

Filename: `04_SYSTEM_DESIGN_AND_ARCHITECTURE/Activity_Diagram.png`. Recommended chapter: 4. Purpose: Arrows describe implemented control or data flow. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: Heart UI activity and validation branch. Arrows describe implemented control or data flow.

**Figure 31. Implemented estimator relationships**

Filename: `04_SYSTEM_DESIGN_AND_ARCHITECTURE/Class_Diagram.png`. Recommended chapter: 4. Purpose: Composition relationships from actual Python classes; layout is a compact class relationship view. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: Implemented estimator relationships. Composition relationships from actual Python classes; layout is a compact class relationship view.

**Figure 32. Project implementation components**

Filename: `04_SYSTEM_DESIGN_AND_ARCHITECTURE/Component_Diagram.png`. Recommended chapter: 4. Purpose: Arrows describe implemented control or data flow. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: Project implementation components. Arrows describe implemented control or data flow.

**Figure 33. Local deployment supported by the repository**

Filename: `04_SYSTEM_DESIGN_AND_ARCHITECTURE/Deployment_Diagram.png`. Recommended chapter: 4. Purpose: Documented local deployment; no verified cloud, REST API or database service is added. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: Local deployment supported by the repository. Documented local deployment; no verified cloud, REST API or database service is added.

**Figure 34. Current heart stacking algorithm: existing training logic**

Filename: `04_SYSTEM_DESIGN_AND_ARCHITECTURE/Algorithm_Flowchart.png`. Recommended chapter: 4. Purpose: Training is explained from source only; this generator never invokes fit. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: Current heart stacking algorithm: existing training logic. Training is explained from source only; this generator never invokes fit.

**Figure 35. Current heart preprocessing boundary**

Filename: `05_DATASET_AND_PREPROCESSING/Data_Preprocessing_Pipeline.png`. Recommended chapter: 5. Purpose: Arrows describe implemented control or data flow. Source: app.py; scripts/paper_heart_model.py; scripts/final_model.py. Suggested caption: Current heart preprocessing boundary. Arrows describe implemented control or data flow.

**Figure 36. Evidence-backed capability comparison**

Filename: `08_COMPARATIVE_ANALYSIS/System_Capabilities_Comparison.png`. Recommended chapter: 7. Purpose: Unknown paper capabilities remain unknown rather than being scored as absent. Source: Feature_Comparison.csv. Suggested caption: Evidence-backed capability comparison. Unknown paper capabilities remain unknown rather than being scored as absent.

**Figure 37. Verified system delivery and evidence**

Filename: `10_RESULTS_AND_DISCUSSION/Results_Dashboard.png`. Recommended chapter: 7. Purpose: Implementation and evidence summary; no headline accuracy ranking. Source: Inspected app.py, model cards and dataset profiles. Suggested caption: Verified system delivery and evidence. Implementation and evidence summary; no headline accuracy ranking.

**Figure 38. Project technical summary**

Filename: `10_RESULTS_AND_DISCUSSION/Project_Summary_Infographic.png`. Recommended chapter: 7. Purpose: Implementation and evidence summary; no headline accuracy ranking. Source: Inspected app.py, model cards and dataset profiles. Suggested caption: Project technical summary. Implementation and evidence summary; no headline accuracy ranking.

**Figure 39. Application Home Page**

Filename: `09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Application_Home_Page.png`. Recommended chapter: 6. Purpose: Actual default heart interface with synthetic default values. Source: Actual local Streamlit app; synthetic inputs. Suggested caption: Actual default heart interface with synthetic default values.

**Figure 40. Prediction Output 01**

Filename: `09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Prediction_Output_01.png`. Recommended chapter: 6. Purpose: Current heart model prediction for synthetic default values; fixed 0.50 threshold. Source: Actual local Streamlit app; synthetic inputs. Suggested caption: Current heart model prediction for synthetic default values; fixed 0.50 threshold.

**Figure 41. Prediction Output 02**

Filename: `09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Prediction_Output_02.png`. Recommended chapter: 6. Purpose: Synthetic heart input with pressure 160/95; no label or correctness claim. Source: Actual local Streamlit app; synthetic inputs. Suggested caption: Synthetic heart input with pressure 160/95; no label or correctness claim.

**Figure 42. Sample Test Cases**

Filename: `09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Sample_Test_Cases.png`. Recommended chapter: 6. Purpose: Actual validation blocking for synthetic invalid diastolic pressure. Source: Actual local Streamlit app; synthetic inputs. Suggested caption: Actual validation blocking for synthetic invalid diastolic pressure.

**Figure 43. Input Interface**

Filename: `09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Input_Interface.png`. Recommended chapter: 6. Purpose: Actual diabetes interface before estimation; synthetic defaults. Source: Actual local Streamlit app; synthetic inputs. Suggested caption: Actual diabetes interface before estimation; synthetic defaults.

**Figure 44. Prediction Output 03**

Filename: `09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Prediction_Output_03.png`. Recommended chapter: 6. Purpose: Deployed diabetes model with synthetic defaults and frozen max-F1 threshold. Source: Actual local Streamlit app; synthetic inputs. Suggested caption: Deployed diabetes model with synthetic defaults and frozen max-F1 threshold.
