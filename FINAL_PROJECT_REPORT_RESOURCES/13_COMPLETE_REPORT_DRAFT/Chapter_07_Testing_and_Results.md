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

