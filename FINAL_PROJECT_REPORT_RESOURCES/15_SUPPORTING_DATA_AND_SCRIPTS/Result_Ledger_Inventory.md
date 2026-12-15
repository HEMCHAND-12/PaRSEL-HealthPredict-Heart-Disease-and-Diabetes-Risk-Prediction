# Result Ledger Inventory

Every top-level result CSV was parsed; ledgers contain heterogeneous experiments and must not be pooled.

| file | rows | columns | statuses |
| --- | --- | --- | --- |
| results/all_runs.csv | 142 | run_id; run_key; timestamp_utc; phase; dataset_variant; split; balancer; sampler; reducer; model; model_variant; seed; train_rows; test_rows; status; error; rfe_features; tuned_parameters; reducer_metadata; decision_threshold; accuracy; precision; recall; f1; specificity; balanced_accuracy; roc_auc; pr_auc; brier_score; tp; fp; tn; fn; train_seconds; predict_seconds | {'ok': 93, 'failed': 49} |
| results/component_experiments.csv | 396 | run_key; timestamp_utc; track; suite; version; source_sha256; code_sha256; model; sampler; sampler_implementation; meta; bases; reducer; seed; timeout_seconds; status; error; split_protocol; test_predictor_overlap_rows; train_rows; test_rows; encoded_feature_count; reduced_feature_count; class_counts_before; class_counts_after; accuracy; precision; recall; f1_binary; f1_weighted; roc_auc; tn; fp; fn; tp; fit_seconds | {'ok': 396} |
| results/curve_0705d793307e.csv | 20001 | target; score; prediction | No status column |
| results/curve_08d255499f53.csv | 20001 | target; score; prediction | No status column |
| results/curve_17ca33e130be.csv | 20001 | target; score; prediction | No status column |
| results/curve_1fb906dd853c.csv | 20001 | target; score; prediction | No status column |
| results/curve_3650be8d8b23.csv | 20001 | target; score; prediction | No status column |
| results/curve_46e55d8bcfb9.csv | 20001 | target; score; prediction | No status column |
| results/curve_4e704de58c99.csv | 20001 | target; score; prediction | No status column |
| results/curve_4f6d5a8c2ba8.csv | 20001 | target; score; prediction | No status column |
| results/curve_ad267128c951.csv | 20001 | target; score; prediction | No status column |
| results/curve_d4a0af5a956f.csv | 20001 | target; score; prediction | No status column |
| results/e2_test_scores.csv | 20001 | target; score | No status column |
| results/e2_validation_scores.csv | 16000 | target; score | No status column |
| results/e6_isotonic_thresholds.csv | 2 | method; operating_point; threshold; brier_score; accuracy; precision; recall; f1; specificity; balanced_accuracy; roc_auc; pr_auc; tp; fp; tn; fn; train_seconds; predict_seconds; e2_threshold | No status column |
| results/e6_platt_thresholds.csv | 2 | method; operating_point; threshold; brier_score; accuracy; precision; recall; f1; specificity; balanced_accuracy; roc_auc; pr_auc; tp; fp; tn; fn; train_seconds; predict_seconds; e2_threshold | No status column |
| results/e7_shap_test_sample.csv | 500 | gender; smoking_history; age; hypertension; heart_disease; bmi; HbA1c_level; blood_glucose_level | No status column |
| results/e7_subgroup_metrics.csv | 12 | threshold_name; threshold; dimension; group; n; positive_n; negative_n; precision; recall; f1; false_positive_rate; tp; fp; tn; fn | No status column |
| results/extension_results.csv | 252 | run_id; run_key; timestamp_utc; extension; record_type; seed; fold; dataset_variant; model; model_variant; sampler; reducer; threshold; accuracy; precision; recall; f1; specificity; balanced_accuracy; roc_auc; pr_auc; brier_score; mcnemar_p; delong_p; mean; std; ci_low; ci_high; metric_name; tp; fp; tn; fn; train_seconds; predict_seconds; status; error | {'ok': 251, 'planned': 1} |
| results/external_validation.csv | 1 | run_key; identity; track; model; config_sha256; source_sha256; external_sha256; feature_names; threshold; measurement_warning; status; error; timeout_seconds; fit_seconds; accuracy; precision; recall; f1; roc_auc; pr_auc; train_rows; test_rows; predictor_overlap_rows; artifact | {'ok': 1} |
| results/final_model_test_predictions.csv | 20001 | gender; smoking_history; age; hypertension; heart_disease; bmi; HbA1c_level; blood_glucose_level; diabetes; risk_probability | No status column |
| results/heart_author_sampler_cv.csv | 12 | run_key; search_key; candidate; fold; status; error; config_sha256; code_sha256; train_rows; valid_rows; correct; accuracy; roc_auc; f1; fit_seconds; timeout_seconds; sampling_audit; timestamp | {'ok': 12} |
| results/heart_clean_v1.csv | 104 | run_id; run_key; timestamp_utc; rules_version; rules_sha256; dataset_version; record_type; model; reducer; threshold_name; threshold; train_rows; test_rows; accuracy; precision; recall; f1; specificity; balanced_accuracy; roc_auc; pr_auc; brier_score; tn; fp; fn; tp; fit_seconds; status; error | {'ok': 102, 'failed': 2} |
| results/heart_clean_v2.csv | 38 | run_id; run_key; timestamp_utc; rules_version; rules_sha256; dataset_version; record_type; model; reducer; threshold_name; threshold; train_rows; test_rows; accuracy; precision; recall; f1; specificity; balanced_accuracy; roc_auc; pr_auc; brier_score; tn; fp; fn; tp; fit_seconds; status; error | {'ok': 24, 'started': 13, 'interrupted': 1} |
| results/heart_cleaning_option.csv | 1 | run_key; track; model; sampler; sampler_implementation; reducer; meta; cleaning_rules; raw_reference_run_key; source_sha256; config_sha256; rules_sha256; code_sha256; timestamp; status; error; timeout_seconds; memory_limit_mb; fit_seconds; split_protocol; test_predictor_overlap_rows; threshold; train_rows_before; train_rows; test_rows; cleaning_audit; sampling_audit; artifact; accuracy; precision; recall; f1; roc_auc; pr_auc | {'ok': 1} |
| results/heart_experiments.csv | 121 | run_id; run_key; timestamp_utc; dataset_variant; seed; record_type; model; model_variant; sampler; reducer; threshold; accuracy; precision; recall; f1; specificity; balanced_accuracy; roc_auc; pr_auc; brier_score; tn; fp; fn; tp; rfe_features; train_seconds; predict_seconds; status; error | {'ok': 86, 'unavailable': 18, 'superseded': 12, 'failed': 4, 'started': 1} |
| results/heart_extension.csv | 498 | run_key; search_key; track; phase; scope; candidate; fold; status; error; config_sha256; code_sha256; selection_metric; selection_cv_mean; selection_run_keys; fit_seconds; timeout_seconds; train_rows; test_rows; correct; accuracy; roc_auc; precision; recall; f1; pr_auc; threshold; sampling_audit; artifact; artifact_sha256; predictions; predictions_sha256; evaluation_label; timestamp | {'ok': 498} |
| results/heart_model_test_predictions.csv | 14000 | age; gender; height; weight; ap_hi; ap_lo; cholesterol; gluc; smoke; alco; active; cardio; risk_probability | No status column |
| results/model_packaging.csv | 1 | run_key; evaluated_run_key; timestamp; source_sha256; config_sha256; packaging_code_sha256; timeout_seconds; status; error; fit_seconds; artifact; artifact_sha256; scope | {'ok': 1} |
| results/paper_protocol_replication.csv | 127 | run_id; run_key; timestamp_utc; track; dataset_variant; split_protocol; reducer_scope; seed; sampler; reducer; model; train_rows; test_rows; test_predictor_overlap_rows; cleaned_rows; encoded_feature_count; reduced_feature_count; accuracy; precision; recall; f1_binary; f1_weighted; roc_auc; tn; fp; fn; tp; status; error; fit_seconds | {'ok': 127} |
| results/phase1_adasyn_rfe_surrogate_predictions.csv | 20001 | target; prediction; score | No status column |
| results/phase1_fa_predictions.csv | 320016 | run_key; target; score; prediction | No status column |
| results/phase1_rfe_paired_tests.csv | 3 | sampler; selected_feature_count; selected_features; ros_rfe_retained_all_features; mcnemar_p; delong_p | No status column |
| results/phase1_smote_rfe_surrogate_predictions.csv | 20001 | target; prediction; score | No status column |
| results/tuning_cv.csv | 84 | run_key; identity; track; config_sha256; source_sha256; candidate; fold; status; error; metric; fit_seconds; timeout_seconds; seed | {'ok': 84} |
| results/tuning_results.csv | 3 | run_key; identity; track; config_sha256; source_sha256; selected_candidate; model; sampler; sampler_implementation; reducer; candidate_parameters; cv_mean; selection_metric; cv_run_keys; threshold; status; error; fit_seconds; timeout_seconds; accuracy; precision; recall; f1; roc_auc; pr_auc; train_rows; test_rows | {'ok': 3} |
