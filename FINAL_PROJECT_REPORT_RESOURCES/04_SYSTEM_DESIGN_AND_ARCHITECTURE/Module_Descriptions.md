# Module Descriptions

app.py owns encoding, plausibility validation, artifact selection and output rendering. paper_heart_model.py implements the selected heart estimator. final_model.py implements the deployed diabetes stack. heart_track.py supplies heart preprocessing and legacy inference. logitboost.py implements binary Newton/IRLS boosting. run_experiments.py supplies base learners, preprocessing and shared metrics. training_search.py implements fixed grouped candidate search. heart_extension.py and heart_models_v2.py implement separately scoped clinical evaluation. The complete per-script inventory is under supporting resources.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.
