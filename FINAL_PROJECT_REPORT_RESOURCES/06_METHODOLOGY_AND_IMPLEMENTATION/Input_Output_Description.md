# Input Output Description

Input is one ordered pandas DataFrame with eleven heart or eight diabetes predictors. Visible labels are encoded before this boundary. Output from the score helper is a dictionary containing probability, threshold, predicted_class and threshold_name. Positive class 1 is the dataset’s positive outcome, not a prospective diagnosis. Current heart uses only fixed_0.50; diabetes offers max_f1 and recall_at_least_0.90. The validation-recall threshold name does not guarantee 90% recall on unseen cohorts.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.
