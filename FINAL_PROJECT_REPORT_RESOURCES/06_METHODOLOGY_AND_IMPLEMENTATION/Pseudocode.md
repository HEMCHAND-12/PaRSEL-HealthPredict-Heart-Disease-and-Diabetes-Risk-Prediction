# Pseudocode

```text
select task
if heart: verify pointer location and SHA-256; load selected heart model and card
else: load saved diabetes pipeline and card
read widgets and encode categorical labels
if heart and plausibility warnings exist: show warnings and block Estimate
construct DataFrame in model feature order
score = saved_pipeline.predict_proba(row)[0, 1]
threshold = saved_thresholds[selected_option]
class = integer(score >= threshold)
display score, threshold, class and educational notice
```

Training pseudocode: create declared outer split; select candidates using training CV; construct fold-local OOF base scores; fit meta learner on OOF matrix; refit base transforms/models on training rows; assess held-out configuration once; save provenance. This describes existing source, not work performed here.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.
