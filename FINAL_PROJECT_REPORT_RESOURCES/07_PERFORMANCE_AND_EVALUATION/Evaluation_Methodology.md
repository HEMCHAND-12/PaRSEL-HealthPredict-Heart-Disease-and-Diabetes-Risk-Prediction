# Evaluation Methodology

There are three distinct reporting scopes: current heart configuration metrics recorded in its model card and tuning ledger; legacy heart pipeline scores saved for 14,000 rows; and diabetes deployment scores saved for 20,001 rows. The current heart card describes a training-only deterministic packaged refit whose earlier configuration was assessed on 14,001 held-out rows. Its recorded metrics do not constitute a new assessment of the serialized refit. A confusion matrix for the legacy pipeline cannot be attached to the current model.

Saved probabilities are thresholded at their corresponding frozen max-F1 values. Labels and scores are sufficient to reconstruct confusion matrices, ROC and PR curves. The current-heart card supports its recorded summary metrics only. We do not rescore a holdout or infer its missing confusion matrix. Scores-only copies omit clinical feature rows.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.
