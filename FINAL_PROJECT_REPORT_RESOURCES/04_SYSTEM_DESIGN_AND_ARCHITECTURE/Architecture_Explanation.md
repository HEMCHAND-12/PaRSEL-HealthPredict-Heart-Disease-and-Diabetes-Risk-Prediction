# Architecture Explanation

The online application loads an already-fitted pipeline and never fits on a user submission. The offline development layer holds source data, split manifests, candidate configurations and append-only ledgers. This separation is central to interpreting results: the newest experiment winner is not automatically the UI model. The pointer, rather than file modification time or highest score, determines the heart UI artifact.

There are three distinct reporting scopes: current heart configuration metrics recorded in its model card and tuning ledger; legacy heart pipeline scores saved for 14,000 rows; and diabetes deployment scores saved for 20,001 rows. The current heart card describes a training-only deterministic packaged refit whose earlier configuration was assessed on 14,001 held-out rows. Its recorded metrics do not constitute a new assessment of the serialized refit. A confusion matrix for the legacy pipeline cannot be attached to the current model.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.
