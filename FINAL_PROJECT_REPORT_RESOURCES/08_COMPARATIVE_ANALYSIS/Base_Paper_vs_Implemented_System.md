# Base Paper vs Implemented System

The user’s approximate 76% figure is not the current selected heart configuration measurement: its saved card records approximately 73.30%. The legacy pipeline has a different threshold and partition, and the clinical UCI extension is another task. Neither 97% abstract accuracy nor a table-specific 98% claim establishes a controlled comparison with the available implementation. Dataset identity, label definition, feature panel, split unit, preprocessing order and model-selection procedure must match before a numerical improvement or degradation can be attributed to the algorithm.

The verified base-paper reference is in 02_LITERATURE_SURVEY/Base_Paper_Summary.md. Current heart implements true LogitBoost, whereas deployed diabetes uses a gradient-boosting surrogate. Local ProWRAS variants must be labelled re-implementations. Differences in source cohorts and fitting order prevent a controlled accuracy comparison.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.
