# Performance Analysis

Use Performance_Metrics.csv as the canonical numeric summary. The two reconstructed confusion matrices, their row-normalized variants, class-wise F1 and precision–recall curves show different aspects of classifier behavior. A large negative class can increase diabetes accuracy while positive recall remains lower. Cross-task figures are descriptive and do not establish that one algorithm is superior.

The user’s approximate 76% figure is not the current selected heart configuration measurement: its saved card records approximately 73.30%. The legacy pipeline has a different threshold and partition, and the clinical UCI extension is another task. Neither 97% abstract accuracy nor a table-specific 98% claim establishes a controlled comparison with the available implementation. Dataset identity, label definition, feature panel, split unit, preprocessing order and model-selection procedure must match before a numerical improvement or degradation can be attributed to the algorithm.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.


The saved current-heart meta-training loss is non-monotonic and rises over later iterations. This observed trace does not establish optimization convergence or validation improvement. It was retained exactly as stored, without retraining or correction. The figure describes the meta-training OOF matrix rather than a test-set trajectory.
