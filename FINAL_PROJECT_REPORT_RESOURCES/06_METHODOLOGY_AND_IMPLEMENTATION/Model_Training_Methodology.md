# Model Training Methodology

For the selected heart configuration, identical raw predictor tuples define grouped folds. Preprocessing, RFE and balancing are fitted within the fitting side of each fold. Out-of-fold scores form an n-by-4 meta-feature matrix; true LogitBoost is trained on that matrix. Full training data then fit the final preprocessing and base learners. At inference, saved transforms generate the four-score vector and the meta learner returns the positive-class score. The exact-balance ProWRAS path is explicitly a project re-implementation. No claim of author-code equivalence follows.

The selected heart candidate uses 50 depth-1 LogitBoost trees and the exact candidate base parameters copied in its card. The artifact is a deterministic training-only refit of the selected configuration. Diabetes uses five-fold stratified OOF stacking and separate scaled/unscaled sampling paths. The source describes training, but no training or tuning was performed to generate these report resources.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.
