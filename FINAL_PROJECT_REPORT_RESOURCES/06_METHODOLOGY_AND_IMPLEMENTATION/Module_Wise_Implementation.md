# Module Wise Implementation

Follow the execution chain app.py → selected_heart_paths → joblib.load → score_heart_input → PaperHeartPaRSEL.predict_proba → saved HeartPreprocessor/RFE → four base estimators → LogitBoostClassifier. The diabetes chain app.py → score_input → Pipeline[parsel] → FinalPaRSEL → saved dual transforms → four base estimators → gradient-boosting meta learner. Supporting Module_Inventory.csv contains purposes, function names, classes and line counts for every script.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.
