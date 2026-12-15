# Technology Integration

Streamlit widgets feed pandas DataFrames to joblib-loaded sklearn-compatible objects. NumPy carries transformed arrays and OOF matrices. scikit-learn preprocessing, RFE and base estimators integrate with XGBoost and sampler adapters. JSON cards expose thresholds, candidate identity and provenance; CSV ledgers preserve metrics and failures. The UI invokes inference directly in the same Python process, without an intermediate API server.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.
