# Libraries and Dependencies

See the copied requirements.txt for exact declarations. pyproject.toml has an empty dependencies array, so installing the package metadata alone does not install the runtime stack. The requirements file pins most direct packages but allows Streamlit >=1.41,<2.0. Model cards include joblib, which is a transitive dependency rather than a direct line in requirements.txt. Version compatibility matters when loading pickles.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.
