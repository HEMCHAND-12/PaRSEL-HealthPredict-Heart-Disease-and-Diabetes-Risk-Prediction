# Algorithm Explanation

PAC updates a linear decision function when a sample violates its margin. Ridge classification regularizes linear weights. SGD incrementally optimizes a linear objective; the selected heart candidate uses perceptron loss. XGBoost combines nonlinear trees. The heart stack uses their scores as four meta features, then applies true LogitBoost. RFE selects a subset through repeated random-forest ranking. These descriptions follow the configured estimators and do not imply all base scores are calibrated probabilities.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.
