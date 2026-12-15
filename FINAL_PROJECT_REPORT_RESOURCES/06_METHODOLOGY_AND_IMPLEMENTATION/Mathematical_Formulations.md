# Mathematical Formulations

For each numerical feature, IQR = Q3 − Q1 and the saved clip interval is [Q1 − 1.5 IQR, Q3 + 1.5 IQR]. Standardization uses z = (x − μ_train)/σ_train. For four base learners, the OOF meta row is Z_i = [s_PAC(x_i), s_Ridge(x_i), s_SGD(x_i), s_XGB(x_i)], with each score produced by a model that excluded that OOF row from fitting.

True binary LogitBoost in logitboost.py starts with F = 0 and p = sigmoid(2F). Each iteration computes w = max(p(1−p), ε), a clipped working response z = clip((y−p)/w, −4, 4), and a weighted regression tree h. It updates F ← F + (η/2)h. The final probability is sigmoid(2F). The stored implementation uses stable logaddexp for the logistic loss.

At a frozen threshold τ, ŷ = 1[s ≥ τ]. Accuracy = (TP+TN)/N; precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2TP/(2TP+FP+FN). Balanced accuracy = (TPR+TNR)/2. AP is a recall-increment weighted sum of precision; it differs from trapezoidal PR area. Undefined precision/recall denominators use zero_division=0 in exported classification reports.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.
