# Algorithms Used

Configured algorithms by actual model role.

| algorithm | actual_use |
| --- | --- |
| PAC | Linear base learner |
| Ridge | Regularized linear base learner |
| SGD | Linear base learner; perceptron loss in current heart |
| XGBoost | Tree base learner |
| LogitBoostClassifier | Current heart meta learner |
| GradientBoostingClassifier | Diabetes surrogate meta learner |
| RFE | Current heart reduction |
| SMOTE | Deployed diabetes training folds |
| ProWRAS re-implementation | Current heart exact-balance sampling |
