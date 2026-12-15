# Project Explanation 2 Minutes

The project is a local Streamlit educational demonstration of heart-disease and diabetes classification. It combines saved machine-learning pipelines with offline experiment scripts, fixed configuration files, dataset provenance and saved evaluation evidence. It does not implement patient registration, a relational database, a REST API or clinical deployment.

Our demonstration uses eleven heart inputs or eight diabetes inputs. A saved pipeline preserves preprocessing and a four-learner ensemble. The current heart model combines PAC, Ridge, SGD and XGBoost with true LogitBoost, while diabetes uses a gradient-boosting surrogate. Users receive a score, a frozen threshold and a class. Heart inputs are checked for plausibility.

Our report emphasizes the complete architecture and distinguishes historical evaluation evidence by model and dataset. The application is educational, and future work should improve provenance, internal grouping, calibration and external validation.
