# Existing vs Proposed System

Institutional abstract plus inspected implementation; unavailable paper details are explicitly marked.

| dimension | paper_evidence | implemented |
| --- | --- | --- |
| Base learners | Four-base stack (verified abstract) | PAC, Ridge, SGD, XGBoost in current heart and diabetes |
| Meta learner | LogitBoost (verified abstract) | True LogitBoost in current heart; gradient-boosting surrogate in diabetes |
| Dataset identity | Exact Table 12 snapshot not verified | 70,000 cardio source and 100,000 diabetes source; separate native Pima/UCI |
| Feature reduction | RFE/LDA/FA mentioned in abstract | Current heart uses RFE; other reducers appear in offline experiments |
| Balancing | Multiple balancing methods in abstract | Current heart ProWRAS re-implementation; deployed diabetes SMOTE |
| Interface | Not established by available abstract | Local Streamlit forms, labels and plausibility warnings |
| Assessment comparability | Full protocol and snapshot not reproduced | Distinct partitions and saved metrics; no matched head-to-head claim |
