# Base Paper Related Questions

## Is the diabetes meta learner true LogitBoost?

No. It is GradientBoostingClassifier with logistic loss. Only the selected heart stack uses the project’s true Newton/IRLS LogitBoost implementation.

## Can a legacy confusion matrix describe the selected heart model?

No. Artifact identity, threshold and holdout partition differ.

## Is the paper’s 98% reproduced?

The user’s approximate 76% figure is not the current selected heart configuration measurement: its saved card records approximately 73.30%. The legacy pipeline has a different threshold and partition, and the clinical UCI extension is another task. Neither 97% abstract accuracy nor a table-specific 98% claim establishes a controlled comparison with the available implementation. Dataset identity, label definition, feature panel, split unit, preprocessing order and model-selection procedure must match before a numerical improvement or degradation can be attributed to the algorithm.
