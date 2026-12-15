# Results Related Questions

## Why report precision and recall?

They distinguish false-positive and false-negative behavior, particularly when diabetes has a minority positive class.

## Does screening threshold guarantee 90% recall?

No. The name describes threshold selection on validation data, not a promise on a new cohort.

## Can a legacy confusion matrix describe the selected heart model?

No. Artifact identity, threshold and holdout partition differ.

## Is the paper’s 98% reproduced?

The user’s approximate 76% figure is not the current selected heart configuration measurement: its saved card records approximately 73.30%. The legacy pipeline has a different threshold and partition, and the clinical UCI extension is another task. Neither 97% abstract accuracy nor a table-specific 98% claim establishes a controlled comparison with the available implementation. Dataset identity, label definition, feature panel, split unit, preprocessing order and model-selection procedure must match before a numerical improvement or degradation can be attributed to the algorithm.

## Are scores clinical probabilities?

They are uncalibrated model scores. The UI explicitly warns that the tool is educational and is not a medical diagnosis.
