# Algorithm Related Questions

## How does stacking avoid fitting the meta learner on in-sample base scores?

The heart estimator builds a four-column out-of-fold matrix with group-isolated fold-local transforms. Its meta learner fits on those OOF scores. Diabetes also uses OOF scoring but internal folds are stratified rather than grouped.

## Is the diabetes meta learner true LogitBoost?

No. It is GradientBoostingClassifier with logistic loss. Only the selected heart stack uses the project’s true Newton/IRLS LogitBoost implementation.

## Why use several base learners?

They expose different inductive biases: regularized linear margins and nonlinear boosted trees. Diversity is a design rationale; benefit must be verified within the same protocol.

## What is leakage?

Information from evaluation rows influences fitted transforms, selection or thresholds. Some historical protocol experiments intentionally test leaky reduction and must be labelled as such.

## Why report precision and recall?

They distinguish false-positive and false-negative behavior, particularly when diabetes has a minority positive class.

## Does screening threshold guarantee 90% recall?

No. The name describes threshold selection on validation data, not a promise on a new cohort.
