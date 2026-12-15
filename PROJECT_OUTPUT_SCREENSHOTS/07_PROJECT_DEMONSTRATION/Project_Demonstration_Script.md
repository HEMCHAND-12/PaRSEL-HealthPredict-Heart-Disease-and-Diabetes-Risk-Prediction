# Four-minute demonstration

- 0:00–0:30: Launch using the verified Linux command in the execution guide; open the local URL. Introduce “PaRSEL risk demo: an educational interface to existing saved heart and diabetes classifiers.” State that this is not a medical diagnosis.
- 0:30–1:00: Explain model selection, the eleven heart inputs, numeric units and categorical controls. Show the frozen 0.50 decision threshold.
- 1:00–1:45: Enter case 01 exactly from Recommended_Demo_Inputs.md and click Estimate. Explain the 29.9% displayed score and class 0 because the score is below 0.50.
- 1:45–2:30: Enter case 02 and click Estimate. Show 58.9% and class 1. Explain that the threshold determines the category; these examples do not measure accuracy.
- 2:30–3:15: Switch to Diabetes risk and enter case 05. Show 99.8% and class 1 at the max-F1 threshold 0.586495. Explain this is an uncalibrated positive-class probability, not confidence that the prediction is correct.
- 3:15–3:45: Switch to heart, set both pressures to 120 and click Estimate. Show the warning and blocked prediction. Explain that no prediction is issued for this invalid pair.
- 3:45–4:00: Conclude that existing saved models were loaded without retraining, both classes were demonstrated, and invalid pressure handling was verified. Mention that clinical validation/calibration and accuracy claims require separate labelled evaluation. Stop with Ctrl+C after review.

Rehearse input entry in advance; if manual entry takes longer, use the saved genuine screenshots to support the explanation while keeping the live demonstration honest. Heart fixture ages have more digits than visible controls show; paste full values to reproduce exact scores, although nearby rounded ages may display the same rounded percentage.
