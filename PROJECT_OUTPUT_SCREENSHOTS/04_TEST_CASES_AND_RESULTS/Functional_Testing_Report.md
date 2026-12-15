# Functional testing report

Execution date: 15 December 2026 (Asia/Kolkata). Actual Streamlit browser execution at http://127.0.0.1:8501. Five valid predictions and one invalid-input case. UI probabilities and predicted classes asserted against saved-model scoring; no artificial delay was introduced to inference.

| Case | Model | Positive-class probability | Class | Functional status |
|---|---|---|---|---|
| 1 | Heart disease risk | 29.9470050454% | 0 | PASS |
| 2 | Heart disease risk | 58.8896606540% | 1 | PASS |
| 3 | Heart disease risk | 44.7041793968% | 0 | PASS |
| 4 | Diabetes risk | 0.0709938993% | 0 | PASS |
| 5 | Diabetes risk | 99.7725508005% | 1 | PASS |
| 6 | Heart disease risk | Blocked | None | PASS |


The five valid scenarios have no independently established outcome labels. PASS means functional execution and agreement between the UI and the existing scoring functions, not diagnostic correctness or measured accuracy. No model fitting, dataset modification, threshold tuning, or performance evaluation was performed. Class 0 is below the selected threshold; class 1 is at or above it. Scores are uncalibrated. Heart gender labels are inferred by the app from numeric codes and are not documented by the source dataset.

Processing screenshots were omitted because the application has no dedicated processing screen. Dashboard, detailed-results and feature-gallery screenshots were omitted because those screens do not exist. The home/input screenshots show the available interface; probability screenshots show the existing score, threshold and class. Some screenshots intentionally duplicate an output for a named report use. No mock interface was created.

Ubuntu and the existing Python environment were verified. Windows commands are provided as equivalents but were not executed. The fresh-install dependency procedure was not tested in a clean environment; saved estimators depend on compatible library versions and the original scripts package. The existing environment passed pip check. Hardware minima are not specified by this repository; a CPU machine with about 4 GB free RAM and space for the project/environment is a practical suggestion, not a verified minimum.

Existing automated app tests: see `../08_SUPPORTING_SCRIPTS/app_tests.log`. Browser evidence: `browser_results.json`, screenshot manifest and capture log. Direct model times exclude loading; browser times include render/capture overhead and are not inference benchmarks.
