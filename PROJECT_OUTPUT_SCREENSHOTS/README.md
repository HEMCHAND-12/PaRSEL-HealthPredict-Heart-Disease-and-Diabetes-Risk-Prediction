# Application execution evidence

Actual run: 15 December 2026, Asia/Kolkata. URL: http://127.0.0.1:8501 (local execution machine). Five valid predictions and one invalid-input case; 13 genuine browser screenshots. No training or edits to original source, models or datasets were performed.

| Case | Model | Positive-class probability | Class | Functional status |
|---|---|---|---|---|
| 1 | Heart disease risk | 29.9470050454% | 0 | PASS |
| 2 | Heart disease risk | 58.8896606540% | 1 | PASS |
| 3 | Heart disease risk | 44.7041793968% | 0 | PASS |
| 4 | Diabetes risk | 0.0709938993% | 0 | PASS |
| 5 | Diabetes risk | 99.7725508005% | 1 | PASS |
| 6 | Heart disease risk | Blocked | None | PASS |


## Resource locations

- `01_APPLICATION_INTERFACE/`: homepage and input interface screenshots.
- `02_INPUT_AND_PREDICTION_SCREENSHOTS/TestCase_01` through `TestCase_05`: inputs (first three cases) and actual predictions.
- `03_ADDITIONAL_OUTPUTS/`: score, successful execution and invalid-input screenshots.
- `04_TEST_CASES_AND_RESULTS/`: Test_Cases.csv, Test_Inputs.csv, Prediction_Results.csv, Sample_Input_Output.md, Functional_Testing_Report.md.
- `05_EXECUTION_GUIDE/`: How_To_Run_Application.md, Installation_Commands.txt, Application_Execution_Commands.txt, Application_Usage_Guide.md, Troubleshooting_Guide.md.
- `06_REPORT_AND_PPT_RESOURCES/`: screenshot captions/explanations, best screenshot lists, output analysis and results summary.
- `07_PROJECT_DEMONSTRATION/`: live steps, exact inputs, timed script and viva questions.
- `08_SUPPORTING_SCRIPTS/`: reproducible scoring/capture/documentation scripts, browser test results, screenshot manifest, original-file hashes, environment inventory, app/test logs and final verification.

See `05_EXECUTION_GUIDE/How_To_Run_Application.md` first. See the functional testing report for scope and unverified fresh-install/Windows limitations. Omitted dashboard and processing images correspond to screens that do not exist in this implementation. The screenshot named Prediction_Confidence captures the actual uncalibrated score; the filename does not imply calibration. No screenshots are fabricated.

The adjacent `PROJECT_OUTPUT_SCREENSHOTS.zip` packages this folder. It contains evidence and guides, not the original application, datasets, models or virtual environments; recipients need the existing project to reproduce execution.
