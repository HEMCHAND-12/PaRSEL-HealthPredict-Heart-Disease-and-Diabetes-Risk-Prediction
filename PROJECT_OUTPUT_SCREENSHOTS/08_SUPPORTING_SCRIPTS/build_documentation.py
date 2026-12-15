import json,csv,hashlib,zipfile,subprocess
from pathlib import Path
O=Path(__file__).resolve().parents[1];R=O.parent;S=O/'08_SUPPORTING_SCRIPTS'
C=json.loads((S/'browser_results.json').read_text());shots=json.loads((S/'screenshot_manifest.json').read_text())
def put(path,text):
 p=O/path;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(text.strip()+'\n')
def table(rows,headers):return '| '+' | '.join(headers)+' |\n|'+ '|'.join(['---']*len(headers))+'|\n'+'\n'.join('| '+' | '.join(str(v).replace('\n',' ') for v in row)+' |' for row in rows)+'\n'
def csvout(name,rows):
 with (O/'04_TEST_CASES_AND_RESULTS'/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=table([(c['id'],c['mode'],f"{c['result']['probability']:.10%}" if c['result'] else 'Blocked',c['result']['predicted_class'] if c['result'] else 'None',c['status']) for c in C],['Case','Model','Positive-class probability','Class','Functional status'])
put('04_TEST_CASES_AND_RESULTS/Sample_Input_Output.md','# Actual inputs and outputs\n\n'+summary+'\n\n'+'\n\n'.join(f"## Case {c['id']:02d}\n\nSource: {c['source']}. Expected: {c['expected']}.\n\n```json\n{json.dumps(c['input'],indent=2)}\n```\n\nActual result: `{json.dumps(c['result'])}`.\n\nMeasured scoring time: {c['score_seconds']} seconds. Browser response time (including screenshot overhead): {c['browser_response_seconds']:.3f} seconds." for c in C))
rows=[]
for c in C:
 r=c['result'] or {};fn='; '.join(x['filename'] for x in shots if x['case']==c['id'])
 rows.append(dict(case_id=c['id'],model=c['mode'],input_type='Single structured numeric/categorical form',input_json=json.dumps(c['input']),source=c['source'],expected=c['expected'],actual_probability=r.get('probability',''),display_probability=c.get('display_probability',''),threshold=r.get('threshold',''),threshold_name=r.get('threshold_name',''),predicted_class=r.get('predicted_class',''),classification_category=('Positive' if r.get('predicted_class')==1 else 'Negative') if r else 'Blocked',confidence='Uncalibrated positive-class model probability; not calibrated confidence',scoring_seconds=c['score_seconds'],browser_response_seconds=c['browser_response_seconds'],application_response=c['browser_response'],test_status=c['status'],screenshot_filename=fn))
csvout('Test_Cases.csv',rows);csvout('Test_Inputs.csv',[{k:r[k] for k in ['case_id','model','input_type','input_json','source','expected']} for r in rows]);csvout('Prediction_Results.csv',[{k:v for k,v in r.items() if k not in ['input_type','input_json','source']} for r in rows])
limitations='''The five valid scenarios have no independently established outcome labels. PASS means functional execution and agreement between the UI and the existing scoring functions, not diagnostic correctness or measured accuracy. No model fitting, dataset modification, threshold tuning, or performance evaluation was performed. Class 0 is below the selected threshold; class 1 is at or above it. Scores are uncalibrated. Heart gender labels are inferred by the app from numeric codes and are not documented by the source dataset.

Processing screenshots were omitted because the application has no dedicated processing screen. Dashboard, detailed-results and feature-gallery screenshots were omitted because those screens do not exist. The home/input screenshots show the available interface; probability screenshots show the existing score, threshold and class. Some screenshots intentionally duplicate an output for a named report use. No mock interface was created.

Ubuntu and the existing Python environment were verified. Windows commands are provided as equivalents but were not executed. The fresh-install dependency procedure was not tested in a clean environment; saved estimators depend on compatible library versions and the original scripts package. The existing environment passed pip check. Hardware minima are not specified by this repository; a CPU machine with about 4 GB free RAM and space for the project/environment is a practical suggestion, not a verified minimum.'''
put('04_TEST_CASES_AND_RESULTS/Functional_Testing_Report.md','# Functional testing report\n\nExecution date: 15 December 2026 (Asia/Kolkata). Actual Streamlit browser execution at http://127.0.0.1:8501. Five valid predictions and one invalid-input case. UI probabilities and predicted classes asserted against saved-model scoring; no artificial delay was introduced to inference.\n\n'+summary+'\n\n'+limitations+'\n\nExisting automated app tests: see `../08_SUPPORTING_SCRIPTS/app_tests.log`. Browser evidence: `browser_results.json`, screenshot manifest and capture log. Direct model times exclude loading; browser times include render/capture overhead and are not inference benchmarks.')
linux='''cd "/home/hemchand/Major project"
source .venv/bin/activate
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false'''
win='''Set-Location "C:\\path\\to\\Major project"
.\\.venv\\Scripts\\Activate.ps1
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false'''
install='''cd "/home/hemchand/Major project"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check'''
put('05_EXECUTION_GUIDE/Installation_Commands.txt',install+'\n\n# Windows PowerShell equivalents (replace project location)\nSet-Location "C:\\path\\to\\Major project"\npy -3.14 -m venv .venv\n.\\.venv\\Scripts\\Activate.ps1\npython -m pip install -r requirements.txt\npython -m pip check')
put('05_EXECUTION_GUIDE/Application_Execution_Commands.txt','# Verified Linux launch\n'+linux+'\n\n# Health check from another terminal\ncurl http://127.0.0.1:8501/_stcore/health\n\n# Windows PowerShell\n'+win+'\n\n# Stop in the launch terminal: Ctrl+C')
meta=json.loads((S/'runtime_metadata.json').read_text())
put('05_EXECUTION_GUIDE/How_To_Run_Application.md',f'''# Run the existing PaRSEL application

The verified entry point is `app.py`, a Python Streamlit application. Streamlit provides the frontend and backend in one process on local TCP port 8501; it uses its WebSocket connection for interactions. No separate frontend build, database, API key or external service is needed. The browser opens http://127.0.0.1:8501. This address is local to the machine running the app.

## Prerequisites

Ubuntu/Linux was tested. Windows commands below are unverified equivalents. Project metadata requires Python >=3.11; this execution used {meta['python']}. For saved-model compatibility prefer the original environment or matching pinned dependencies. Runtime includes Streamlit, pandas, NumPy, SciPy, scikit-learn, imbalanced-learn, XGBoost and joblib, plus the project's importable `scripts` modules. The full pinned requirements also include training/test packages; installing them does not train anything. See `08_SUPPORTING_SCRIPTS/environment_freeze.txt` for the actual environment.

Keep the complete project directory, especially `app.py`, `scripts/`, `requirements.txt` and `models/`. The selected heart artifact is `{meta['heart_artifact']}` and its card is `{meta['heart_card']}`. `models/heart_paper_selected.json` selects and verifies it. Diabetes uses `models/final_model.joblib` and `models/final_model_card.json`. `models/heart_pipeline.joblib` is only the fallback when the heart pointer is absent; it was not the heart artifact used in this demonstration. Do not remove the pointer to change predictions.

No dataset file is read during interactive inference. For reproducing the provided heart inputs, keep `splits/heart_cardio_demo_test_rows.csv`; full original datasets are `data/cardio_train.csv` and `data/diabetes_prediction_dataset.csv`. No retraining is needed. Model cards provide input categories and ranges; no `.env` is required.

## Existing environment: verified launch

```bash
{linux}
```

Wait for the displayed URL, open it in Chrome/Firefox, and confirm the title “PaRSEL risk demo”, model chooser and Estimate button. In another terminal, `curl http://127.0.0.1:8501/_stcore/health` should return `ok`. Selecting a model loads its saved joblib artifact automatically. Select Estimate to obtain an output; changing an input may clear an earlier prediction.

## Fresh environment

Preserve the model files and source tree. On Ubuntu, install Python and its venv support through the OS package manager if absent; then use:

```bash
{install}
```

Use the verified launch command above. A clean installation was not performed here. If pinned wheels are unavailable for a different Python or OS, use the verified original environment or a compatible matching environment; do not silently substitute estimator versions or retrain. See troubleshooting.

## Windows PowerShell equivalents

```powershell
Set-Location "C:\\path\\to\\Major project"
py -3.14 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

Replace the Windows path with the actual copied project location. If activation is blocked, run `.\\.venv\\Scripts\\python.exe -m streamlit run app.py --server.port 8501` directly. Windows installation and model portability were not verified.

## Usage and stopping

Follow `Application_Usage_Guide.md` and the exact case inputs in `../04_TEST_CASES_AND_RESULTS/Sample_Input_Output.md`. Stop with Ctrl+C in the launching terminal, then repeat the same command to restart. Do not run the training, experiment queue, or model packaging commands for this demonstration.
''')
put('05_EXECUTION_GUIDE/Application_Usage_Guide.md','''# Application usage

1. Open http://127.0.0.1:8501 and read the educational-use notice.
2. Choose Heart disease risk or Diabetes risk. Heart is the default.
3. Enter the exact numeric and category values from Sample_Input_Output.md. Heart requires eleven inputs, diabetes eight. Numeric controls display two decimal places even when the underlying supplied value has more precision.
4. Keep the default decision threshold for reproducing the recorded outputs. Heart uses fixed_0.50 (0.5). Diabetes defaults to max_f1 (0.5864952594197529); the separate screening option uses 0.10890595368473201. The screening option is exposed by the UI but was not part of the five recorded predictions.
5. Click Estimate. Read the positive-class probability, chosen threshold and predicted class. Class 1 means score >= threshold; class 0 means score < threshold. Probability is not certainty of correctness. Scores are uncalibrated and are not clinical assessments.
6. Change inputs and click Estimate again. Changing controls triggers Streamlit reruns and can clear output; this is normal existing behavior.
7. To demonstrate rejection, set heart systolic and diastolic pressure both to 120. The warning appears and Estimate blocks prediction. Restore valid pressure before continuing.

Heart labels map Woman/Man to 1/2; Normal/Above normal/Well above normal to 1/2/3; No/Yes to 0/1. Heart age is years, height cm, weight kg and blood pressure mmHg. Diabetes age is years and BMI kg/m²; HbA1c/glucose retain the dataset's recorded units. Diabetes categorical choices and numeric bounds come from its saved card. No file-upload, batch prediction, downloadable result dashboard or history panel exists in this interface.''')
put('05_EXECUTION_GUIDE/Troubleshooting_Guide.md','''# Troubleshooting

- Missing Streamlit or imports: use `"/home/hemchand/Major project/.venv/bin/python" -m pip check`, then launch with that same interpreter. Install requirements only in the chosen environment. The verified environment passed dependency checks.
- Missing model: confirm the model/card paths in How_To_Run_Application.md. Restore original artifacts from the project backup; do not train replacement models. A heart verification error means the selected artifact or pointer needs checking against the original files.
- Custom module unavailable while unpickling: launch from the project root, keep `scripts/` intact and use the original library versions. Do not copy only app.py and the joblib file.
- Port 8501 busy: inspect `ss -ltnp 'sport = :8501'`. Use the existing intended instance or launch on `--server.port 8502`, then open http://127.0.0.1:8502. Do not terminate unrelated processes.
- Invalid heart pressures: keep diastolic below systolic, height 100–250 cm, weight 20–300 kg, systolic 60–250 mmHg and diastolic 30–150 mmHg. Equal pressures were verified to block prediction. Age and diabetes numeric widgets enforce their saved-card limits.
- File not found: `cd "/home/hemchand/Major project"` first and quote paths containing spaces. Preserve relative model paths and pointer metadata.
- Browser fails: check the server log and `curl http://127.0.0.1:8501/_stcore/health`. This run returned `ok`. The local address is reachable only on the execution machine.
- Screenshot automation dependency: Playwright was absent in the project environment. Resolved without changing project dependencies by installing it in `/tmp/project-screenshot-tools` and using existing `/usr/bin/google-chrome`.
- Screenshot rerun: create an isolated tools environment with `python3 -m venv /tmp/project-screenshot-tools`, `/tmp/project-screenshot-tools/bin/pip install playwright`; then, with the app running, run `/tmp/project-screenshot-tools/bin/python PROJECT_OUTPUT_SCREENSHOTS/08_SUPPORTING_SCRIPTS/capture_browser.py`. The capture script assumes installed Chrome at `/usr/bin/google-chrome`.

Only missing browser automation tooling was encountered and resolved. Fresh OS installs and Windows execution remain unverified; do not interpret the suggested diagnostic steps as failures observed during this run.''')
for name in ['Output_Analysis.md','Results_Summary.md']:
 put('06_REPORT_AND_PPT_RESOURCES/'+name,'# '+name[:-3].replace('_',' ')+'\n\n'+summary+'\n\n'+limitations)
captions=[]
for i,x in enumerate(shots,1):
 c=next((c for c in C if c['id']==x['case']),None)
 inp=json.dumps(c['input']) if c else 'Default heart-model interface and its numeric/categorical controls.'
 actual=(f"Positive-class probability {c['result']['probability']:.10%}; class {c['result']['predicted_class']}; threshold {c['result']['threshold']:.10f}." if c and c['result'] else 'Input rejected; no probability or class generated.' if c else 'Live Streamlit input interface; no submitted prediction.')
 captions.append(f"## Figure {i}: {x['title']}\n\n- Screenshot: `{x['filename']}`\n- Input description: {inp}\n- Actual output: {actual}\n- Technical interpretation: {'The saved estimator probability is compared with its frozen threshold; this does not establish diagnostic accuracy.' if c and c['result'] else 'Existing input validation blocks an inconsistent blood-pressure pair.' if c else 'The interface accepts a single structured record for the selected saved model.'}\n- Academic caption: Figure {i}. {x['title']}, captured from the running PaRSEL educational application. {actual}\n- Report chapter: {'Implementation and User Interface' if not c else 'Testing and Results'}\n- Recommended for PPT: {'Yes' if x['filename'].split('/')[-1].startswith(('01_','07_','10_','15_','19_')) else 'No; optional supporting evidence'}")
for name in ['Screenshot_Captions.md','Screenshot_Explanations.md']:put('06_REPORT_AND_PPT_RESOURCES/'+name,'# Screenshot catalogue\n\n'+'\n\n'.join(captions))
best=[x for x in shots if x['filename'].split('/')[-1].startswith(('01_','07_','10_','15_','19_'))]
for name in ['Best_Screenshots_For_Report.md','Best_Screenshots_For_PPT.md']:put('06_REPORT_AND_PPT_RESOURCES/'+name,'# Recommended screenshots\n\n'+'\n'.join(f"- `{x['filename']}` — {x['title']}." for x in best)+'\n\nUse the homepage for the interface, cases 01 and 02 for contrasting heart classes, case 05 for diabetes output, and error handling for validation. Insert originals at readable size; full-page captures may exceed 1080 pixels in height to retain all outputs.')
demo='''# Four-minute demonstration

- 0:00–0:30: Launch using the verified Linux command in the execution guide; open the local URL. Introduce “PaRSEL risk demo: an educational interface to existing saved heart and diabetes classifiers.” State that this is not a medical diagnosis.
- 0:30–1:00: Explain model selection, the eleven heart inputs, numeric units and categorical controls. Show the frozen 0.50 decision threshold.
- 1:00–1:45: Enter case 01 exactly from Recommended_Demo_Inputs.md and click Estimate. Explain the 29.9% displayed score and class 0 because the score is below 0.50.
- 1:45–2:30: Enter case 02 and click Estimate. Show 58.9% and class 1. Explain that the threshold determines the category; these examples do not measure accuracy.
- 2:30–3:15: Switch to Diabetes risk and enter case 05. Show 99.8% and class 1 at the max-F1 threshold 0.586495. Explain this is an uncalibrated positive-class probability, not confidence that the prediction is correct.
- 3:15–3:45: Switch to heart, set both pressures to 120 and click Estimate. Show the warning and blocked prediction. Explain that no prediction is issued for this invalid pair.
- 3:45–4:00: Conclude that existing saved models were loaded without retraining, both classes were demonstrated, and invalid pressure handling was verified. Mention that clinical validation/calibration and accuracy claims require separate labelled evaluation. Stop with Ctrl+C after review.

Rehearse input entry in advance; if manual entry takes longer, use the saved genuine screenshots to support the explanation while keeping the live demonstration honest. Heart fixture ages have more digits than visible controls show; paste full values to reproduce exact scores, although nearby rounded ages may display the same rounded percentage.
'''
for name in ['Live_Demo_Steps.md','Project_Demonstration_Script.md']:put('07_PROJECT_DEMONSTRATION/'+name,demo)
put('07_PROJECT_DEMONSTRATION/Recommended_Demo_Inputs.md','# Exact demonstration inputs\n\n'+ '\n\n'.join(f"## Case {c['id']:02d}: {c['mode']}\n\n```json\n{json.dumps(c['input'],indent=2)}\n```\n\nOutput: `{json.dumps(c['result'])}`; expected validation behavior: {c['expected']}." for c in C))
put('07_PROJECT_DEMONSTRATION/Expected_Viva_Questions.md','''# Viva questions and answers

1. What runs the interface? Python Streamlit; one process serves the web interface and inference on local port 8501.
2. Are you training during the demo? No. Existing joblib artifacts are loaded; predict_proba generates scores.
3. Which heart model is used? The artifact selected by models/heart_paper_selected.json, with its SHA-256 verified by app.py. The fallback pipeline is not selected while the pointer exists.
4. What does class 1 mean? The positive-class probability meets or exceeds the selected frozen threshold.
5. Is the percentage diagnostic confidence? No. The application explicitly reports an uncalibrated model score.
6. How are thresholds chosen? They are already saved. The selected heart default is fixed 0.50; diabetes has validation max-F1 and recall-oriented alternatives. This execution did not tune them.
7. What constitutes a passing test here? A genuine UI response agrees with the saved scoring function, or the invalid pair is blocked as implemented. It does not establish accuracy.
8. Why no accuracy from these examples? Their independently established outcome labels are unavailable; five demonstrations cannot establish generalization.
9. What invalid input was demonstrated? Equal systolic and diastolic pressure; the app warns and blocks Estimate.
10. Are datasets needed to predict? No; artifacts, cards and imported project modules are needed. A heart fixture supplies reproducible example inputs.
11. Are the two models identical? No. Their model cards specify different saved implementations and input schemas. The heart card describes true LogitBoost; diabetes describes a GradientBoostingClassifier meta learner in a LogitBoost-style stack.
12. What are the main limitations? Uncalibrated scores, no clinical assessment, inferred heart gender-code labels, and no diagnostic correctness evaluation in this execution.
''')
put('README.md',f'''# Application execution evidence

Actual run: 15 December 2026, Asia/Kolkata. URL: http://127.0.0.1:8501 (local execution machine). Five valid predictions and one invalid-input case; {len(shots)} genuine browser screenshots. No training or edits to original source, models or datasets were performed.

{summary}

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
''')
baseline=json.loads((S/'original_file_hashes.json').read_text());changed=[n for n,h in baseline.items() if not (R/n).is_file() or hashlib.sha256((R/n).read_bytes()).hexdigest()!=h]
verify=dict(original_files_checked=len(baseline),changed_original_files=changed,valid_prediction_cases=sum(c['result'] is not None for c in C),invalid_cases=1,screenshots=len(shots),all_browser_assertions_passed=all(c['status']=='PASS' for c in C),screenshots_exist=all((O/x['filename']).is_file() for x in shots))
(S/'final_verification.json').write_text(json.dumps(verify,indent=2));assert not changed,changed
with zipfile.ZipFile(R/'PROJECT_OUTPUT_SCREENSHOTS.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in O.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(R))
with zipfile.ZipFile(R/'PROJECT_OUTPUT_SCREENSHOTS.zip') as z:assert z.testzip() is None
print(json.dumps(verify,indent=2))
