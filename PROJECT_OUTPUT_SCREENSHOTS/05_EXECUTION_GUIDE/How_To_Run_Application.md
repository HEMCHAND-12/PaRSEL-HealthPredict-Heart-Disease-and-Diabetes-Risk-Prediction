# Run the existing PaRSEL application

The verified entry point is `app.py`, a Python Streamlit application. Streamlit provides the frontend and backend in one process on local TCP port 8501; it uses its WebSocket connection for interactions. No separate frontend build, database, API key or external service is needed. The browser opens http://127.0.0.1:8501. This address is local to the machine running the app.

## Prerequisites

Ubuntu/Linux was tested. Windows commands below are unverified equivalents. Project metadata requires Python >=3.11; this execution used 3.14.4 (main, Aug 20 2026, 10:41:58) [GCC 15.2.0]. For saved-model compatibility prefer the original environment or matching pinned dependencies. Runtime includes Streamlit, pandas, NumPy, SciPy, scikit-learn, imbalanced-learn, XGBoost and joblib, plus the project's importable `scripts` modules. The full pinned requirements also include training/test packages; installing them does not train anything. See `08_SUPPORTING_SCRIPTS/environment_freeze.txt` for the actual environment.

Keep the complete project directory, especially `app.py`, `scripts/`, `requirements.txt` and `models/`. The selected heart artifact is `models/heart_paper_models/bb1b4b3f2a18d4a42257a42db84d89ebdfc23af1700d129107a442a9a181a59f.joblib` and its card is `models/heart_paper_models/bb1b4b3f2a18d4a42257a42db84d89ebdfc23af1700d129107a442a9a181a59f.json`. `models/heart_paper_selected.json` selects and verifies it. Diabetes uses `models/final_model.joblib` and `models/final_model_card.json`. `models/heart_pipeline.joblib` is only the fallback when the heart pointer is absent; it was not the heart artifact used in this demonstration. Do not remove the pointer to change predictions.

No dataset file is read during interactive inference. For reproducing the provided heart inputs, keep `splits/heart_cardio_demo_test_rows.csv`; full original datasets are `data/cardio_train.csv` and `data/diabetes_prediction_dataset.csv`. No retraining is needed. Model cards provide input categories and ranges; no `.env` is required.

## Existing environment: verified launch

```bash
cd "/home/hemchand/Major project"
source .venv/bin/activate
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

Wait for the displayed URL, open it in Chrome/Firefox, and confirm the title “PaRSEL risk demo”, model chooser and Estimate button. In another terminal, `curl http://127.0.0.1:8501/_stcore/health` should return `ok`. Selecting a model loads its saved joblib artifact automatically. Select Estimate to obtain an output; changing an input may clear an earlier prediction.

## Fresh environment

Preserve the model files and source tree. On Ubuntu, install Python and its venv support through the OS package manager if absent; then use:

```bash
cd "/home/hemchand/Major project"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Use the verified launch command above. A clean installation was not performed here. If pinned wheels are unavailable for a different Python or OS, use the verified original environment or a compatible matching environment; do not silently substitute estimator versions or retrain. See troubleshooting.

## Windows PowerShell equivalents

```powershell
Set-Location "C:\path\to\Major project"
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

Replace the Windows path with the actual copied project location. If activation is blocked, run `.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501` directly. Windows installation and model portability were not verified.

## Usage and stopping

Follow `Application_Usage_Guide.md` and the exact case inputs in `../04_TEST_CASES_AND_RESULTS/Sample_Input_Output.md`. Stop with Ctrl+C in the launching terminal, then repeat the same command to restart. Do not run the training, experiment queue, or model packaging commands for this demonstration.
