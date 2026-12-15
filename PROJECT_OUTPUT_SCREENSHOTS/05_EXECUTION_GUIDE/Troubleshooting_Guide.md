# Troubleshooting

- Missing Streamlit or imports: use `"/home/hemchand/Major project/.venv/bin/python" -m pip check`, then launch with that same interpreter. Install requirements only in the chosen environment. The verified environment passed dependency checks.
- Missing model: confirm the model/card paths in How_To_Run_Application.md. Restore original artifacts from the project backup; do not train replacement models. A heart verification error means the selected artifact or pointer needs checking against the original files.
- Custom module unavailable while unpickling: launch from the project root, keep `scripts/` intact and use the original library versions. Do not copy only app.py and the joblib file.
- Port 8501 busy: inspect `ss -ltnp 'sport = :8501'`. Use the existing intended instance or launch on `--server.port 8502`, then open http://127.0.0.1:8502. Do not terminate unrelated processes.
- Invalid heart pressures: keep diastolic below systolic, height 100–250 cm, weight 20–300 kg, systolic 60–250 mmHg and diastolic 30–150 mmHg. Equal pressures were verified to block prediction. Age and diabetes numeric widgets enforce their saved-card limits.
- File not found: `cd "/home/hemchand/Major project"` first and quote paths containing spaces. Preserve relative model paths and pointer metadata.
- Browser fails: check the server log and `curl http://127.0.0.1:8501/_stcore/health`. This run returned `ok`. The local address is reachable only on the execution machine.
- Screenshot automation dependency: Playwright was absent in the project environment. Resolved without changing project dependencies by installing it in `/tmp/project-screenshot-tools` and using existing `/usr/bin/google-chrome`.
- Screenshot rerun: create an isolated tools environment with `python3 -m venv /tmp/project-screenshot-tools`, `/tmp/project-screenshot-tools/bin/pip install playwright`; then, with the app running, run `/tmp/project-screenshot-tools/bin/python PROJECT_OUTPUT_SCREENSHOTS/08_SUPPORTING_SCRIPTS/capture_browser.py`. The capture script assumes installed Chrome at `/usr/bin/google-chrome`.

Only missing browser automation tooling was encountered and resolved. Fresh OS installs and Windows execution remain unverified; do not interpret the suggested diagnostic steps as failures observed during this run.
