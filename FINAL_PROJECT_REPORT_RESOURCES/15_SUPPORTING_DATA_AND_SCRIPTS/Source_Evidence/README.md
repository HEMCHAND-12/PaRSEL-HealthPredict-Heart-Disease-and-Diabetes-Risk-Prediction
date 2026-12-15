# PaRSEL heart and diabetes prediction

Working application, model/experiment code, tests and related data.
The two datasets and their result ledgers remain separate.

For a new environment, run `python3 -m venv .venv`, activate it and install
`requirements.txt` with `python -m pip install -r requirements.txt`.

```bash
source .venv/bin/activate
streamlit run app.py
make test
make queue-status
```

- `app.py`: Streamlit application using the saved pipelines.
- `scripts/`: training, sampling, evaluation, resumable queue and backup code.
- `tests/`: checks for models, training-only fitting, split isolation, attempt markers and queue recovery.
- `data/`: authoritative datasets and native Pima provenance.
- `models/`: saved pipelines and model metadata.
- `configs/`: frozen experiment settings and search budgets.
- `results/`: append-only measurements, saved predictions, attempt markers and machine state.
- `splits/`: fixed dataset partitions and demo fixtures.

```bash
PYTHONPATH=. python -m scripts.run_queue --list
PYTHONPATH=. python -m scripts.final_status --check
PYTHONPATH=. python -m scripts.backup_project
```

The backup command maintains one verified `~/Desktop/PaRSEL_project_backup.zip`.
It replaces that file only after the new archive passes validation; its checksum
is recorded in `results/backup_manifest.json`. Environments and disposable
runtime caches are excluded. Saved prediction evidence is included.

Test sets are never used for tuning. Completed configurations are skipped and
interrupted markers block rescoring. ProWRAS and LoRAS are labelled project
re-implementations in the existing ledgers. Pinned algorithm-author source
adapters are also available in `scripts/reference_samplers.py`; they include
declared compatibility, deterministic-seed and exact-count adaptations, and are
not verified PaRSEL code. Fetch the checksum-pinned sources with:

```bash
PYTHONPATH=. python -m scripts.reference_samplers --fetch
```

The downloaded source cache is ignored by Git and can be recreated from the
commits and checksums in `configs/reference_sampler_sources_v1.json`. No model
results using these adapters have been recorded. Reports and presentation
generators have been removed.

The additional heart benchmark uses original [UCI Heart Disease data](https://archive.ics.uci.edu/dataset/45/heart+disease)
(Janosi, Steinbrunn, Pfisterer & Detrano, 1989; DOI 10.24432/C52P4X; CC BY 4.0).
Native files, checksums and provenance are under `data/uci_heart/`.
Cleveland is development data; Hungary is a separate external assessment.
Its ten clinical predictors and angiographic outcome differ from the eleven-input
cardio app. It is a separately labelled extension, not the paper's unidentified
50,000-row Table 12 dataset or a replacement app model.

```bash
PYTHONPATH=. python -m scripts.fetch_heart_data
PYTHONPATH=. python -m scripts.heart_extension --dry-run
PYTHONPATH=. python -m scripts.heart_extension --run
make heart-extension-status
```

`configs/heart_extension_v1.json` freezes candidates, grouped nested CV, threshold,
source hashes and fit budgets before execution. The current cardio track uses
its existing training partition only and never rescores its old test set.
UCI models are chosen only by development CV; the selected model and the
prespecified paper LDA reference are each assessed once on Hungary. Labels from
Hungary are read only inside the marked final task. Scores cannot select models,
thresholds, features, seeds or a new dataset. Both production queue locks are used.
Fit limits are 600 seconds (standalone), 1,800 seconds (stack), and 2 GiB RSS.
Checkpoints append to `results/heart_extension.csv`; interrupted markers block
refitting and need a reviewed new version. Re-running skips terminal cells.
Complete tracks return before rebuilding CV folds or loading the fitting runtime;
partial runs refuse source/code/environment changes against their frozen receipt.
No achieved accuracy changes the fixed search budget, and 98% is not guaranteed.

The separate, fixed author-source comparison is configured in
`configs/heart_author_sampler_cv_v1.json`. It compares no balancing, the prior
ProWRAS re-implementation, and pinned ProWRAS/LoRAS author sources on the
existing cardio training split only. It uses grouped three-fold CV, fixed
PaRSEL+LDA parameters and no final test assessment:

```bash
PYTHONPATH=. python -m scripts.heart_author_sampler_cv --dry-run
PYTHONPATH=. python -m scripts.heart_author_sampler_cv --run --stop-on-error
PYTHONPATH=. python -m scripts.heart_author_sampler_cv --status
```

Each fit is marked before starting and capped at 1,800 seconds/2 GiB. Results
are separate in `results/heart_author_sampler_cv.csv`; they are not Table 12
reproduction results and cannot be used to claim 98% on the unknown snapshot.

The next frozen search (`configs/heart_native_search_v2.json`) compares native
CatBoost categories, regularized trees and modified PaRSEL settings. Its clinical
extension uses Cleveland's twelve non-angiographic predictors, including exercise
ECG/perfusion tests; `ca` and the target are forbidden predictors. Raw shared ten
predictors define groups for every candidate. Both original Swiss and VA cohorts
are assessed together once after training-only selection. Hungary remains closed.
The pooled external result includes balanced accuracy and the observed majority
class fraction because cohort class balance can make accuracy misleading. The
historical metric JSON field `majority_baseline_accuracy` describes that fraction;
it is not a classifier fitted on external labels. The generated summary also
records the constant-class baseline selected from Cleveland's training labels.

```bash
python -m scripts.heart_models_v2
python -m scripts.heart_extension --config configs/heart_native_search_v2.json --dry-run
python -m scripts.heart_extension --config configs/heart_native_search_v2.json --run
make heart-native-status
```

All versions append to `results/heart_extension.csv` with distinct configuration
keys. The earlier ledger prefix and manifests remain preserved. This clinical
extension does not establish a new accuracy for the eleven-input app.
`--status` filters measurements to the selected configuration version. Saved
values and run keys for the completed search are in
`results/heart_native_v2_summary.json`; earlier result files are preserved.
