# README

This package explains the inspected PaRSEL project without requiring source-code analysis. Start with Project_Quick_Overview and Important_Project_Information, then read the report preparation guide and eight chapter drafts.

- `00_START_HERE/`: Entry point, caveats, indices and final verification
- `01_PROJECT_OVERVIEW/`: Title, abstract, problem, scope and contributions
- `02_LITERATURE_SURVEY/`: Verified base reference and evidence-aware comparison
- `03_SYSTEM_REQUIREMENTS/`: Runtime requirements and feasibility
- `04_SYSTEM_DESIGN_AND_ARCHITECTURE/`: Architecture, UML relationship views and editable sources
- `05_DATASET_AND_PREPROCESSING/`: All local dataset profiles and preprocessing figures
- `06_METHODOLOGY_AND_IMPLEMENTATION/`: Actual algorithms, formulas, code extracts and run guide
- `07_PERFORMANCE_AND_EVALUATION/`: Saved-score metrics and correctly scoped evaluation figures
- `08_COMPARATIVE_ANALYSIS/`: Categorical method and capability comparison
- `09_PROJECT_SCREENSHOTS_AND_OUTPUTS/`: Actual app captures and functional test records
- `10_RESULTS_AND_DISCUSSION/`: Technical discussion, limitations and summary graphics
- `11_CONCLUSION_AND_FUTURE_SCOPE/`: Conclusion and clearly future enhancements
- `12_REPORT_READY_TABLES/`: CSV and Markdown versions of reusable tables
- `13_COMPLETE_REPORT_DRAFT/`: Integrated eight-chapter Markdown and editable Word draft
- `14_VIVA_AND_PRESENTATION_RESOURCES/`: Viva answers, explanation scripts and slide outline
- `15_SUPPORTING_DATA_AND_SCRIPTS/`: Reproduction scripts, source evidence, provenance and checks

Recommended report order: literature and problem → dataset and method → architecture and implementation → functional tests and scoped evaluation → limitations and future work. Use Master_Figure_Index.csv and Master_Table_Index.csv for captions, purpose, interpretation, source and recommended chapter. Skipped_Resources.md explains unavailable items. The package does not include original model binaries or row-level datasets.

There are three distinct reporting scopes: current heart configuration metrics recorded in its model card and tuning ledger; legacy heart pipeline scores saved for 14,000 rows; and diabetes deployment scores saved for 20,001 rows. The current heart card describes a training-only deterministic packaged refit whose earlier configuration was assessed on 14,001 held-out rows. Its recorded metrics do not constitute a new assessment of the serialized refit. A confusion matrix for the legacy pipeline cannot be attached to the current model.
