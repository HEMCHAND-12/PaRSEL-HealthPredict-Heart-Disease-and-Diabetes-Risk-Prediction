# Chapter 4: System Design

## System Design Explanation

The project is a local Streamlit educational demonstration of heart-disease and diabetes classification. It combines saved machine-learning pipelines with offline experiment scripts, fixed configuration files, dataset provenance and saved evaluation evidence. It does not implement patient registration, a relational database, a REST API or clinical deployment.

The heart branch of app.py calls selected_heart_paths(). Because models/heart_paper_selected.json exists, the active artifact is PaperHeartPaRSEL, not models/heart_pipeline.joblib. The pointer verifies the artifact SHA-256 and confines both artifact and card paths to models/heart_paper_models. Its base learners are PAC, Ridge, SGD and XGBoost; Random-Forest RFE follows saved numeric scaling and one-hot encoding. A project implementation of true binary LogitBoost combines the four base scores. The current threshold is fixed_0.50.

The diabetes branch loads models/final_model.joblib. Its FinalPaRSEL estimator trains four base learners with SMOTE within each out-of-fold training partition. Continuous features receive train-fitted IQR clipping; the linear-model path is scaled and the XGBoost path is unscaled. Categoricals use ordinal encoding. Its meta learner is GradientBoostingClassifier(loss="log_loss", n_estimators=100), described as a LogitBoost-style surrogate rather than canonical LogitBoost. The deployed max-F1 and screening thresholds were selected on an internal validation partition and are frozen in the saved artifact.

## Architecture Explanation

The online application loads an already-fitted pipeline and never fits on a user submission. The offline development layer holds source data, split manifests, candidate configurations and append-only ledgers. This separation is central to interpreting results: the newest experiment winner is not automatically the UI model. The pointer, rather than file modification time or highest score, determines the heart UI artifact.

There are three distinct reporting scopes: current heart configuration metrics recorded in its model card and tuning ledger; legacy heart pipeline scores saved for 14,000 rows; and diabetes deployment scores saved for 20,001 rows. The current heart card describes a training-only deterministic packaged refit whose earlier configuration was assessed on 14,001 held-out rows. Its recorded metrics do not constitute a new assessment of the serialized refit. A confusion matrix for the legacy pipeline cannot be attached to the current model.

## UML Diagrams Explanation

The editable SVG and Mermaid files describe actual modules, user actions, control flow and class composition. Use-case, sequence, class, component and deployment figures are compact relationship views; they are not claimed to be formally validated UML metamodel exports. DFD levels decompose inference from context to saved transformations. No ER diagram is applicable because the implementation has no relational database.

## Module Descriptions

app.py owns encoding, plausibility validation, artifact selection and output rendering. paper_heart_model.py implements the selected heart estimator. final_model.py implements the deployed diabetes stack. heart_track.py supplies heart preprocessing and legacy inference. logitboost.py implements binary Newton/IRLS boosting. run_experiments.py supplies base learners, preprocessing and shared metrics. training_search.py implements fixed grouped candidate search. heart_extension.py and heart_models_v2.py implement separately scoped clinical evaluation. The complete per-script inventory is under supporting resources.

![Application architecture](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/System_Architecture.png)

Figure 20. Application architecture. Arrows describe implemented control or data flow.

![Implemented PaRSEL system and evidence boundary](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Proposed_System_Architecture.png)

Figure 21. Implemented PaRSEL system and evidence boundary. Offline training is existing project functionality and was not executed for this package.

![Existing development-to-demonstration workflow](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Complete_Project_Workflow.png)

Figure 22. Existing development-to-demonstration workflow. Arrows describe implemented control or data flow.

![Runtime processing blocks](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/System_Block_Diagram.png)

Figure 23. Runtime processing blocks. Arrows describe implemented control or data flow.

![Current heart stack: inference architecture](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Model_Architecture.png)

Figure 24. Current heart stack: inference architecture. Current heart model only. Diabetes instead uses SMOTE and a GradientBoostingClassifier meta learner.

![DFD level 0: inference context](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Data_Flow_Diagram_Level_0.png)

Figure 25. DFD level 0: inference context. Arrows describe implemented control or data flow.

![DFD level 1: input-to-output decomposition](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Data_Flow_Diagram_Level_1.png)

Figure 26. DFD level 1: input-to-output decomposition. Arrows describe implemented control or data flow.

![DFD level 2: heart scoring process](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Data_Flow_Diagram_Level_2.png)

Figure 27. DFD level 2: heart scoring process. Arrows describe implemented control or data flow.

![Use cases supported by the demo](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Use_Case_Diagram.png)

Figure 28. Use cases supported by the demo. Use-case relationship view; no registration, clinician role or patient database exists.

![Inference interaction sequence](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Sequence_Diagram.png)

Figure 29. Inference interaction sequence. Numbered interaction view; heart validation blocks invalid input before scoring.

![Heart UI activity and validation branch](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Activity_Diagram.png)

Figure 30. Heart UI activity and validation branch. Arrows describe implemented control or data flow.

![Implemented estimator relationships](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Class_Diagram.png)

Figure 31. Implemented estimator relationships. Composition relationships from actual Python classes; layout is a compact class relationship view.

![Project implementation components](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Component_Diagram.png)

Figure 32. Project implementation components. Arrows describe implemented control or data flow.

![Local deployment supported by the repository](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Deployment_Diagram.png)

Figure 33. Local deployment supported by the repository. Documented local deployment; no verified cloud, REST API or database service is added.

![Current heart stacking algorithm: existing training logic](../04_SYSTEM_DESIGN_AND_ARCHITECTURE/Algorithm_Flowchart.png)

Figure 34. Current heart stacking algorithm: existing training logic. Training is explained from source only; this generator never invokes fit.
