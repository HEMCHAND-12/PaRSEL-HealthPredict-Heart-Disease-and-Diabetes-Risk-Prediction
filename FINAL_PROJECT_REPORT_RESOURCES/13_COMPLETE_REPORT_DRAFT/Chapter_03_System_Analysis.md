# Chapter 3: System Analysis

## Hardware Requirements

The delivered application uses CPU inference. A Python-capable workstation, local disk for model files and a browser are required. No measured minimum RAM or CPU requirement is established. Existing experiment configurations impose 600-second standalone and 1,800-second stacking fit limits with 2 GiB RSS for specified extension fits; these are execution budgets rather than proven application hardware minima. A GPU is not required by the demonstrated inference path.

## Software Requirements

The project metadata declares Python >=3.11. requirements.txt records a specific reproduction environment, including scikit-learn, imbalanced-learn, XGBoost and Streamlit. Model cards record Python 3.14.4 and package versions from serialization time. Package availability for a different Python release is not guaranteed. Use the supplied environment for inference; do not claim the pinned environment has been tested across operating systems.

## Functional Requirements

FR1: Select heart or diabetes. FR2: Enter the relevant feature schema. FR3: Convert readable labels to saved codes. FR4: Verify and load the selected heart artifact. FR5: Display frozen threshold choices supported by that artifact. FR6: Block implausible heart inputs. FR7: Return the score, threshold and binary class. FR8: Display the educational notice. Offline experiment and reporting workflows are separate from these runtime requirements.

## Non Functional Requirements

Traceability is supported by JSON cards and checksums. Reproducibility is supported by fixed configurations and seeds. Input consistency is supported by explicit feature order and mappings. Usability is supported by labelled widgets and units. Clinical calibration, concurrency load limits, accessibility conformance, authentication and service-level availability have not been demonstrated and must remain unverified.

## Technologies Used

Python implements all inference and experiment code. pandas and NumPy represent tables and score matrices. scikit-learn supplies transformations, linear classifiers and feature reduction. imbalanced-learn supplies SMOTE and other standard samplers. XGBoost provides the nonlinear base learner. Streamlit supplies the local UI. joblib serializes fitted objects. JSON/CSV provide configuration and evidence persistence. matplotlib produces this report’s figures.

## Libraries and Dependencies

See the copied requirements.txt for exact declarations. pyproject.toml has an empty dependencies array, so installing the package metadata alone does not install the runtime stack. The requirements file pins most direct packages but allows Streamlit >=1.41,<2.0. Model cards include joblib, which is a transitive dependency rather than a direct line in requirements.txt. Version compatibility matters when loading pickles.

## Feasibility Study

Technical feasibility is supported by the presence of loadable saved pipelines and a local Streamlit interface. Operational feasibility is suitable for supervised academic demonstration with explicit input schemas. Financial feasibility has no recorded cost study; open-source libraries and local CPU execution reduce service dependencies but do not prove zero cost. Clinical and institutional deployment feasibility remains outside the evidence.
