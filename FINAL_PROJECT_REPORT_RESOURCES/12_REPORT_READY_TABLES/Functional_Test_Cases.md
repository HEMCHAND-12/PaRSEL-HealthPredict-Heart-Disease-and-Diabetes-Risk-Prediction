# Functional Test Cases

Executed functional checks; source is local model inference and the selected existing test file.

| test | expected | observed | status |
| --- | --- | --- | --- |
| Heart synthetic default | Score in [0,1]; decision equals score >= threshold | {'probability': 0.1503382694296753, 'threshold': 0.5, 'predicted_class': 0, 'threshold_name': 'fixed_0.50'} | PASS |
| Heart synthetic higher pressure | Score in [0,1]; decision equals score >= threshold | {'probability': 0.9963297970624068, 'threshold': 0.5, 'predicted_class': 1, 'threshold_name': 'fixed_0.50'} | PASS |
| Diabetes synthetic default | Score in [0,1]; decision equals score >= threshold | {'probability': 0.0008910164669311492, 'threshold': 0.5864952594197529, 'predicted_class': 0, 'threshold_name': 'max_f1'} | PASS |
| Invalid heart pressure | Nonempty warnings; source blocks UI estimate | Diastolic blood pressure must be between 30 and 150 mmHg.; Diastolic blood pressure must be lower than systolic blood pressure. | PASS |
| Existing application tests | 12 tests pass | 12 passed, 1 warning in 4.84s | PASS |
