# Performance Metrics

Metrics are proportions in [0,1]. Current heart card and legacy heart predictions describe different artifacts and partitions.

| assessment | scope | test_rows | threshold | accuracy | precision | recall | f1 | roc_auc | average_precision | balanced_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diabetes deployed | recomputed from existing saved scores | 20001 | 0.5864952594197529 | 0.9694515274236288 | 0.9689922480620154 | 0.6617647058823529 | 0.7864383082838169 | 0.9709521176920578 | 0.85637447392162 | 0.8298988001298546 |
| Heart legacy pipeline | recomputed from existing saved scores | 14000 | 0.3697332228393231 | 0.7052857142857143 | 0.6707520228462637 | 0.8057461406518011 | 0.7320779220779221 | 0.7878264919433444 | 0.7679316754077494 | 0.7053430874589673 |
| Heart currently selected configuration | historical configuration measurement; packaged refit not re-evaluated | 14001 | 0.5 | 0.7330190700664239 | 0.7734138972809668 | 0.6586620926243568 | 0.7114404817044928 | 0.799329738335233 | nan | nan |
