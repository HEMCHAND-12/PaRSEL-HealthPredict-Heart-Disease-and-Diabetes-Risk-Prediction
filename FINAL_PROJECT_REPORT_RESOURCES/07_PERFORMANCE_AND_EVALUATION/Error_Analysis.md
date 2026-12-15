# Error Analysis

For the legacy heart pipeline and deployed diabetes, false positives and false negatives are exactly the off-diagonal entries of the exported confusion matrices. Review class 1 recall to discuss missed positive records and precision to discuss positive predictions that disagree with the label. Existing data do not reveal causal explanations for these errors. Current-heart individual errors cannot be reconstructed from its summary metrics. No fabricated patient narratives are included.

Evidence: copied app.py, scripts, model cards, configuration JSON and result ledgers under 15_SUPPORTING_DATA_AND_SCRIPTS/Source_Evidence and Evaluation_Source_Data. Original relative paths in prose refer to the inspected project; report figure and table links are package-relative.
