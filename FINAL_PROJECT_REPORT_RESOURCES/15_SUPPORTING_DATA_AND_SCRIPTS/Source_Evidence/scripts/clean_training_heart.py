"""Optional, train-only cleaning_rules_v1 for the paper-aligned heart pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.heart_track import FEATURES
from scripts.paper_heart_model import PaperHeartPaRSEL


class CleanTrainingPaperHeart(PaperHeartPaRSEL):
    """Keep raw prediction rows; apply the prespecified rules only during fit."""

    def fit(self, X, y):
        from scripts.heart_clean_v1 import TARGET, clean_with_waterfall
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Raw heart predictors must be a DataFrame")
        labels = np.asarray(y)
        if len(labels) != len(X) or set(np.unique(labels)) != {0, 1}:
            raise ValueError("Observed binary training labels are required")
        frame = X[FEATURES].copy()
        # ID is not a predictor; positional identity is only for the cleaner's
        # schema. Its duplicate rule explicitly ignores ID, as in clean_v1.
        frame.insert(0, "id", np.arange(len(frame)))
        frame[TARGET] = labels
        cleaned, waterfall = clean_with_waterfall(frame)
        self.cleaning_rules_ = "cleaning_rules_v1"
        self.cleaning_audit_ = waterfall
        self.training_rows_before_ = len(frame)
        self.training_rows_after_ = len(cleaned)
        return super().fit(cleaned[FEATURES].reset_index(drop=True), cleaned[TARGET].to_numpy(dtype=int))


def make_heart_pipeline(candidate, config, cleaning_rules="none"):
    if cleaning_rules == "none":
        return PaperHeartPaRSEL(candidate, config)
    if cleaning_rules == "cleaning_rules_v1":
        return CleanTrainingPaperHeart(candidate, config)
    raise ValueError("Unknown cleaning option; use none or cleaning_rules_v1")
