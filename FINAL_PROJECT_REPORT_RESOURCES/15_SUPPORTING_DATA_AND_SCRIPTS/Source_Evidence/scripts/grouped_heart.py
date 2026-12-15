"""Opt-in grouped OOF heart stack; historical HeartPaRSEL is unchanged.

This class supplies group-safe folds to the existing fold-local preprocessing,
reduction and sampler path. No saved pipeline or ledger is replaced by importing
or constructing it. Evaluating this estimator requires a distinct versioned run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from scripts.heart_track import FEATURES, SEED, HeartPaRSEL


class GroupSafeHeartPaRSEL(HeartPaRSEL):
    evaluation_protocol = "heart_grouped_oof_v1"

    def __init__(self, reducer_name="none", sampler_name="ROS", seed=SEED, n_splits=5):
        super().__init__(reducer_name, sampler_name, seed)
        self.n_splits = n_splits

    def _folds(self, X: pd.DataFrame, y: np.ndarray):
        if not isinstance(self.n_splits, int) or self.n_splits < 2:
            raise ValueError("n_splits must be an integer of at least two")
        if X[FEATURES].isna().any().any():
            raise ValueError("Missing raw predictors cannot be assigned group identities")
        groups = pd.factorize(pd.MultiIndex.from_frame(X[FEATURES]), sort=False)[0]
        if len(np.unique(groups)) < self.n_splits:
            raise ValueError("Not enough unique predictor groups for n_splits")
        partitions = list(StratifiedGroupKFold(
            self.n_splits, shuffle=True, random_state=self.seed,
        ).split(X, y, groups))
        for fit, valid in partitions:
            if set(groups[fit]) & set(groups[valid]):
                raise ValueError("Predictor group spans OOF fit and validation rows")
            if len(np.unique(y[fit])) != 2 or len(np.unique(y[valid])) != 2:
                raise ValueError("Every OOF fit/validation partition must contain both classes")
        self.oof_partitions_ = [(fit.copy(), valid.copy()) for fit, valid in partitions]
        self.oof_group_codes_ = groups.copy()
        return iter(partitions)
