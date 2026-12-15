"""ProWRAS and LoRAS: re-implementation, not reference code.

Numeric binary training arrays only. Used as an imblearn pipeline sampler inside
training folds; there is deliberately no validation/test or transform argument.
Sources: Bej et al., ProWRAS (arXiv:2107.07349) and LoRAS
(doi:10.1007/s10994-020-05913-4). Project defaults are not author-code equivalence.
ProWRAS uses largest-remainder allocation for the exact class deficit; local
shadow noise is 0.005 times training-minority feature standard deviation.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_X_y

LABEL = "re-implementation, not reference code"


def _binary_data(X, y):
    X, y = check_X_y(X, y, dtype=float, copy=True)
    labels, counts = np.unique(y, return_counts=True)
    if len(labels) != 2:
        raise ValueError("Exactly two target classes are required")
    minority = labels[np.argmin(counts)]
    return X, y, minority, int(max(counts) - min(counts))


def _positive_integer(value, name):
    if not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _shadow_convex(cluster, count, rng, *, neighbors, shadows, affine, sigma):
    """Local Gaussian shadows and positive Dirichlet convex combinations."""
    if count == 0:
        return np.empty((0, cluster.shape[1]))
    neighborhoods = NearestNeighbors(n_neighbors=min(neighbors, len(cluster))).fit(cluster).kneighbors(cluster, return_distance=False)
    generated = np.empty((count, cluster.shape[1]))
    for i in range(count):
        local = cluster[neighborhoods[rng.randint(len(cluster))]]
        pool = np.repeat(local, shadows, axis=0)
        pool = pool + rng.normal(size=pool.shape) * sigma
        chosen = pool[rng.choice(len(pool), size=affine, replace=True)]
        generated[i] = rng.dirichlet(np.ones(affine)) @ chosen
    return generated


class LoRASReimplementation(BaseEstimator):
    """Localized affine Gaussian shadows; re-implementation, not reference code."""

    implementation_label = LABEL

    def __init__(self, *, n_neighbors=5, n_shadow=10, n_affine=None,
                 noise_scale=0.005, random_state=42):
        self.n_neighbors = n_neighbors
        self.n_shadow = n_shadow
        self.n_affine = n_affine
        self.noise_scale = noise_scale
        self.random_state = random_state

    def fit_resample(self, X, y):
        for name in ("n_neighbors", "n_shadow"):
            _positive_integer(getattr(self, name), name)
        if self.n_affine is not None:
            _positive_integer(self.n_affine, "n_affine")
        if not np.isfinite(self.noise_scale) or self.noise_scale < 0:
            raise ValueError("noise_scale must be finite and nonnegative")
        X, y, minority, needed = _binary_data(X, y)
        self.n_features_in_ = X.shape[1]
        self.class_counts_before_ = dict(zip(*np.unique(y, return_counts=True), strict=True))
        if needed == 0:
            return X, y
        cluster = X[y == minority]
        self.noise_std_ = self.noise_scale * cluster.std(axis=0)
        generated = _shadow_convex(cluster, needed, check_random_state(self.random_state),
                                  neighbors=self.n_neighbors, shadows=self.n_shadow,
                                  affine=self.n_affine or X.shape[1], sigma=self.noise_std_)
        return np.vstack([X, generated]), np.concatenate([y, np.full(needed, minority, dtype=y.dtype)])


class ProWRASReimplementation(BaseEstimator):
    """Proximity-layered affine shadows; re-implementation, not reference code."""

    implementation_label = LABEL

    def __init__(self, *, max_levels=5, n_boundary_neighbors=5, theta=1.0,
                 n_neighbors=5, n_shadow=10, max_conv=10, noise_scale=0.005,
                 random_state=42):
        self.max_levels = max_levels
        self.n_boundary_neighbors = n_boundary_neighbors
        self.theta = theta
        self.n_neighbors = n_neighbors
        self.n_shadow = n_shadow
        self.max_conv = max_conv
        self.noise_scale = noise_scale
        self.random_state = random_state

    def fit_resample(self, X, y):
        for name in ("max_levels", "n_boundary_neighbors", "n_neighbors", "n_shadow", "max_conv"):
            _positive_integer(getattr(self, name), name)
        if not np.isfinite(self.theta) or self.theta <= 0:
            raise ValueError("theta must be finite and positive")
        if not np.isfinite(self.noise_scale) or self.noise_scale < 0:
            raise ValueError("noise_scale must be finite and nonnegative")
        X, y, minority, needed = _binary_data(X, y)
        self.n_features_in_ = X.shape[1]
        self.class_counts_before_ = dict(zip(*np.unique(y, return_counts=True), strict=True))
        self.cluster_indices_ = []
        self.cluster_weights_ = np.empty(0)
        if needed == 0:
            return X, y
        remaining = np.flatnonzero(y == minority)
        majority = X[y != minority]
        # Bej et al. Algorithm 2: peel unions of minority neighborhoods around
        # majority points, rather than substituting k-means for proximity layers.
        for _ in range(self.max_levels - 1):
            if not len(remaining):
                break
            nn = NearestNeighbors(n_neighbors=min(len(remaining), self.n_boundary_neighbors)).fit(X[remaining])
            selected = np.unique(nn.kneighbors(majority, return_distance=False))
            self.cluster_indices_.append(remaining[selected])
            remaining = np.delete(remaining, selected)
        if len(remaining):
            self.cluster_indices_.append(remaining)
        weights = np.exp(-self.theta * np.arange(len(self.cluster_indices_)))
        self.cluster_weights_ = weights / weights.sum()
        # Largest remainder allocation fixes ceil overshoot while preserving the
        # requested exact class count. Ties use layer order, not test information.
        expected = needed * self.cluster_weights_
        allocated = np.floor(expected).astype(int)
        allocated[np.argsort(-(expected - allocated), kind="stable")[:needed - allocated.sum()]] += 1
        self.cluster_allocations_ = allocated
        rng = check_random_state(self.random_state)
        sigma = self.noise_scale * X[y == minority].std(axis=0)
        generated = []
        for indices, weight, count in zip(self.cluster_indices_, self.cluster_weights_, allocated, strict=True):
            conv = int(np.ceil(self.max_conv * weight / max(self.cluster_weights_)))
            use_shadows = conv >= X.shape[1]
            generated.append(_shadow_convex(X[indices], count, rng,
                             neighbors=self.n_neighbors, shadows=self.n_shadow if use_shadows else 1,
                             affine=conv if use_shadows else 2,
                             sigma=sigma if use_shadows else np.zeros(X.shape[1])))
        return np.vstack([X, *generated]), np.concatenate([y, np.full(needed, minority, dtype=y.dtype)])
