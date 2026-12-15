"""Memory-bounded adaptation of smote-variants 1.0.1 MWMOTE.

The package's neighborhood filtering, clustering, cluster probabilities and
interpolation are retained. Two allocation-heavy steps are re-implemented:
streaming information weights and implicit random selection of cluster edges.
This is project adaptation, not unmodified reference code. Small-data parity
tests do not establish universal bitwise equivalence to an author's code.
"""
from __future__ import annotations

import numpy as np
from smote_variants import MWMOTE
from smote_variants.base._simplexsampling import random_samples_from_simplices


class MemoryBoundedMWMOTE(MWMOTE):
    implementation_label = "smote-variants 1.0.1 with project memory-bounded step re-implementations; not unmodified reference code"

    def determine_selection_probabilities(self, *, X, y, X_min, filtered_minority, nn_params):
        X_maj = X[y == self.maj_label]
        border = self.determine_border_majority(X, X_maj, filtered_minority, nn_params)
        informative = self.determine_informative_minority(X_min, X_maj, border, nn_params)
        vectors = X_min[informative]
        selection_weights = np.zeros(len(informative))
        # Same equation as the package's closeness_factor, accumulated by row.
        # Storage is O(informative_count * feature_count), not a border matrix.
        for index in border:
            distance = np.linalg.norm(X_maj[index] - vectors, axis=1) / X_maj.shape[1]
            closeness = np.minimum(1.0 / np.maximum(.1, distance), self.params["cf_th"])
            closeness *= self.params["cmax"] / self.params["cf_th"]
            selection_weights += closeness**2 / closeness.sum()
        return informative, selection_weights / selection_weights.sum()

    def _cluster_samples(self, vectors, probability, count):
        size = len(vectors)
        # The reference enumerates every ordered edge and repeats each base
        # probability size-1 times. Invert that distribution implicitly with
        # one uniform draw, retaining the reference's RNG draw count/order.
        uniform = self.random_state.random_sample(count)
        if size == 1:
            simplices = np.zeros((count, 1), dtype=int)
        else:
            probability = probability / probability.sum()
            cdf = np.cumsum(probability)
            cdf /= cdf[-1]
            base = np.minimum(np.searchsorted(cdf, uniform, side="right"), size-1)
            previous = np.where(base > 0, cdf[np.maximum(base-1, 0)], 0.)
            width = cdf[base] - previous
            offset = np.minimum(((uniform-previous)/width * (size-1)).astype(int), size-2) + 1
            # scipy.linalg.circulant(arange(size))[base, offset]
            neighbor = (base-offset) % size
            simplices = np.column_stack([base, neighbor])
        samples = random_samples_from_simplices(vectors, simplices, random_state=self.random_state)
        return self.add_gaussian_noise(samples)

    def generate_samples_in_clusters(self, *, X_min, clusters, cluster_labels, informative_minority,
                                     selection_probabilities, n_to_sample):
        if self.n_dim != 2 or self.simplex_sampling != "random" or self.within_simplex_sampling != "random":
            raise ValueError("Bounded MWMOTE supports the pinned package's default random two-vertex sampling only")
        chosen, counts = self.sample_clusters(informative_minority, selection_probabilities, cluster_labels, n_to_sample)
        samples = []
        for cluster, count in zip(chosen, counts, strict=True):
            probability = self.determine_within_prob(clusters[cluster], informative_minority, selection_probabilities)
            samples.append(self._cluster_samples(X_min[clusters[cluster]], probability, count))
        return np.vstack(samples)
