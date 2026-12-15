"""Synthetic parity and bounded allocation checks; no benchmark/test data."""
import numpy as np
import pytest
from smote_variants import MWMOTE

from scripts.bounded_mwmote import MemoryBoundedMWMOTE


@pytest.mark.parametrize("seed", [0, 7, 42])
@pytest.mark.parametrize("dimensions", [1, 4])
def test_bounded_sampler_matches_package_on_small_training_data(seed, dimensions):
    rng = np.random.RandomState(25)
    X = rng.normal(size=(75, dimensions))
    y = np.array([0]*50+[1]*25)
    original = MWMOTE(random_state=seed).sample(X, y)
    bounded = MemoryBoundedMWMOTE(random_state=seed).sample(X, y)
    np.testing.assert_allclose(bounded[0], original[0], atol=1e-12)
    np.testing.assert_array_equal(bounded[1], original[1])
    assert np.bincount(bounded[1]).tolist() == [50, 50]


def test_large_cluster_never_enumerates_all_edges(monkeypatch):
    import smote_variants.base._simplexsampling as sampling

    def forbidden(*args, **kwargs):
        raise AssertionError("Dense simplex enumeration must not be called")
    monkeypatch.setattr(sampling, "all_neighbor_simplices_real_idx", forbidden)
    X = np.arange(10000, dtype=float).reshape(5000, 2)
    probability = np.ones(len(X))/len(X)
    a = MemoryBoundedMWMOTE(random_state=42)._cluster_samples(X, probability, 60)
    b = MemoryBoundedMWMOTE(random_state=42)._cluster_samples(X, probability, 60)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (60, 2) and np.isfinite(a).all()


def test_singleton_cluster_matches_package_random_state_consumption():
    from scipy.linalg import circulant

    X = np.array([[3., 7.]])
    reference, bounded = MWMOTE(random_state=42), MemoryBoundedMWMOTE(random_state=42)
    a = reference.sample_simplex(X, indices=circulant(np.arange(1)), n_to_sample=5, base_weights=np.ones(1))
    b = bounded._cluster_samples(X, np.ones(1), 5)
    np.testing.assert_array_equal(a, b)
    assert reference.random_state.random_sample() == bounded.random_state.random_sample()
