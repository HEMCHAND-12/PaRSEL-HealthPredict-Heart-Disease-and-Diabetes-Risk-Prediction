"""Offline contract tests for adapters around pinned sampler-author sources."""

import types

import numpy as np
import pytest

from scripts import reference_samplers as refs


def _fake_source(name, calls):
    if name == "prowras":
        def generate(X, labels, **kwargs):
            calls.append((X.copy(), labels.copy()))
            generated = np.random.uniform(size=(kwargs["num_samples_to_generate"] + 1, X.shape[1]))
            rows = np.vstack((generated, X[labels == 1], X[labels != 1]))
            return rows, None

        return types.SimpleNamespace(ProWRAS_gen=generate)

    def generate(majority, minority, **kwargs):
        calls.append((majority.copy(), minority.copy()))
        rng = np.random.RandomState(kwargs["random_state"])
        generated = rng.uniform(size=(kwargs["num_generated_points"] * len(minority) + 2,
                                     minority.shape[1]))
        return np.vstack((minority, generated))

    return types.SimpleNamespace(fit_resample=generate)


@pytest.mark.parametrize("name", ["prowras", "loras"])
def test_author_sampler_adapter_uses_training_rows_balances_and_is_seeded(tmp_path, monkeypatch, name):
    rng = np.random.default_rng(117)
    train = rng.normal(size=(30, 3))
    target = np.array([7] * 10 + [2] * 20)
    held_out = np.full((5, 3), 999.0)
    calls = []
    config = refs.descriptor()
    entry = config["sources"][name]

    def load_module(requested, root):
        assert requested == name
        return _fake_source(name, calls), config, entry

    monkeypatch.setattr(refs, "load_module", load_module)
    before = np.random.get_state()
    outputs = []
    audits = []
    for _ in range(2):
        sampler = refs.AuthorSourceSampler(name=name, scheme="LLV", random_state=42,
                                           source_root=tmp_path)
        X_resampled, y_resampled = sampler.fit_resample(train, target)
        outputs.append((X_resampled, y_resampled))
        audits.append(sampler.audit_)

    np.testing.assert_array_equal(np.random.get_state()[1], before[1])
    np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
    np.testing.assert_array_equal(outputs[0][1], outputs[1][1])
    np.testing.assert_array_equal(outputs[0][0][:len(train)], train)
    assert not np.any(calls[0][0] == held_out[0, 0])
    assert np.unique(outputs[0][1], return_counts=True)[1].tolist() == [20, 20]
    assert audits[0]["kernel_executed"] is True
    assert audits[0]["implementation"] == refs.LABEL
    assert audits[0]["retained_generated"] == 10


def test_balanced_training_data_is_returned_without_sampling(tmp_path, monkeypatch):
    X = np.arange(24, dtype=float).reshape(8, 3)
    y = np.array([0, 1] * 4)
    config = refs.descriptor()
    entry = config["sources"]["prowras"]
    monkeypatch.setattr(refs, "load_module", lambda *args: (types.SimpleNamespace(), config, entry))

    result_X, result_y = refs.AuthorSourceSampler(source_root=tmp_path).fit_resample(X, y)

    np.testing.assert_array_equal(result_X, X)
    np.testing.assert_array_equal(result_y, y)


def test_author_sampler_rejects_multiclass_training_targets(tmp_path, monkeypatch):
    config = refs.descriptor()
    entry = config["sources"]["prowras"]
    monkeypatch.setattr(refs, "load_module", lambda *args: (types.SimpleNamespace(), config, entry))
    X = np.arange(18, dtype=float).reshape(6, 3)

    with pytest.raises(ValueError, match="two training classes"):
        refs.AuthorSourceSampler(source_root=tmp_path).fit_resample(X, np.array([0, 1, 2, 0, 1, 2]))
