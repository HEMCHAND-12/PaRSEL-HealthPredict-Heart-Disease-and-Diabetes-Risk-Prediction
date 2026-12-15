"""Optional content-addressed cache of training transforms and resampling.

No estimator predictions or evaluation labels are stored or used as keys.
Only the fully training-fitted transformation path opts in. Files are atomic
and checksummed; interruption never publishes a partial cache entry.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from functools import cache
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@cache
def code_signature():
    files = ("training_cache.py", "paper_protocol_replication.py", "heart_track.py", "run_experiments.py",
             "components.py", "sampler_reimplementations.py", "bounded_mwmote.py")
    digest = hashlib.sha256()
    for name in files:
        digest.update((ROOT / "scripts" / name).read_bytes())
    digest.update(json.dumps({p: version(p) for p in ("numpy", "scikit-learn", "imbalanced-learn", "smote-variants")}, sort_keys=True).encode())
    return digest.hexdigest()


def _array_digest(values):
    import numpy as np
    digest = hashlib.sha256()
    for value in values:
        value = np.asarray(value)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _entry(kind, identity, build):
    import numpy as np
    directory = Path(os.environ["PARSEL_TRAINING_CACHE"])
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256((code_signature() + kind + identity).encode()).hexdigest()
    path = directory / f"{key}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata"]))
            arrays = [saved[f"array_{i}"] for i in range(metadata["count"])]
        if metadata.get("key") != key or metadata.get("sha256") != _array_digest(arrays):
            raise ValueError(f"Training cache integrity failure: {path}")
        return arrays
    arrays = [np.asarray(value) for value in build()]
    metadata = {"key": key, "kind": kind, "count": len(arrays), "sha256": _array_digest(arrays),
                "code_sha256": code_signature(), "scope": "training-only fit; evaluation labels absent"}
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("xb") as stream:
        np.savez(stream, metadata=np.array(json.dumps(metadata)), **{f"array_{i}": value for i, value in enumerate(arrays)})
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return arrays


def transform(function, track, raw_features, y, train_idx, test_idx, reducer_name, full_fit, seed):
    import numpy as np
    import pandas as pd
    if full_fit:
        raise ValueError("The training cache cannot be used for full-data reduction")
    digest = hashlib.sha256(json.dumps([track, reducer_name, seed, list(raw_features.columns), list(map(str, raw_features.dtypes))]).encode())
    for indices in (train_idx, test_idx):
        digest.update(pd.util.hash_pandas_object(raw_features.iloc[indices], index=False).to_numpy().tobytes())
        digest.update(str(len(indices)).encode())
    # Evaluation labels are deliberately excluded, including from the key.
    digest.update(np.asarray(y)[train_idx].tobytes())
    result = _entry("transform", digest.hexdigest(), lambda: function(track, raw_features, y, train_idx, test_idx, reducer_name, False, seed))
    return result[0], result[1], int(result[2]), int(result[3])


def sample(function, name, X, y, seed):
    identity = json.dumps([name, seed]) + _array_digest([X, y])
    result = _entry("resample", identity, lambda: function(name, X, y, seed))
    return result[0], result[1]


def estimator(model, X, y):
    """Reuse only identical training-fitted state; predictions are never cached."""
    import joblib
    import numpy as np
    identity = json.dumps([type(model).__module__, type(model).__name__, model.get_params(deep=True)],
                          sort_keys=True, default=str) + _array_digest([X, y])
    def build():
        buffer = io.BytesIO()
        joblib.dump(model.fit(X, y), buffer)
        return [np.frombuffer(buffer.getvalue(), dtype=np.uint8)]
    encoded = _entry("estimator", identity, build)[0]
    return joblib.load(io.BytesIO(encoded.tobytes()))
