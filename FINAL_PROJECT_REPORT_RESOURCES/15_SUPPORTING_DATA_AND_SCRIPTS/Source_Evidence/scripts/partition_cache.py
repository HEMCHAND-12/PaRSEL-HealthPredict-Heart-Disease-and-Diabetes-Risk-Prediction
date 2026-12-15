"""Reuse exact fixed partitions, separately from caches of fitted objects.

Source labels enter the outer key solely because stratification uses them.
No scores, tuning, thresholds or learned transformation enter this cache.
Inner keys contain training labels only. Stored values are row indices.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn


def _partitions(tag, frame, labels, extra, build):
    signature = hashlib.sha256(Path(__file__).read_bytes())
    signature.update(json.dumps([tag, extra, sklearn.__version__, np.__version__, list(frame.columns)], default=str).encode())
    signature.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    signature.update(np.asarray(labels).tobytes())
    key = signature.hexdigest()
    directory = Path(os.environ["PARSEL_TRAINING_CACHE"]) / "partitions"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata"]))
            result = [(saved[f"train_{i}"], saved[f"valid_{i}"]) for i in range(metadata["count"])]
        expected = hashlib.sha256(b"".join(a.tobytes()+b.tobytes() for a,b in result)).hexdigest()
        if metadata["key"] != key or metadata["sha256"] != expected:
            raise ValueError("Partition cache checksum mismatch")
        return result
    result = list(build())
    metadata = {"key": key, "count": len(result), "sha256": hashlib.sha256(b"".join(a.tobytes()+b.tobytes() for a,b in result)).hexdigest(),
                "scope": "fixed stratified partition indices only; no model or performance selection"}
    arrays = {f"{name}_{i}": array for i,pair in enumerate(result) for name,array in zip(("train","valid"),pair,strict=True)}
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("xb") as stream:
        np.savez(stream, metadata=np.array(json.dumps(metadata)), **arrays)
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)
    return result


def outer(function, y, features, seed, protocol):
    return _partitions("outer", features, y, [seed, protocol], lambda: [function(y, features, seed, protocol)])[0]


def inner(splitter, features, y, groups):
    extra = [repr(splitter), hashlib.sha256(np.asarray(groups).tobytes()).hexdigest()]
    return _partitions("training_oof", features, y, extra,
                       lambda: list(splitter.split(np.empty((len(y),1)), y, groups)))
