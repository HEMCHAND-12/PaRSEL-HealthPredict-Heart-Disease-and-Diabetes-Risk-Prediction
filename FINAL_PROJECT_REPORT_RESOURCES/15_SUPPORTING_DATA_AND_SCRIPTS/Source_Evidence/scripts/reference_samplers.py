"""Pinned algorithm-author sources with explicitly labelled project adapters.

Downloaded code is reviewed, SHA-verified and kept outside Git. No network is
used during fitting. No claim is made that PaRSEL used these exact versions.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import threading
import types
import urllib.request
import warnings
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_X_y

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/reference_sampler_sources_v1.json"
LABEL = "algorithm-author source with project compatibility/seed/exact-count adapter; not verified PaRSEL code"
LOCK = threading.RLock()


def descriptor(root=ROOT):
    return json.loads((root / CONFIG).read_text())


def source_paths(root=ROOT):
    config = descriptor(root)
    return [root / config["cache_directory"] / item["cache_name"]
            for entry in config["sources"].values() for item in entry["files"].values()]


def fetch(root=ROOT):
    config = descriptor(root)
    folder = root / config["cache_directory"]
    folder.mkdir(parents=True, exist_ok=True)
    for entry in config["sources"].values():
        for item in entry["files"].values():
            target = folder / item["cache_name"]
            if target.exists():
                raw = target.read_bytes()
            else:
                request = urllib.request.Request(item["url"], headers={"User-Agent": "PaRSEL-reference-adapter"})
                with urllib.request.urlopen(request, timeout=30) as response:
                    raw = response.read(100_001)
                if len(raw) > 100_000:
                    raise ValueError("Reference source exceeds download cap")
                if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                    raise ValueError("Reference source checksum mismatch; no code saved")
                with target.open("xb") as stream:
                    stream.write(raw)
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError("Existing reference bytes changed; preserve and inspect")
    return [{"repo": item["repo"], "commit": item["commit"]} for item in config["sources"].values()]


def verified_source(name, root=ROOT):
    config = descriptor(root)
    entry = config["sources"][name]
    raw_source = None
    for path, item in entry["files"].items():
        target = root / config["cache_directory"] / item["cache_name"]
        if not target.exists():
            raise FileNotFoundError("Fetch pinned source first: python -m scripts.reference_samplers --fetch")
        raw = target.read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("Pinned reference source checksum mismatch")
        if path == entry["source_file"]:
            raw_source = raw
    return config, entry, raw_source


def load_module(name, root=ROOT):
    config, entry, raw = verified_source(name, root)
    module = types.ModuleType(f"parsel_pinned_{name}_{entry['commit']}")
    # Execute the reviewed, checksum-verified bytes, never setup.py or notebooks.
    exec(compile(raw, entry["repo"] + "/" + entry["source_file"], "exec"), module.__dict__)  # noqa: S102
    return module, config, entry


class LegacyArrayProxy:
    """Reproduce old NumPy's ragged object-array construction locally."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def array(values, *args, **kwargs):
        try:
            return np.array(values, *args, **kwargs)
        except ValueError:
            if args or "dtype" in kwargs or not isinstance(values, list) or not all(isinstance(v, np.ndarray) for v in values):
                raise
            return np.array(values, dtype=object, **kwargs)


class SerialExecutor:
    """Same ordered independent tasks, without unkillable pool grandchildren."""

    def __init__(self, limit=None):
        self.limit = limit

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def map(self, function, values):
        chosen = values if self.limit is None else itertools.islice(values, self.limit)
        return map(function, chosen)


def configure_module(name, module, seed, neighborhood_limit=None):
    if name == "prowras":
        module.np = LegacyArrayProxy()
        module.seed = lambda _clock_seed: np.random.seed(seed)
    else:
        module.concurrent = types.SimpleNamespace(futures=types.SimpleNamespace(
            ProcessPoolExecutor=lambda: SerialExecutor(neighborhood_limit)))


class AuthorSourceSampler(BaseEstimator):
    """Training-only binary sampler; upstream mathematics, declared adapters."""

    implementation_label = LABEL

    def __init__(self, name="prowras", scheme="LLV", random_state=42, source_root=None):
        self.name, self.scheme, self.random_state, self.source_root = name, scheme, random_state, source_root

    def fit_resample(self, X, y):
        X, y = check_X_y(X, y, dtype=float, copy=True)
        labels, counts = np.unique(y, return_counts=True)
        if len(labels) != 2:
            raise ValueError("Exactly two training classes are required")
        if self.name not in {"prowras", "loras"} or not isinstance(self.random_state, (int, np.integer)):
            raise ValueError("Unknown source or invalid fixed seed")
        root = Path(self.source_root) if self.source_root is not None else ROOT
        module, config, entry = load_module(self.name, root)
        needed = int(counts.max() - counts.min())
        self.n_features_in_ = X.shape[1]
        self.audit_ = {"implementation": LABEL, "repo": entry["repo"], "commit": entry["commit"],
                       "source_sha256": entry["files"][entry["source_file"]]["sha256"],
                       "adaptations": config["adaptations"][self.name], "requested_samples": needed,
                       "class_counts_before": counts.tolist(), "kernel_executed": False}
        if needed == 0:
            self.audit_.update(class_counts_after=counts.tolist(), upstream_generated=0, retained_generated=0)
            return X, y
        minority = labels[counts.argmin()]
        small, large = X[y == minority], X[y != minority]
        if len(small) < 2:
            raise ValueError("Reference comparison requires at least two minority training points")
        with LOCK, warnings.catch_warnings():
            old_state = np.random.get_state()
            try:
                if self.name == "prowras":
                    if self.scheme not in config["prowras_schemes"]:
                        raise ValueError("Unknown frozen ProWRAS scheme")
                    settings = config["prowras_schemes"][self.scheme]
                    maximum = 2 if settings["max_concov"] == "2" else X.shape[1]
                    configure_module(self.name, module, self.random_state)
                    output, _ = module.ProWRAS_gen(X, (y == minority).astype(int), max_levels=5,
                        convex_nbd=settings["convex_nbd"], n_neighbors=5, max_concov=maximum,
                        num_samples_to_generate=needed, theta=1., shadow=40, sigma=.005, n_jobs=1)
                    generated = np.asarray(output[:len(output)-len(X)], dtype=float)
                    self.audit_.update(scheme=self.scheme, convex_nbd=settings["convex_nbd"], max_concov=maximum)
                else:
                    per_group = math.ceil(needed / len(small))
                    groups = math.ceil(needed / per_group)
                    configure_module(self.name, module, self.random_state, groups)
                    output = module.fit_resample(large, small, k=min(len(small), 5 if len(small) < 100 else 30),
                        num_generated_points=per_group, random_state=self.random_state)
                    generated = np.asarray(output[len(small):], dtype=float)
                    self.audit_.update(generated_per_neighborhood=per_group, evaluated_neighborhoods=groups)
            finally:
                np.random.set_state(old_state)
        if generated.ndim != 2 or len(generated) < needed or not np.isfinite(generated).all():
            raise ValueError("Upstream sampler produced invalid/insufficient points; no fallback or seed retry")
        result_y = np.concatenate([y, np.full(needed, minority, dtype=y.dtype)])
        self.audit_.update(kernel_executed=True, upstream_generated=len(generated), retained_generated=needed,
                           class_counts_after=np.unique(result_y, return_counts=True)[1].tolist())
        return np.vstack([X, generated[:needed]]), result_y


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(fetch(), indent=2))
