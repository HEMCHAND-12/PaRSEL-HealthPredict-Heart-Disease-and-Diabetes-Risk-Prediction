"""Prespecified standalone true-LogitBoost rows for paper Tables 3--12.

Complements the original five-model grid without changing its definitions.
All 8 samplers x 4 reducers x 2 tracks run at fixed defaults, without selection
on their test results. Existing fold-local preprocessing/caches/markers apply.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from itertools import product
from pathlib import Path

from scripts import run_queue

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "standalone_logitboost_v1.json"


def plan():
    return [run_queue.Cell("standalone_true_LogitBoost", track, model="LogitBoost_true", sampler=sampler, reducer=reducer)
            for track, sampler, reducer in product(("diabetes", "heart"), run_queue.SAMPLERS, ("none", "RFE", "LDA", "FA"))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    config = json.loads(CONFIG.read_text())
    cells = plan()
    if not args.run:
        for cell in cells:
            print(f"{run_queue.Evidence().state(cell)[0]} {cell.key(config['version'])}; cap=600s")
        return 0
    from scripts.components import make_component_model
    parameters = make_component_model("LogitBoost_true").get_params()
    if (len(cells) != config["budget"]["cells"] or config["budget"]["timeout_seconds_per_cell"] != 600
            or any(parameters[name] != value for name, value in config["parameters"].items())):
        raise ValueError("Frozen standalone parameter/budget mismatch")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["PARSEL_MAX_FIT_RSS_MB"] = "2048"
    os.environ["PARSEL_TRAINING_CACHE"] = str(ROOT / "results" / "completion_training_cache")
    from scripts.finish_project import code_hash, warm_runtime
    frozen = {"config": config, "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
              "fitting_code_sha256": code_hash(), "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "source_sha256": {t: run_queue.source_hash(t) for t in ("diabetes", "heart")},
              "keys": [c.key(config['version']) for c in cells]}
    with run_queue.QueueLock(ROOT / "logs" / "master.lock"):
        path = ROOT / "results" / "completion_manifests" / "standalone_logitboost_v1.json"
        if path.exists():
            if json.loads(path.read_text()) != frozen:
                raise ValueError("Frozen standalone study changed; review a new version")
        else:
            run_queue.durable_marker(path, frozen)
        warm_runtime()
        result = run_queue.run(cells, retry=config['version'], stop_on_error=False)
        if result == 130:
            return result
        os.environ.pop("PARSEL_TRAINING_CACHE", None)
        os.environ.pop("PARSEL_MAX_FIT_RSS_MB", None)
        from scripts.execute_master import boundary
        boundary("standalone_true_LogitBoost")
        return result


if __name__ == "__main__":
    raise SystemExit(main())
