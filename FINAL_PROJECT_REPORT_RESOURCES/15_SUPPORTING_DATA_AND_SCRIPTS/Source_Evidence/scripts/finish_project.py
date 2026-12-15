"""Execute the remaining prespecified project cells under frozen resource limits."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
from importlib.metadata import version
from pathlib import Path

from scripts import run_queue

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "completion_v3.json"
FIT_FILES = ("finish_project.py", "run_queue.py", "components.py", "bounded_mwmote.py", "training_cache.py",
             "hard_timeout.py", "paper_protocol_replication.py", "run_experiments.py", "heart_track.py",
             "sampler_reimplementations.py", "logitboost.py", "external_validation.py", "partition_cache.py")


def code_hash():
    return hashlib.sha256(b"".join((ROOT / "scripts" / name).read_bytes() for name in FIT_FILES)).hexdigest()


def warm_runtime():
    # Libraries are loaded before forking to share their read-only pages.
    # This imports definitions only; no data fitting or test scoring occurs.
    for name in ("scripts.paper_protocol_replication", "scripts.bounded_mwmote", "scripts.external_validation",
                 "xgboost", "lightgbm", "catboost"):
        importlib.import_module(name)


def status():
    evidence = run_queue.Evidence()
    unique = {cell.identity: cell for cell in run_queue.plan()}
    counts = {name: 0 for name in ("done", "pending", "blocked")}
    for cell in unique.values():
        state, _ = evidence.state(cell)
        counts[state] += 1
    return counts


def receipt(config, state, job=None):
    result = {"checked": run_queue.now(), "config": config["id"], "state": state, "job": job,
              "coverage": status(), "scope": "Original J1-J9 required queue; historical exhaustive protocol audit remains optional",
              "memory_limit_mb": config["memory_limit_mb"], "sampling_adapter": "Labelled bounded MWMOTE; original interrupted markers retained"}
    (ROOT / "results" / "state" / "completion_run.json").write_text(json.dumps(result, indent=2)+"\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--status", action="store_true")
    parser.add_argument("--only", choices=("J4", "J9", "J5", "J7"))
    args = parser.parse_args(argv)
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    if (config["memory_limit_mb"] != 2048 or config["standalone_timeout_seconds"] != 600
            or config["stack_timeout_seconds"] != 1800 or config["threads"] != 1):
        raise ValueError("Unreviewed completion resource configuration")
    jobs = [args.only] if args.only else config["jobs"]
    if args.status:
        print(json.dumps(status(), indent=2))
        return 0
    if args.dry_run:
        for job in jobs:
            run_queue.display(run_queue.selected(run_queue.plan(), only=job), config["attempt_version"], dry=True)
        return 0
    current = status()
    if not (current["pending"] or current["blocked"]):
        from scripts.execute_master import job_success
        from scripts.final_status import integrity
        baseline = json.loads((ROOT / "results" / "state" / "execution_baseline.json").read_text())
        errors = integrity(ROOT, baseline)
        if errors:
            raise RuntimeError(f"LEDGER STOP: {errors}")
        print("All required configurations already have terminal evidence; no fitting or scoring performed")
        return 0 if all(job_success(run_queue.selected(run_queue.plan(), only=job)) for job in jobs) else 2
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(config["threads"])
    os.environ["PARSEL_MAX_FIT_RSS_MB"] = str(config["memory_limit_mb"])
    os.environ["PARSEL_TRAINING_CACHE"] = str(ROOT / config["training_cache"])
    digest = code_hash()
    frozen = {"config": config, "config_sha256": hashlib.sha256(raw).hexdigest(), "code_sha256": digest,
              "sources": {track: run_queue.source_hash(track) for track in ("diabetes", "heart")},
              "pima_sha256": hashlib.sha256((ROOT / "data" / "pima.csv").read_bytes()).hexdigest(),
              "versions": {name: version(name) for name in ("numpy", "scikit-learn", "imbalanced-learn", "smote-variants", "xgboost", "lightgbm", "catboost")}}
    manifest = ROOT / "results" / "completion_manifests" / f"{config['id']}.json"
    with run_queue.QueueLock(ROOT / "logs" / "master.lock"):
        if manifest.exists():
            if json.loads(manifest.read_text()) != frozen:
                raise ValueError("Frozen completion manifest changed; new reviewed version required")
        else:
            run_queue.durable_marker(manifest, frozen)
        warm_runtime()
        from scripts.execute_master import boundary, consecutive_failures, job_success
        failures = 0
        for job in jobs:
            if digest != code_hash():
                raise ValueError("Fitting source changed during completion; no further cells launched")
            if shutil.disk_usage(ROOT).free < 1024**3:
                raise RuntimeError("DISK STOP: less than 1 GiB free")
            cells = run_queue.selected(run_queue.plan(), only=job)
            print(f"COMPLETION START {job}; fixed {config['memory_limit_mb']} MiB RSS limit; no terminal retries", flush=True)
            state = {"pid": os.getpid(), "job": job, "status": "running", "started": run_queue.now(),
                     "config": str(CONFIG.relative_to(ROOT)), "memory_limit_mb": config["memory_limit_mb"]}
            path = ROOT / "logs" / "completion_state.json"
            path.write_text(json.dumps(state, indent=2)+"\n")
            code = run_queue.run(cells, retry=config["attempt_version"], stop_on_error=False,
                                 max_wall_seconds=config["j7_wall_seconds"] if job == "J7" else None)
            state.update(status="interrupted" if code == 130 else "done" if job_success(cells) else "terminal failures or incomplete",
                         ended=run_queue.now(), exit_code=code)
            path.write_text(json.dumps(state, indent=2)+"\n")
            if code == 130:
                receipt(config, "interrupted", job)
                return code
            receipt(config, "running", job)
            runtime_environment = {key: os.environ.pop(key) for key in ("PARSEL_TRAINING_CACHE", "PARSEL_MAX_FIT_RSS_MB")}
            try:
                boundary(f"completion_{job}")
            finally:
                os.environ.update(runtime_environment)
            success = job_success(cells)
            failures = consecutive_failures(failures, success)
            print(f"COMPLETION END {job}: {state['status']}; coverage={status()}", flush=True)
            if failures >= 3:
                print("STOP: three consecutive unsuccessful jobs", flush=True)
                return 2
        if args.only:
            return 0 if job_success(run_queue.selected(run_queue.plan(), only=args.only)) else 2
        complete = not (status()["pending"] or status()["blocked"])
        receipt(config, "all required cells terminal" if complete else "incomplete")
        runtime_environment = {key: os.environ.pop(key) for key in ("PARSEL_TRAINING_CACHE", "PARSEL_MAX_FIT_RSS_MB")}
        try:
            boundary("completion_FINAL")
        finally:
            os.environ.update(runtime_environment)
        return 0 if complete else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError) as error:
        print(f"COMPLETION STOP: {error}", flush=True)
        raise SystemExit(2) from error
