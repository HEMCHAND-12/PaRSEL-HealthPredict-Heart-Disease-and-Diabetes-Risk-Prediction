"""Execute the authorised job order with integrity checks and local-only commits.

Run under tmux or setsid/nohup. Never retries a failed cell. After three
consecutive unsuccessful jobs, or any integrity/check failure, stop launching.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from scripts import final_status, run_queue

ROOT = Path(__file__).resolve().parents[1]
ORDER = ("J2", "J3", "J6", "J4", "J8", "J5", "J7", "J9")


def job_success(cells):
    evidence = run_queue.Evidence()
    states = [evidence.state(c) for c in cells]
    return bool(states) and all(state == "done" and "failed" not in reason for state, reason in states)


def command(*args, allow_flags=False):
    print("COMMAND:", " ".join(map(str, args)), flush=True)
    result = subprocess.run(args, cwd=ROOT, text=True, check=False)
    if result.returncode and not allow_flags:
        raise RuntimeError(f"Check/packaging failed ({result.returncode}): {args}")
    return result.returncode


def commit_paths():
    """Explicit allowlist excludes source data, archives, caches and config.json."""
    candidates = [ROOT / "scripts", ROOT / "tests", ROOT / "configs", ROOT / "Makefile"]
    candidates += [ROOT / "results" / "state"]
    candidates += [ROOT / "results" / f"{name}.csv" for name in final_status.RESULT_NAMES]
    candidates += [ROOT / "results" / name for name in ("component_attempts", "paper_protocol_attempts", "queue_attempts", "tuning_cv_attempts", "tuning_final_attempts", "tuning_manifests", "external_attempts", "model_packaging_attempts")]
    candidates += [ROOT / "models" / "heart_paper_models", ROOT / "models" / "heart_paper_selected.json"]
    candidates += [ROOT / "models" / "shared_feature_models", ROOT / "models" / "heart_clean_models", ROOT / "results" / "completion_manifests", ROOT / "results" / "heart_cleaning_attempts"]
    # Individual tracked/untracked files, never recursive cache/zip additions.
    all_paths = []
    for path in candidates:
        entries = path.rglob("*") if path.is_dir() else [path]
        for entry in entries:
            allowed_type = entry.suffix in {".py", ".json", ".csv", ".txt"} or (entry.suffix == ".joblib" and entry.parent in (ROOT / "models" / "heart_paper_models", ROOT / "models" / "shared_feature_models", ROOT / "models" / "heart_clean_models"))
            if entry.is_file() and allowed_type and not any(p in entry.parts for p in ("__pycache__", ".pytest_cache", ".ruff_cache")):
                all_paths.append(str(entry.relative_to(ROOT)))
        if path.is_file() and path.name == "Makefile":
            all_paths.append("Makefile")
    return sorted(set(all_paths))


def boundary(job):
    baseline = json.loads((ROOT / "results" / "state" / "execution_baseline.json").read_text())
    errors = final_status.integrity(ROOT, baseline)
    if errors:
        raise RuntimeError(f"LEDGER STOP: {errors}")
    command(sys.executable, "-m", "scripts.final_status", "--check")
    command(sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider")
    command(str(ROOT / ".venv" / "bin" / "ruff"), "check", "--no-cache", ".")
    # Native append-only CSVs use CRLF. Preserve those evidence bytes.
    whitespace = "core.whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol"
    command("git", "-c", whitespace, "diff", "--check")
    paths = commit_paths()
    already_staged = subprocess.check_output(["git", "diff", "--cached", "--name-only"], cwd=ROOT, text=True).splitlines()
    if set(already_staged) - set(paths):
        raise RuntimeError("Staged files outside the authorised evidence/code allowlist; preserving them")
    changes = subprocess.check_output(["git", "status", "--short", "--untracked-files=all", "--", *paths], cwd=ROOT, text=True)
    print("ELIGIBLE MODIFIED FILES BEFORE STAGING:\n" + changes, flush=True)
    command("git", "add", "--", *paths)
    command("git", "-c", whitespace, "diff", "--cached", "--check")
    staged = subprocess.check_output(["git", "diff", "--cached", "--name-only"], cwd=ROOT, text=True)
    print("STAGED BEFORE LOCAL COMMIT:\n" + staged, flush=True)
    if staged.strip():
        command("git", "commit", "-m", f"Record {job} execution evidence and integrity checks")


def consecutive_failures(previous, success):
    return 0 if success else previous + 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-job", choices=ORDER, default="J6")
    parser.add_argument("--until-job", choices=ORDER, default="J9")
    parser.add_argument("--j7-wall-seconds", type=float, default=86400)
    parser.add_argument("--boundary-only", choices=ORDER)
    parser.add_argument("--exclude-sampler", action="append", default=[], choices=run_queue.SAMPLERS,
                        help="Omit component cells using this sampler; excluded configurations stay not run")
    args = parser.parse_args(argv)
    if args.j7_wall_seconds <= 0 or ORDER.index(args.from_job) > ORDER.index(args.until_job):
        parser.error("Invalid execution range/budget")
    state_path = ROOT / "logs" / "master_state.json"
    failures = 0
    with run_queue.QueueLock(ROOT / "logs" / "master.lock"):
        if args.boundary_only:
            boundary(args.boundary_only)
            return 0
        for job in ORDER[ORDER.index(args.from_job):ORDER.index(args.until_job)+1]:
            if shutil.disk_usage(ROOT).free < 1024**3:
                raise RuntimeError("DISK STOP: less than 1 GiB free")
            requested = run_queue.selected(run_queue.plan(), only=job)
            cells = run_queue.selected(requested, exclude_samplers=args.exclude_sampler)
            excluded = len(requested)-len(cells)
            if job == "J9":
                from scripts.external_validation import readiness
                reason = readiness(ROOT)
                if reason:
                    print(f"J9 BLOCKED: {reason}", flush=True)
                    print(f"{job}: {reason}", flush=True)
                    continue
            state = {"pid": os.getpid(), "job": job, "status": "running", "started": run_queue.now(), "consecutive_failures": failures,
                     "excluded_cells": excluded, "excluded_samplers": args.exclude_sampler}
            state_path.write_text(json.dumps(state, indent=2) + "\n")
            print(f"MASTER START {job}", flush=True)
            if excluded:
                print(f"EXCLUDED {excluded} {job} cells by sampler filter; remain not run, not complete", flush=True)
            if not cells:
                state.update(status="not run", ended=run_queue.now())
                state_path.write_text(json.dumps(state, indent=2) + "\n")
                boundary(job)
                continue
            code = run_queue.run(cells, stop_on_error=True, max_wall_seconds=args.j7_wall_seconds if job == "J7" else None)
            if code == 130:
                state.update(status="interrupted", exit_code=code, ended=run_queue.now())
                state_path.write_text(json.dumps(state, indent=2) + "\n")
                print("MASTER STOP: interrupted, markers retained", flush=True)
                return code
            success = job_success(cells)
            failures = consecutive_failures(failures, success)
            state.update(status=("partial" if excluded else "done") if success else "incomplete", exit_code=code, ended=run_queue.now(), consecutive_failures=failures)
            state_path.write_text(json.dumps(state, indent=2) + "\n")
            boundary(job)
            print(f"MASTER END {job}: {state['status']} consecutive_failures={failures}", flush=True)
            if failures >= 3:
                print("MASTER STOP: three consecutive unsuccessful jobs; no retry", flush=True)
                return 2
        boundary("FINAL")
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError) as error:
        print(f"MASTER STOP: {error}", file=sys.stderr, flush=True)
        raise SystemExit(2) from error
