"""Frozen paper-aligned heart search: training CV accuracy, one final evaluation.

The paper's reported accuracy is a comparison value, never a stopping criterion.
This command shares the production queue lock and durable tuning checkpoints.
"""
from __future__ import annotations

import argparse
import json
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from scripts import run_queue, training_search

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "heart_paper_accuracy_v1.json"


def validate(config):
    if (config["id"] != "heart_paper_accuracy_v1" or config["selection_metric"] != "accuracy"
            or config["sampling_policy"] != "exact_balance"
            or any(c["model"] != "PaRSEL" or c["meta"] != "LogitBoost_true" for c in config["candidates"])):
        raise ValueError("Paper-aligned heart search must retain the frozen PaRSEL/true-LogitBoost design")


def wait_for_unit(unit, timeout=18000):
    """Wait for a previous user service to finish; never overlap queue owners."""
    if not re.fullmatch(r"[A-Za-z0-9_.@-]+\.service", unit):
        raise ValueError("Invalid prerequisite service name")
    deadline = time.monotonic() + timeout
    print(f"WAITING for {unit}; no fitting or attempt claims until it completes", flush=True)
    while True:
        result = subprocess.run(["systemctl", "--user", "show", unit, "-p", "LoadState", "-p", "ActiveState", "-p", "ExecMainStatus"],
                                capture_output=True, text=True, timeout=10, check=True)
        state = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
        if state.get("LoadState") != "loaded":
            raise RuntimeError("Prerequisite service is missing; inspect its outcome before resuming")
        if state.get("ActiveState") not in {"active", "activating", "deactivating"}:
            if state.get("ActiveState") != "inactive" or state.get("ExecMainStatus") != "0":
                raise RuntimeError(f"Prerequisite service did not complete successfully: {state}")
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("Prerequisite service wait budget expired; no fitting started")
        time.sleep(20)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--status", action="store_true")
    parser.add_argument("--retry-version", help="Explicit reviewed recovery version; terminal evaluations are never repeated")
    parser.add_argument("--after-unit", help="Wait for a named systemd user service to finish successfully before claiming the queue lock")
    parser.add_argument("--finish-checks", action="store_true", help="Regenerate all exports, audit, test and commit locally when the search ends")
    args = parser.parse_args(argv)
    if args.retry_version and not re.fullmatch(r"[A-Za-z0-9_-]+", args.retry_version):
        parser.error("Invalid recovery version")
    if (args.after_unit or args.finish_checks) and not args.run:
        parser.error("Service prerequisite and finishing checks require --run")
    config, digest = training_search.load_config(CONFIG)
    validate(config)
    state, reason = training_search.workflow_state(ROOT, "heart", args.retry_version, config_path=CONFIG)
    try:
        owner = json.loads((ROOT / "logs" / "queue.lock").read_text())
        pid = owner.get("pid")
        if (run_queue.pid_alive(pid) and owner.get("start_token") == run_queue.pid_token(pid)
                and b"scripts.run_paper_accuracy" in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")):
            state, reason = "running", f"Training-only search worker PID {pid}; durable checkpoints retained"
    except (OSError, ValueError, AttributeError):
        pass
    checkpoints = [r for r in run_queue.rows(ROOT / "results" / "tuning_cv.csv")
                   if r.get("track") == "heart" and r.get("config_sha256") == digest and r.get("status") in {"ok", "failed"}]
    completed = {(r.get("candidate"), r.get("fold")) for r in checkpoints}
    final_rows = [r for r in run_queue.rows(ROOT / "results" / "tuning_results.csv")
                  if r.get("track") == "heart" and r.get("config_sha256") == digest and r.get("status") in {"ok", "failed"}]
    print(json.dumps({"id": config["id"], "config_sha256": digest, "state": state, "reason": reason,
                      "selection": "mean accuracy on grouped training CV only", "budget": config["budget"],
                      "training_cv": {"completed": len(completed), "successful": sum(r["status"] == "ok" for r in checkpoints),
                                      "failed": sum(r["status"] == "failed" for r in checkpoints),
                                      "remaining": config["budget"]["cv_fits_per_track"] - len(completed)},
                      "final_evaluation_status": final_rows[0]["status"] if len(final_rows) == 1 else "not run" if not final_rows else "ambiguous",
                      "test_threshold": config["threshold"], "sampling_policy": config["sampling_policy"]}, indent=2), flush=True)
    if not args.run:
        return 0
    expected_identity = training_search.identity(ROOT, "heart", CONFIG)
    expected_code = training_search.code_digest()
    if args.after_unit:
        wait_for_unit(args.after_unit)
    if training_search.code_digest() != expected_code:
        raise ValueError("Fitting code changed while waiting; no fitting started")
    with run_queue.QueueLock(ROOT / "logs" / "queue.lock"):
        previous = signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            code = training_search.run(ROOT, "heart", args.retry_version, config_path=CONFIG, stop_on_error=False, expected_identity=expected_identity)
        except KeyboardInterrupt:
            print("INTERRUPTED: markers preserved; no automatic retry", flush=True)
            return 130
        finally:
            signal.signal(signal.SIGTERM, previous)
            run_queue.refresh_outputs()
        if args.finish_checks:
            from scripts.execute_master import boundary
            boundary("heart_paper_accuracy_v1")
        return code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError) as error:
        print(f"PAPER SEARCH REFUSED: {error}", file=sys.stderr, flush=True)
        raise SystemExit(2) from error
