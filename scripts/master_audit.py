"""Snapshot append-only evidence; never fit models or change result ledgers."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGERS = ("all_runs", "extension_results", "heart_experiments", "heart_clean_v1",
           "heart_clean_v2", "paper_protocol_replication", "component_experiments", "tuning_cv", "tuning_results", "external_validation", "model_packaging", "heart_cleaning_option")


def audit() -> dict:
    result = {}
    for name in LEDGERS:
        path = ROOT / "results" / f"{name}.csv"
        if not path.exists():
            continue
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        terminal_prefixes = {
            (r["run_key"].rsplit(":", 2)[0], r["run_key"].rsplit(":", 1)[-1]) for r in rows
            if r.get("record_type") in {"test_evaluation", "test_attempt_terminal"}
        }
        blocked = [r["run_key"] for r in rows
                   if r.get("record_type") == "test_attempt_started"
                   and (r["run_key"].split(":attempt:")[0], r["run_key"].rsplit(":", 1)[-1]) not in terminal_prefixes]
        result[name] = {
            "rows": len(rows), "statuses": dict(Counter(r.get("status", "") for r in rows)),
            "timeout_rows": sum("timeout" in r.get("error", "").lower() for r in rows
                                if r.get("status") == "failed"),
            "duplicate_run_keys": sum(n - 1 for n in Counter(r.get("run_key") for r in rows).values() if n > 1),
            "unresolved_attempts": blocked,
        }
    for name, directory, ledger in (
        ("paper_protocol", "paper_protocol_attempts", "paper_protocol_replication"),
        ("component", "component_attempts", "component_experiments"),
        ("tuning_cv", "tuning_cv_attempts", "tuning_cv"),
        ("tuning_final", "tuning_final_attempts", "tuning_results"),
        ("external", "external_attempts", "external_validation"),
        ("model_packaging", "model_packaging_attempts", "model_packaging"),
        ("heart_cleaning", "heart_cleaning_attempts", "heart_cleaning_option"),
    ):
        attempts = ROOT / "results" / directory
        if not attempts.exists():
            continue
        completed = set()
        path = ROOT / "results" / f"{ledger}.csv"
        if path.exists():
            with path.open(newline="") as stream:
                completed = {r["run_key"] for r in csv.DictReader(stream)}
        unresolved, errors = [], []
        for marker in sorted(attempts.glob("*.json")):
            try:
                key = json.loads(marker.read_text())["run_key"]
                if not isinstance(key, str) or not key:
                    raise ValueError("run_key must be a nonempty string")
                if key not in completed:
                    unresolved.append(key)
            except (ValueError, KeyError, TypeError, OSError) as error:
                errors.append({"path": str(marker), "error": str(error)})
        result[f"{name}_unresolved_markers"] = unresolved
        if errors:
            result[f"{name}_marker_errors"] = errors
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
