"""Read-only final coverage, integrity and retrospective metric inventory.

Observed maxima describe saved evaluations. They never select a model, threshold,
search space or future experiment. Historical and new cohorts remain separate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path

from scripts.evidence_report import eligible_corrected_c, read_rows

ROOT = Path(__file__).resolve().parents[1]
RESULT_NAMES = ("all_runs", "extension_results", "heart_experiments", "heart_clean_v1", "heart_clean_v2",
                "paper_protocol_replication", "component_experiments", "queue_results", "tuning_cv", "tuning_results", "external_validation", "model_packaging", "heart_cleaning_option", "heart_extension")


def snapshot(root=ROOT):
    result = {}
    for name in RESULT_NAMES:
        path = root / "results" / f"{name}.csv"
        if not path.exists():
            continue
        data = path.read_bytes()
        records = read_rows(path)
        result[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                        "rows": len(records), "statuses": dict(Counter(r.get("status", "") for r in records)),
                        "duplicate_keys": sum(n - 1 for n in Counter(r.get("run_key", "") for r in records).values() if n > 1)}
    return result


def integrity(root=ROOT, baseline=None):
    """Accept recorded legacy duplicates; reject changed prefixes/new duplicates."""
    errors = []
    baseline = baseline or {}
    for name in RESULT_NAMES:
        path = root / "results" / f"{name}.csv"
        old = baseline.get(name)
        if old and not path.exists():
            errors.append(f"{name}: original ledger missing")
            continue
        if not path.exists():
            continue
        data = path.read_bytes()
        if old and hashlib.sha256(data[:old["bytes"]]).hexdigest() != old["sha256"]:
            errors.append(f"{name}: pre-existing evidence bytes changed")
        try:
            parsed = list(csv.reader(io.StringIO(data.decode())))
            if not parsed or not data.endswith(b"\n") or any(len(row) != len(parsed[0]) for row in parsed[1:]):
                raise ValueError("incomplete CSV tail or wrong field count")
            counts = Counter(r.get("run_key", "") for r in read_rows(path))
            duplicates = sum(n - 1 for n in counts.values() if n > 1)
            if duplicates > (old or {}).get("duplicate_keys", 0):
                errors.append(f"{name}: new duplicate keys ({duplicates})")
        except (UnicodeError, ValueError, csv.Error) as error:
            errors.append(f"{name}: corrupt ledger: {error}")
    return errors


def qualified(root=ROOT):
    components = [r for r in read_rows(root / "results" / "component_experiments.csv")
                  if r.get("status") == "ok" and r.get("split_protocol") == "fully_group_safe"
                  and r.get("test_predictor_overlap_rows") == "0"]
    protocol = [r for r in read_rows(root / "results" / "paper_protocol_replication.csv") if eligible_corrected_c(r)]
    tuning = [r for r in read_rows(root / "results" / "tuning_results.csv")
              if r.get("status") == "ok" and r.get("selection_metric") in {"average_precision", "accuracy"}]
    cleaning = [r for r in read_rows(root / "results" / "heart_cleaning_option.csv") if r.get("status") == "ok"
                and r.get("split_protocol") == "fully_group_safe" and r.get("test_predictor_overlap_rows") == "0"]
    return components + protocol + tuning + cleaning


def maximum(records, metric):
    valid = []
    for row in records:
        try:
            number = float(row.get(metric, ""))
            if math.isfinite(number) and 0 <= number <= 1:
                valid.append((number, row))
        except (ValueError, TypeError):
            continue
    return max(valid, key=lambda pair: pair[0])[1] if valid else None


def metric_inventory(root=ROOT):
    groups = {}
    for track in ("diabetes", "heart"):
        rows = [r for r in qualified(root) if r.get("track") == track
                and "cleaned_C" not in r.get("dataset_variant", "")]
        groups[f"{track}:new grouped raw population"] = rows
    clean = read_rows(root / "results" / "heart_clean_v2.csv")
    for variant in ("raw_raw", "clean_clean", "clean_rawtest"):
        # Historical stacks have ordinary OOF; exclude those from honest maxima.
        groups[f"heart:historical {variant} standalone"] = [dict(r, track="heart") for r in clean
              if r.get("dataset_version") == variant and r.get("status") == "ok"
              and r.get("model") != "PaRSEL" and r.get("threshold_name") == "max_f1"]
    return groups



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-baseline", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    baseline_path = ROOT / "results" / "state" / "execution_baseline.json"
    if args.capture_baseline:
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        with baseline_path.open("x") as stream:
            json.dump(snapshot(), stream, indent=2)
            stream.write("\n")
    errors = integrity(baseline=json.loads(baseline_path.read_text()))
    if args.check:
        print(json.dumps(errors))
        return bool(errors)
    from scripts import run_queue
    evidence = run_queue.Evidence()
    unique = {cell.identity: cell for cell in run_queue.plan()}
    coverage = Counter(evidence.state(cell)[0] for cell in unique.values())
    maxima = {name: {metric: maximum(records, metric) for metric in ("accuracy", "roc_auc")}
              for name, records in metric_inventory().items()}
    print(json.dumps({"coverage": dict(coverage), "ledgers": snapshot(), "integrity_errors": errors,
                      "descriptive_metric_inventory": maxima}, indent=2))
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
