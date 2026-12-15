"""Ordered, resumable experiment queue. Listing/dry-run never fit or write data.

Native backend markers and ledgers are shared with the existing single-run
commands. J8 is runnable; J9 requires native Pima data and provenance.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import signal
import statistics
import sys
import tempfile
import time
import uuid
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, replace
from datetime import datetime
from functools import cache
from itertools import product
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
BASES = ("PAC", "Ridge", "SGD", "XGBoost")
SAMPLERS = ("ROS", "SMOTE", "ADASYN", "Borderline-SMOTE", "ProWRAS_reimplementation",
            "LoRAS_reimplementation", "MWMOTE_reference", "RWOS_reference")
JOBS = {
    "J1": ("clean_v2 audit/remainder", ()),
    "J2": ("ProWRAS/LoRAS re-implementations + LDA", ()),
    "J3": ("true LogitBoost vs surrogate", ("J2",)),
    "J6": ("prespecified protocol A vs C", ()),
    "J4": ("LightGBM/CatBoost stacks and standalone", ()),
    "J8": ("frozen grouped training-only CV search", ()),
    "J5": ("MWMOTE/RWOS + LDA/RFE", ()),
    "J7": ("remaining eight-balancer full grid", ("J2", "J5")),
    "J9": ("Pima: separate diabetes_shared_features_v1 model", ()),
}
CLEAN_FIELDS = ("run_key", "job", "track", "dataset_variant", "model", "reducer", "status", "error",
                "timeout_seconds", "fit_seconds", "accuracy", "roc_auc", "operating_points", "timestamp_utc")


@dataclass(frozen=True)
class Cell:
    job: str
    track: str
    model: str = "PaRSEL"
    sampler: str = "ROS"
    reducer: str = "none"
    seed: int = 42
    meta: str = "LogitBoost_surrogate"
    bases: tuple = BASES
    variant: str = ""
    backend: str = "component"
    reason: str = ""
    attempt_key: str = ""

    @property
    def timeout(self):
        return 1800 if self.model == "PaRSEL" else 600

    @property
    def identity(self):
        if self.backend == "tuning":
            from scripts.training_search import identity
            return identity(ROOT, self.track)
        if self.backend == "external":
            from scripts.external_validation import identity
            return identity(ROOT)
        if self.backend == "component":
            return (f"COMPONENT:{self.track}:{source_hash(self.track)}:{self.model}:{self.sampler}:"
                    f"{self.reducer}:{self.meta}:{','.join(self.bases)}:seed{self.seed}")
        if self.backend == "protocol":
            return f"paper_protocol:{self.track}:{self.variant}:seed{self.seed}:{self.sampler}:{self.reducer}:{self.model}"
        return f"QUEUE_CLEAN:{source_hash(self.track)}:{self.variant}:{self.model}:{self.reducer}"

    def key(self, retry=None):
        return self.identity + ":" + (retry or {"component": "components_v1", "protocol": "v2", "clean": "grouped_clean_v1", "tuning": "search_v1", "external": "shared_v1"}.get(self.backend, "v1"))

    def describe(self):
        if self.backend == "tuning":
            from scripts.training_search import load_config
            config, _ = load_config()
            return f"{self.track} {config['id']} candidates={len(config['candidates'])} CV_fits={config['budget']['cv_fits_per_track']} selection={config['selection_metric']} seed={config['seed']}"
        if self.backend == "external":
            return "diabetes_shared_features_v1: age/BMI/glucose LogisticRegression; native Pima external evaluation"
        return f"{self.track} {self.variant or 'grouped'} {self.sampler} {self.reducer} {self.model} meta={self.meta} bases={','.join(self.bases)} seed={self.seed}"


@cache
def source_hash(track):
    path = ROOT / "data" / ("cardio_train.csv" if track == "heart" else "diabetes_prediction_dataset.csv")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def plan():
    cells = []
    for variant, (model, reducer) in product(("raw_raw", "clean_clean", "clean_rawtest"),
                                           (("LogitBoost_surrogate", "RFE"), ("XGBoost", "none"), ("PaRSEL", "LDA"), ("PaRSEL", "RFE"))):
        cells.append(Cell("J1", "heart", model=model, reducer=reducer, variant=variant, backend="clean"))
    for track, sampler, model in product(("diabetes", "heart"), SAMPLERS[4:6], ("PaRSEL", "XGBoost")):
        cells.append(Cell("J2", track, model=model, sampler=sampler, reducer="LDA"))
    for track, meta in product(("diabetes", "heart"), ("LogitBoost_surrogate", "LogitBoost_true")):
        cells.append(Cell("J3", track, sampler="ProWRAS_reimplementation", reducer="LDA", meta=meta))
    for track in ("diabetes", "heart"):
        for extra in (("LightGBM",), ("CatBoost",), ("LightGBM", "CatBoost")):
            cells.append(Cell("J4", track, bases=BASES + extra))
        for model in ("LightGBM", "CatBoost"):
            cells.append(Cell("J4", track, model=model))
    for track, sampler, reducer, model in product(("diabetes", "heart"), SAMPLERS[6:], ("LDA", "RFE"), (*BASES, "PaRSEL")):
        cells.append(Cell("J5", track, model=model, sampler=sampler, reducer=reducer))
    for track in ("diabetes", "heart"):
        for seed, variant in product((42, 0, 1, 2) if track == "diabetes" else (42,), ("A_literal_reduce_first", "C_fully_group_safe")):
            cells.append(Cell("J6", track, reducer="LDA", seed=seed, variant=variant, backend="protocol"))
    for track, sampler, reducer, model in product(("diabetes", "heart"), SAMPLERS, ("none", "RFE", "LDA", "FA"), (*BASES, "PaRSEL")):
        cells.append(Cell("J7", track, model=model, sampler=sampler, reducer=reducer))
    for track in ("diabetes", "heart"):
        cells.append(Cell("J8", track, backend="tuning"))
    cells.append(Cell("J9", "diabetes", model="diabetes_shared_features_v1", sampler="none", backend="external"))
    return sorted(cells, key=lambda cell: tuple(JOBS).index(cell.job))


def ledger_path(cell):
    names = {"component": "component_experiments.csv", "protocol": "paper_protocol_replication.csv", "clean": "queue_results.csv", "tuning": "tuning_results.csv", "external": "external_validation.csv"}
    return ROOT / "results" / names[cell.backend]


def marker_path(cell, retry=None):
    directories = {"component": "component_attempts", "protocol": "paper_protocol_attempts", "clean": "queue_attempts", "tuning": "tuning_final_attempts", "external": "external_attempts"}
    return ROOT / "results" / directories[cell.backend] / (hashlib.sha256(cell.key(retry).encode()).hexdigest() + ".json")


class Evidence:
    def __init__(self):
        self.by_backend = {kind: rows(ROOT / "results" / name) for kind, name in (
            ("component", "component_experiments.csv"), ("protocol", "paper_protocol_replication.csv"), ("clean", "queue_results.csv"),
            ("tuning", "tuning_results.csv"), ("external", "external_validation.csv"))}
        self.old_clean = rows(ROOT / "results" / "heart_clean_v2.csv")

    def state(self, cell, retry=None):
        if cell.reason:
            return "blocked", cell.reason
        if cell.backend == "tuning":
            from scripts.training_search import workflow_state
            return workflow_state(ROOT, cell.track, retry)
        if cell.backend == "clean":
            matching = [r for r in self.old_clean if (r.get("dataset_version"), r.get("model"), r.get("reducer")) == (cell.variant, cell.model, cell.reducer)]
            if any(r.get("status") in ("ok", "failed") and r.get("record_type") in ("test_evaluation", "test_attempt_terminal") for r in matching):
                return "done", "existing clean_v2 terminal evidence (historical limitations retained)"
            if not retry and any(r.get("record_type") == "test_attempt_started" for r in matching):
                return "blocked", "existing clean_v2 pre-fit attempt; explicit new --retry-version required"
        for row in self.by_backend[cell.backend]:
            if row.get("run_key", "").rsplit(":", 1)[0] == cell.identity and row.get("status") in ("ok", "failed"):
                return "done", f"terminal {row['status']}: {row['run_key']}"
        if cell.backend == "external":
            from scripts.external_validation import readiness
            reason = readiness(ROOT)
            if reason:
                return "blocked", reason
        # Consider all version markers, not just the requested default key.
        directory = marker_path(cell, retry).parent
        if directory.exists():
            for path in directory.glob("*.json"):
                try:
                    data = json.loads(path.read_text())
                except (ValueError, OSError):
                    return "blocked", f"unreadable attempt marker: {path}"
                if not isinstance(data, dict) or not isinstance(data.get("run_key"), str):
                    return "blocked", f"malformed attempt marker: {path}"
                key = data.get("run_key", "")
                if key.rsplit(":", 1)[0] == cell.identity and (not retry or key == cell.key(retry)):
                    return "blocked", f"pre-fit marker without terminal evidence: {key}"
        return "pending", "not attempted"


def estimate(cell):
    """Only exact configuration timings; cross-method medians are not estimates."""
    if cell.reason:
        return None, "no executable implementation"
    evidence = Evidence()
    matches = []
    for row in evidence.by_backend.get(cell.backend, []):
        if row.get("run_key", "").rsplit(":", 1)[0] == cell.identity and row.get("status") == "ok":
            try:
                value = float(row.get("fit_seconds", ""))
                if math.isfinite(value) and value >= 0:
                    matches.append(value)
            except ValueError:
                pass
    if cell.backend == "clean":
        for row in evidence.old_clean:
            if (row.get("dataset_version"), row.get("model"), row.get("reducer"), row.get("threshold_name"), row.get("status")) == (cell.variant, cell.model, cell.reducer, "max_f1", "ok"):
                try:
                    matches.append(float(row["fit_seconds"]))
                except (KeyError, ValueError):
                    pass
    if matches:
        return statistics.median(matches), "exact historical ledger configuration"
    # Calibration is training-only: retain its measured value, mark it as a proxy.
    for row in reversed(rows(ROOT / "results" / "queue_calibration.csv")):
        if row.get("identity") == cell.identity and row.get("status") == "ok":
            return float(row["fit_seconds"]), "training-only calibration proxy (not full-row ETA)"
    return None, "no exact fit_seconds; use --calibrate (120 s cap)"


def pid_token(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists() and stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
            return False
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except FileNotFoundError:
        return False
    except PermissionError:
        return True


class QueueLock:
    def __init__(self, path):
        self.path = path
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+")
        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.stream.seek(0)
            try:
                old = json.load(self.stream)
            except ValueError:
                old = {}
            if not isinstance(old, dict):
                old = {}
            if pid_alive(old.get("pid")) and (not old.get("start_token") or old["start_token"] == pid_token(old["pid"])):
                raise RuntimeError(f"Queue PID {old['pid']} is still alive")
            self.stream.seek(0)
            self.stream.truncate()
            json.dump({"pid": os.getpid(), "start_token": pid_token(os.getpid()), "started": now()}, self.stream)
            self.stream.flush()
            os.fsync(self.stream.fileno())
        except (BlockingIOError, RuntimeError) as error:
            self.stream.close()
            raise RuntimeError(f"Another queue is running or owns {self.path}: {error}") from error
        return self

    def __exit__(self, *exc):
        self.stream.seek(0)
        self.stream.truncate()
        self.stream.write('{"pid": 0}\n')
        self.stream.flush()
        os.fsync(self.stream.fileno())
        fcntl.flock(self.stream, fcntl.LOCK_UN)
        self.stream.close()


def now():
    return datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(timespec="seconds")


def durable_marker(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x") as stream:
            json.dump(data, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        return False
    descriptor = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return True


def append_csv(path, fields, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        if not path.read_bytes().endswith(b"\n"):
            raise ValueError(f"Refusing incomplete CSV tail (evidence preserved): {path}")
        with path.open(newline="") as existing:
            if tuple(next(csv.reader(existing))) != tuple(fields):
                raise ValueError(f"Refusing mismatched CSV schema: {path}")
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def native_row(cell, retry=None):
    code_files = sorted((ROOT / "scripts").glob("*.py"))
    code_hash = hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in code_files)).hexdigest()
    variant = f"audited_v2_{cell.track}_{cell.variant}" if cell.backend == "protocol" else cell.variant
    protocol = "paper_random_reduce_first" if cell.variant == "A_literal_reduce_first" else "fully_group_safe"
    provenance = "re-implementation, not reference code" if cell.sampler.endswith("_reimplementation") else "package implementation"
    if cell.backend == "component":
        from scripts.components import sampler_provenance
        provenance = sampler_provenance(cell.sampler)
    row = {"run_id": uuid.uuid4().hex, "run_key": cell.key(retry), "timestamp_utc": now(), "track": cell.track,
            "suite": f"queue:{cell.job}", "version": retry or "components_v1", "source_sha256": source_hash(cell.track),
            "code_sha256": code_hash, "sampler_implementation": provenance,
            "model": cell.model, "sampler": cell.sampler, "meta": cell.meta, "bases": json.dumps(cell.bases),
            "reducer": cell.reducer, "seed": cell.seed, "timeout_seconds": cell.timeout,
            "dataset_variant": variant, "split_protocol": protocol,
            "protocol_label": "paper protocol - not a valid generalisation estimate" if cell.backend == "protocol" and protocol == "paper_random_reduce_first" else "grouped training-only evaluation",
            "reducer_scope": "full_data_leaky" if protocol == "paper_random_reduce_first" else "train_only",
            "job": cell.job, "status": "started", "error": ""}
    row["memory_limit_mb"] = int(os.environ.get("PARSEL_MAX_FIT_RSS_MB", "0"))
    if cell.backend == "external":
        from scripts.external_validation import load_config
        config, digest = load_config()
        row.update(meta="none", bases="[]", sampler_implementation="no sampling", config_sha256=digest,
                   feature_names=json.dumps(config["features"]), threshold=config["threshold"], measurement_warning=config["measurement_warning"])
    return row


def _clean_score(cell):
    from scripts.grouped_heart import GroupSafeHeartPaRSEL
    from scripts.heart_clean_v1 import (
        FEATURES,
        RULES,
        _fit_scores,
        _inner_group_split,
        _metrics,
        datasets,
        load_or_build_split,
        load_raw,
        select_thresholds,
    )
    raw = load_raw()
    split = load_or_build_split(raw, hashlib.sha256(RULES.read_bytes()).hexdigest())
    train, test = datasets(raw, split)[cell.variant]
    fit, validation = _inner_group_split(train)

    def score(training, evaluation):
        if cell.model == "PaRSEL":
            return GroupSafeHeartPaRSEL(cell.reducer).fit(training[FEATURES], training.cardio).predict_proba(evaluation[FEATURES])[:, 1]
        return _fit_scores(training, evaluation, cell.model, cell.reducer)

    validation_scores = score(fit, validation)
    thresholds = select_thresholds(validation.cardio.to_numpy(dtype=int), validation_scores)
    test_scores = score(train, test)  # one score vector; both thresholds frozen above
    points = {name: {"threshold": cutoff, **_metrics(test.cardio.to_numpy(dtype=int), test_scores, cutoff)}
              for name, cutoff in thresholds.items()}
    return {**points["max_f1"], "operating_points": json.dumps(points)}


def _execute(cell, log_path, calibration=False):
    from scripts.paper_protocol_replication import (
        _fit_score,
        _indices,
        _overlap_count,
        load_diabetes,
        load_heart,
    )
    with log_path.open("a", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        if source_hash(cell.track) != hashlib.sha256((ROOT / "data" / ("cardio_train.csv" if cell.track == "heart" else "diabetes_prediction_dataset.csv")).read_bytes()).hexdigest():
            raise ValueError("Source changed after queue planning")
        if cell.backend == "clean":
            return _clean_score(cell)
        if cell.backend == "external":
            from scripts.external_validation import evaluate
            return evaluate(ROOT, cell.attempt_key)
        frame, features, target = load_diabetes() if cell.track == "diabetes" else load_heart(False)
        X, y = frame[features], frame[target].to_numpy(dtype=int)
        protocol = "paper_random_reduce_first" if cell.variant == "A_literal_reduce_first" else "fully_group_safe"
        train, test = _indices(y, X, cell.seed, protocol)
        if calibration:
            X, y = X.iloc[train].reset_index(drop=True), y[train]
            protocol = "fully_group_safe"
            train, test = _indices(y, X, cell.seed, protocol)
        overlap = _overlap_count(X, train, test)
        if protocol == "fully_group_safe" and overlap:
            raise ValueError("Grouped split has overlapping predictor tuples")
        result = _fit_score(cell.track, X, y, cell.seed, train, test, protocol,
                            cell.reducer, cell.sampler, cell.model, True, cell.meta, list(cell.bases))
        result.update(split_protocol=protocol, reducer_scope="full_data_leaky" if protocol == "paper_random_reduce_first" and cell.reducer != "none" else "train_only",
                      test_predictor_overlap_rows=overlap, dataset_variant=f"audited_v2_{cell.track}_{cell.variant}" if cell.backend == "protocol" else "grouped_components",
                      cleaned_rows=len(frame), calibration_scope="outer-training-only" if calibration else "")
        return result


def persist(cell, row):
    if cell.backend == "component":
        from scripts.component_experiments import FIELDS
        from scripts.components import sampler_provenance
        row["sampler_implementation"] = sampler_provenance(cell.sampler)
        for field in ("class_counts_before", "class_counts_after"):
            if field in row:
                row[field] = json.dumps(row[field])
        fields = FIELDS
    elif cell.backend == "protocol":
        from scripts.paper_protocol_replication import FIELDS
        fields = FIELDS
    elif cell.backend == "external":
        from scripts.external_validation import FIELDS
        row["identity"] = row["run_key"].rsplit(":", 1)[0]
        fields = FIELDS
    else:
        fields = CLEAN_FIELDS
    append_csv(ledger_path(cell), fields, row)


def selected(cells, only=None, until=None, track=None, exclude_samplers=()):
    return [c for c in cells if (not only or c.job == only) and (not until or int(c.job[1:]) <= int(until[1:]))
            and (not track or c.track == track)
            and not (c.backend == "component" and c.sampler in exclude_samplers)]


def display(cells, retry=None, dry=False, *, track=None, exclude_samplers=(), stop_on_error=False, max_wall_seconds=None):
    evidence, seen = Evidence(), set()
    total, unknown = 0.0, 0
    for job, (title, dependencies) in JOBS.items():
        group = [c for c in cells if c.job == job]
        if not group:
            continue
        counts, subtotal, missing = Counter(), 0.0, 0
        blocked_reasons = set()
        for cell in group:
            state, reason = evidence.state(cell, retry)
            shared = cell.identity in seen and not cell.reason
            if shared and state == "pending":
                state, reason = "shared", "already scheduled by an earlier selected job"
            seen.add(cell.identity)
            seconds, source = estimate(cell)
            counts[state] += 1
            if state == "blocked":
                blocked_reasons.add(reason)
            if state == "pending":
                if seconds is None:
                    missing += 1
                else:
                    subtotal += seconds
            if dry:
                arguments = [sys.executable, "-m", "scripts.run_queue", "--run", "--only", job]
                if retry:
                    arguments += ["--retry-version", retry]
                if track:
                    arguments += ["--track", track]
                for sampler in exclude_samplers:
                    arguments += ["--exclude-sampler", sampler]
                if stop_on_error:
                    arguments += ["--stop-on-error"]
                if max_wall_seconds is not None:
                    arguments += ["--max-wall-seconds", str(max_wall_seconds)]
                command = "PYTHONPATH=. " + shlex.join(arguments)
                print(f"{state.upper()} {job} {cell.describe()} | estimate={seconds if seconds is not None else 'unknown'} s ({source}) | {reason}")
                if state == "pending":
                    cap = "per CV/final fit: 600/1800s" if cell.backend == "tuning" else f"{cell.timeout}s"
                    print(f"  RUN CELL {cell.key(retry)}; hard cap={cap}; ledger={ledger_path(cell)}; job command: {command}")
        total += subtotal
        unknown += missing
        eta = f"{subtotal:.3f}s" if not missing else f"unknown ({missing} untimed; known subtotal {subtotal:.3f}s)"
        if counts["blocked"] and not counts["pending"]:
            eta = "unknown (blocked; not executable)"
        print(f"{job}: {title} | {dict(counts)} | remaining ETA={eta} | dependencies={','.join(dependencies) or 'none'}")
        for reason in sorted(blocked_reasons):
            print(f"  BLOCKED: {reason}")
    print(f"Total remaining ETA: {'unknown' if unknown else f'{total:.3f}s'}; known subtotal={total:.3f}s; untimed unique cells={unknown}. Blocked jobs are excluded, not complete.")


def run(cells, retry=None, stop_on_error=False, max_wall_seconds=None):
    from scripts.hard_timeout import failure_reason, run_with_hard_timeout
    log_path = ROOT / "logs" / f"queue_{now()[:10]}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(text):
        line = f"{now()} {text}"
        print(line, flush=True)
        with log_path.open("a") as stream:
            stream.write(line + "\n")

    incomplete = False
    deadline = time.monotonic() + max_wall_seconds if max_wall_seconds is not None else None
    with QueueLock(ROOT / "logs" / "queue.lock"):
        previous = signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            for cell in cells:
                state, reason = Evidence().state(cell, retry)
                if state != "pending":
                    log(f"{cell.job} {state.upper()} {cell.describe()} | {reason}")
                    incomplete |= state == "blocked"
                    continue
                if deadline is not None and deadline - time.monotonic() < cell.timeout:
                    log(f"WALL BUDGET STOP before {cell.job} {cell.key(retry)}; insufficient time for its full cap; remaining cells NOT RUN; no new markers")
                    return 2
                if cell.backend == "tuning":
                    from scripts.training_search import run as run_search
                    log(f"START {cell.job} {cell.key(retry)} frozen training-CV workflow")
                    with log_path.open("a", buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
                        code = run_search(ROOT, cell.track, retry, stop_on_error, expected_identity=cell.identity)
                    log(f"END {cell.job} exit={code}; per-fold/final checkpoints retained")
                    incomplete |= code != 0
                    if code == 1 and stop_on_error:
                        return 1
                    continue
                # Dependency order means those jobs run earlier when selected;
                # --only may run an independent comparison without the full grid.
                row = native_row(cell, retry)
                if not durable_marker(marker_path(cell, retry), row):
                    log(f"BLOCKED raced existing attempt: {row['run_key']}")
                    incomplete = True
                    continue
                log(f"START {cell.job} {row['run_key']} timeout={cell.timeout}s | {row['protocol_label']}")
                started = time.perf_counter()
                try:
                    execution_cell = replace(cell, attempt_key=row["run_key"]) if cell.backend == "external" else cell
                    result = run_with_hard_timeout(_execute, execution_cell, log_path, timeout_seconds=cell.timeout)
                    row.update(result, status="ok", fit_seconds=time.perf_counter() - started)
                except KeyboardInterrupt:
                    log(f"INTERRUPTED {row['run_key']}; child killed; marker preserved; use a NEW retry version")
                    return 130
                except Exception as error:  # noqa: BLE001 — terminal error retained, never auto-retried
                    row.update(status="failed", error=failure_reason(error), fit_seconds=time.perf_counter() - started)
                persist(cell, row)
                log(f"{row['status'].upper()} {row['run_key']} seconds={row['fit_seconds']:.3f} {row['error']}")
                if row["status"] == "failed":
                    incomplete = True
                    if stop_on_error:
                        return 1
        except KeyboardInterrupt:
            log("INTERRUPTED; no automatic retry; inspect durable markers")
            return 130
        finally:
            signal.signal(signal.SIGTERM, previous)
    return 2 if incomplete else 0




def smoke(scratch):
    from scripts.hard_timeout import run_with_hard_timeout
    if scratch.resolve() == ROOT.resolve() or ROOT.resolve() in scratch.resolve().parents:
        raise ValueError("Smoke scratch directory must be outside the project")
    scratch.mkdir(parents=True, exist_ok=True)
    key = f"SMOKE_NOT_PROJECT_RESULTS:{time.time_ns()}"
    row = {"run_key": key, "dataset_variant": "synthetic_smoke_not_project_results", "timeout_seconds": 20}
    durable_marker(scratch / "attempts" / f"{hashlib.sha256(key.encode()).hexdigest()}.json", row)
    started = time.perf_counter()
    row.update(run_with_hard_timeout(_smoke_fit, timeout_seconds=20), status="ok", fit_seconds=time.perf_counter() - started)
    append_csv(scratch / "smoke.csv", tuple(row), row)
    print(f"Synthetic smoke finished in {row['fit_seconds']:.3f}s; scratch ledger={scratch / 'smoke.csv'}; not project evidence")


def _smoke_fit():
    import numpy as np
    import pandas as pd

    from scripts.paper_protocol_replication import _fit_score, _indices
    rng = np.random.RandomState(42)
    n = 80
    X = pd.DataFrame({"gender": np.where(np.arange(n) % 2, "Male", "Female"), "smoking_history": "never",
                      "age": rng.uniform(25, 70, n), "hypertension": 0, "heart_disease": 0,
                      "bmi": rng.uniform(20, 35, n), "HbA1c_level": rng.uniform(4, 8, n),
                      "blood_glucose_level": rng.uniform(80, 180, n)})
    y = np.array([0] * 60 + [1] * 20)
    train, test = _indices(y, X, 42, "fully_group_safe")
    return _fit_score("diabetes", X, y, 42, train, test, "fully_group_safe", "LDA", "ROS", "LogitBoost_true", True)


def calibrate(cell):
    from scripts.hard_timeout import failure_reason, run_with_hard_timeout
    if cell.reason or cell.backend not in ("component", "protocol"):
        raise ValueError("Calibrate a runnable component/protocol cell; clean timings already exist")
    path = ROOT / "logs" / f"queue_{now()[:10]}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"identity": cell.identity, "run_key": f"CALIBRATION_NOT_TEST:{time.time_ns()}", "status": "started", "timeout_seconds": 120}
    with QueueLock(ROOT / "logs" / "queue.lock"):
        durable_marker(ROOT / "results" / "queue_calibration_attempts" / (hashlib.sha256(record["run_key"].encode()).hexdigest() + ".json"), record)
        started = time.perf_counter()
        try:
            result = run_with_hard_timeout(_execute, cell, path, True, timeout_seconds=120)
            record.update(status="ok", train_rows=result["train_rows"], evaluation_rows=result["test_rows"], error="")
        except Exception as error:  # noqa: BLE001
            record.update(status="failed", train_rows="", evaluation_rows="", error=failure_reason(error))
        record["fit_seconds"] = time.perf_counter() - started
        append_csv(ROOT / "results" / "queue_calibration.csv", tuple(record), record)
    print(json.dumps(record)); print("Training-only timing proxy; no project test score or production attempt marker consumed.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--calibrate", nargs="?", const="J2", choices=JOBS)
    parser.add_argument("--only", type=lambda x: x.upper() if x.upper().startswith("J") else "J" + x, choices=JOBS)
    parser.add_argument("--until", type=lambda x: x.upper() if x.upper().startswith("J") else "J" + x, choices=JOBS)
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--track", choices=("diabetes", "heart"))
    parser.add_argument("--exclude-sampler", action="append", default=[], choices=SAMPLERS,
                        help="Omit component cells using this sampler; repeatable, omitted cells remain not run")
    parser.add_argument("--max-wall-seconds", type=float, help="Stop before a cell if its full hard cap would exceed this wall budget (J7 only)")
    parser.add_argument("--retry-version")
    parser.add_argument("--scratch-dir", type=Path)
    args = parser.parse_args(argv)
    if args.max_wall_seconds is not None and (args.only != "J7" or args.max_wall_seconds <= 0):
        parser.error("--max-wall-seconds requires --only J7 and a positive budget")
    if args.scratch_dir and not args.smoke:
        parser.error("--scratch-dir is accepted only with --smoke")
    if args.only and args.until and int(args.only[1:]) > int(args.until[1:]):
        parser.error("--only is later than --until")
    if args.calibrate and (args.only or args.until or args.retry_version):
        parser.error("Use --calibrate JOB without queue selection/recovery flags")
    if args.retry_version and (not args.only or not re.fullmatch(r"[A-Za-z0-9_-]+", args.retry_version)):
        parser.error("--retry-version requires --only JOB and a letters/digits/underscore/hyphen version")
    if args.smoke:
        smoke(args.scratch_dir or Path(tempfile.mkdtemp(prefix="parsel-queue-smoke-")))
        return 0
    requested = selected(plan(), args.only, args.until, args.track)
    cells = selected(requested, exclude_samplers=args.exclude_sampler)
    if len(cells) != len(requested):
        print(f"EXCLUDED {len(requested)-len(cells)} component cells by --exclude-sampler {','.join(args.exclude_sampler)}; omitted cells remain not run, not complete")
    if args.calibrate:
        candidates = [c for c in cells if c.job == args.calibrate]
        if not candidates:
            parser.error("No calibration cell remains after the selection filters")
        calibrate(candidates[0])
        return 0
    if args.run:
        if args.max_wall_seconds is not None:
            return run(cells, args.retry_version, args.stop_on_error, args.max_wall_seconds)
        return run(cells, args.retry_version, args.stop_on_error)
    if args.status:
        lock = ROOT / "logs" / "queue.lock"
        try:
            data = json.loads(lock.read_text()) if lock.exists() else {}
            pid = data.get("pid")
            live = pid_alive(pid) and (not data.get("start_token") or data["start_token"] == pid_token(pid))
            print(f"Queue owner: {'running' if live else 'not running'}; recorded PID={pid}; lock={lock}")
        except (OSError, ValueError, AttributeError):
            print(f"Queue lock metadata unavailable/being updated: {lock}")
        for name in ("heart_clean_v2", "component_experiments", "paper_protocol_replication", "queue_results", "tuning_cv", "tuning_results", "external_validation"):
            recorded = rows(ROOT / "results" / f"{name}.csv")
            failures = sum(r.get("status") == "failed" and "timeout" in r.get("error", "").lower() for r in recorded)
            print(f"Ledger {name}: rows={len(recorded)} statuses={dict(Counter(r.get('status', '') for r in recorded))}; timeout rows={failures}")
    display(cells, args.retry_version, args.dry_run, track=args.track, exclude_samplers=args.exclude_sampler,
            stop_on_error=args.stop_on_error, max_wall_seconds=args.max_wall_seconds)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError) as error:
        print(f"QUEUE REFUSED: {error}", file=sys.stderr)
        raise SystemExit(2) from error
