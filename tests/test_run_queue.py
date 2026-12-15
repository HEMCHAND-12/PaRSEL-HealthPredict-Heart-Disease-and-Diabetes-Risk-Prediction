"""Queue mechanics on scratch files. No project experiment is executed."""
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time

import pytest

from scripts import run_queue as queue


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    for name in ("cardio_train.csv", "diabetes_prediction_dataset.csv"):
        (root / "data" / name).write_text("synthetic-source")
    monkeypatch.setattr(queue, "ROOT", root)
    queue.source_hash.cache_clear()
    yield root
    queue.source_hash.cache_clear()


def terminal(cell, status="ok", **extra):
    row = queue.native_row(cell)
    row.update(status=status, fit_seconds="1.25", **extra)
    queue.append_csv(queue.ledger_path(cell), tuple(row), row)
    return row


def test_skip_terminal_success_and_failure_across_versions(scratch):
    cell = queue.Cell("J2", "diabetes")
    terminal(cell)
    assert queue.Evidence().state(cell)[0] == "done"
    assert queue.Evidence().state(cell, "recovery_v2")[0] == "done"
    other = queue.Cell("J2", "heart")
    terminal(other, "failed")
    assert queue.Evidence().state(other)[0] == "done"


def test_marker_blocks_restart_and_requires_explicit_new_version(scratch):
    cell = queue.Cell("J2", "diabetes")
    assert queue.durable_marker(queue.marker_path(cell), queue.native_row(cell))
    assert not queue.durable_marker(queue.marker_path(cell), queue.native_row(cell))
    assert queue.Evidence().state(cell)[0] == "blocked"
    assert queue.Evidence().state(cell, "new_recovery")[0] == "pending"
    assert queue.marker_path(cell).exists()


def test_filtered_dry_run_preserves_selection_and_quotes_python_path(scratch, monkeypatch, capsys):
    monkeypatch.setattr(sys, "executable", "/synthetic path/python")
    cell = queue.Cell("J5", "heart", sampler="RWOS_reference", model="PAC")
    queue.display([cell], dry=True, track="heart", exclude_samplers=["MWMOTE_reference"], stop_on_error=True)
    line = next(line for line in capsys.readouterr().out.splitlines() if "job command:" in line)
    arguments = shlex.split(line.split("job command:", 1)[1])
    assert arguments[1] == "/synthetic path/python"
    assert arguments[arguments.index("--exclude-sampler")+1] == "MWMOTE_reference"
    assert arguments[arguments.index("--track")+1] == "heart" and "--stop-on-error" in arguments


def test_malformed_marker_is_not_ignored(scratch):
    cell = queue.Cell("J2", "diabetes")
    path = queue.marker_path(cell)
    path.parent.mkdir(parents=True)
    path.write_text("{")
    assert queue.Evidence().state(cell)[0] == "blocked"
    path.write_text("[]")
    assert queue.Evidence().state(cell)[0] == "blocked"


def test_lock_blocks_second_queue_and_releases_normally(scratch):
    path = scratch / "logs" / "queue.lock"
    with queue.QueueLock(path), pytest.raises(RuntimeError, match="Another queue"), queue.QueueLock(path):
        pytest.fail("second queue acquired a live lock")
    with queue.QueueLock(path):
        assert json.loads(path.read_text())["pid"] == os.getpid()
    assert json.loads(path.read_text())["pid"] == 0


def test_resume_after_killed_queue_keeps_prefit_marker(scratch):
    path = scratch / "logs" / "queue.lock"
    marker = scratch / "results" / "component_attempts" / "attempt.json"
    program = '''
import json,sys,time
from pathlib import Path
from scripts.run_queue import QueueLock,durable_marker
with QueueLock(Path(sys.argv[1])):
 durable_marker(Path(sys.argv[2]), {"run_key":sys.argv[3]})
 print("READY",flush=True)
 time.sleep(10)
'''
    cell = queue.Cell("J2", "diabetes")
    process = subprocess.Popen([sys.executable, "-c", program, str(path), str(marker), cell.key()], stdout=subprocess.PIPE, text=True)
    try:
        import select
        assert select.select([process.stdout], [], [], 3)[0]
        assert process.stdout.readline().strip() == "READY"
        process.kill()
        process.wait(timeout=3)
        with queue.QueueLock(path):
            assert queue.Evidence().state(cell)[0] == "blocked"
            assert queue.Evidence().state(cell, "recovery_after_kill")[0] == "pending"
        assert marker.exists()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=3)


def test_run_persists_marker_before_fit_and_one_terminal_row(scratch, monkeypatch):
    from scripts import hard_timeout
    cell = queue.Cell("J2", "diabetes", model="XGBoost", sampler="ProWRAS_reimplementation", reducer="LDA")
    calls = []

    def fit(function, actual, log, timeout_seconds):
        assert actual == cell and timeout_seconds == 600
        marker = json.loads(queue.marker_path(cell).read_text())
        assert marker["sampler_implementation"] == "re-implementation, not reference code"
        calls.append(actual)
        return {"accuracy": 0.5, "class_counts_before": [5, 2], "class_counts_after": [5, 5]}

    monkeypatch.setattr(hard_timeout, "run_with_hard_timeout", fit)
    assert queue.run([cell]) == 0
    assert queue.run([cell]) == 0
    assert len(calls) == len(queue.rows(queue.ledger_path(cell))) == 1
    assert list((scratch / "logs").glob("queue_*.log"))


def test_interrupt_kills_fit_path_and_resume_does_not_refit(scratch, monkeypatch):
    from scripts import hard_timeout
    cell = queue.Cell("J2", "diabetes")

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(hard_timeout, "run_with_hard_timeout", interrupt)
    assert queue.run([cell]) == 130
    assert not queue.ledger_path(cell).exists()
    assert queue.run([cell]) == 2
    assert queue.Evidence().state(cell)[0] == "blocked"


def test_protocol_failures_keep_native_identity_and_are_terminal(scratch, monkeypatch):
    from scripts import hard_timeout
    cell = queue.Cell("J6", "diabetes", reducer="LDA", backend="protocol", variant="C_fully_group_safe")

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(hard_timeout, "run_with_hard_timeout", fail)
    assert queue.run([cell], stop_on_error=True) == 1
    row = queue.rows(queue.ledger_path(cell))[0]
    assert row["dataset_variant"] == "audited_v2_diabetes_C_fully_group_safe"
    assert row["status"] == "failed" and row["split_protocol"] == "fully_group_safe"
    assert queue.Evidence().state(cell)[0] == "done"


def test_plan_and_selection_do_not_launch_or_load_datasets(scratch, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("dry-run must not execute")
    monkeypatch.setattr(queue, "run", forbidden)
    assert queue.main(["--dry-run", "--until", "J3"]) == 0
    assert "Total remaining ETA: unknown" in capsys.readouterr().out
    assert not (scratch / "results").exists()
    selected = queue.selected(queue.plan(), only="J6")
    assert len(selected) == 10
    assert {c.seed for c in selected if c.track == "heart"} == {42}
    assert {c.seed for c in selected if c.track == "diabetes"} == {42, 0, 1, 2}
    assert {c.variant for c in selected} == {"A_literal_reduce_first", "C_fully_group_safe"}


def test_overlapping_jobs_have_one_logical_identity(scratch):
    cells = queue.plan()
    j2 = {c.identity for c in cells if c.job == "J2"}
    j3 = {c.identity for c in cells if c.job == "J3"}
    assert len(j2 & j3) == 2
    grid = {c.identity for c in cells if c.job == "J7"}
    assert len(grid) == 320 and j2 <= grid
    assert len([c for c in cells if c.backend == "tuning"]) == 2
    assert all(queue.Evidence().state(c)[0] == "pending" for c in cells if c.backend == "tuning")
    assert queue.Evidence().state(next(c for c in cells if c.backend == "external"))[0] == "blocked"


def test_timing_only_uses_matching_saved_evidence(scratch):
    cell = queue.Cell("J2", "diabetes")
    assert queue.estimate(cell)[0] is None
    terminal(cell)
    assert queue.estimate(cell)[0] == 1.25
    assert queue.estimate(queue.Cell("J2", "heart"))[0] is None


def test_smoke_refuses_real_project_paths_before_creating_files(scratch):
    target = scratch / "results" / "bad_smoke"
    with pytest.raises(ValueError, match="outside the project"):
        queue.smoke(target)
    assert not target.exists()


def test_native_marker_directory_matches_existing_component_backend(scratch):
    cell = queue.Cell("J2", "diabetes")
    expected = scratch / "results" / "component_attempts" / (hashlib.sha256(cell.key().encode()).hexdigest() + ".json")
    assert queue.marker_path(cell) == expected


def test_hard_timeout_child_dies_if_parent_is_killed(tmp_path):
    """Linux parent-death signal prevents abandoned native fits after SIGKILL."""
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux parent-death guard")
    pidfile = tmp_path / "child.pid"
    program = '''
import os,sys,time
from pathlib import Path
from scripts.hard_timeout import run_with_hard_timeout

def child(path):
 Path(path).write_text(str(os.getpid()))
 time.sleep(10)
run_with_hard_timeout(child,sys.argv[1],timeout_seconds=15)
'''
    parent = subprocess.Popen([sys.executable, "-c", program, str(pidfile)])
    child_pid = None
    try:
        deadline = time.monotonic() + 3
        while not pidfile.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert pidfile.exists()
        child_pid = int(pidfile.read_text())
        parent.kill()
        parent.wait(timeout=3)
        deadline = time.monotonic() + 3
        while queue.pid_alive(child_pid) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not queue.pid_alive(child_pid)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=3)
        if child_pid and queue.pid_alive(child_pid):
            os.kill(child_pid, signal.SIGKILL)


def test_calibration_fits_only_inside_original_training_partition(scratch, monkeypatch):
    import numpy as np
    import pandas as pd

    from scripts import paper_protocol_replication as backend

    frame = pd.DataFrame({"row": np.arange(60), "target": np.tile([0, 1], 30)})
    monkeypatch.setattr(backend, "load_diabetes", lambda: (frame, ["row"], "target"))
    splits = []

    def split(y, X, seed, protocol):
        splits.append((len(X), protocol))
        cut = 48 if len(X) == 60 else 32
        return np.arange(cut), np.arange(cut, len(X))

    def fit(track, X, y, seed, train, valid, *args):
        assert len(X) == 48
        assert X.row.max() < 48  # original test rows never reach this fit
        assert not set(train) & set(valid)
        return {"train_rows": len(train), "test_rows": len(valid)}

    monkeypatch.setattr(backend, "_indices", split)
    monkeypatch.setattr(backend, "_fit_score", fit)
    result = queue._execute(queue.Cell("J2", "diabetes"), scratch / "calibration.log", True)
    assert result["calibration_scope"] == "outer-training-only"
    assert splits == [(60, "fully_group_safe"), (48, "fully_group_safe")]


def test_clean_queue_audits_all_12_existing_configurations_as_done(scratch):
    cells = [cell for cell in queue.plan() if cell.job == "J1"]
    assert len(cells) == 12
    path = scratch / "results" / "heart_clean_v2.csv"
    fields = ("dataset_version", "model", "reducer", "status", "record_type")
    for cell in cells:
        queue.append_csv(path, fields, dict(zip(fields, (cell.variant, cell.model, cell.reducer, "ok", "test_evaluation"), strict=True)))
    assert all(queue.Evidence().state(cell)[0] == "done" for cell in cells)


def test_pid_check_refuses_live_owner_and_handles_reused_pid_token(scratch):
    path = scratch / "logs" / "queue.lock"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"pid": os.getpid(), "start_token": queue.pid_token(os.getpid())}))
    with pytest.raises(RuntimeError, match="still alive"), queue.QueueLock(path):
        pytest.fail("live owner was ignored")
    path.write_text(json.dumps({"pid": os.getpid(), "start_token": "old-reused-pid-token"}))
    with queue.QueueLock(path):
        assert json.loads(path.read_text())["start_token"] == queue.pid_token(os.getpid())


def test_incomplete_csv_tail_is_preserved_and_never_appended(scratch):
    path = scratch / "results" / "partial.csv"
    path.parent.mkdir(parents=True)
    original = b"run_key,status\npartial"
    path.write_bytes(original)
    with pytest.raises(ValueError, match="incomplete CSV tail"):
        queue.append_csv(path, ("run_key", "status"), {"run_key": "next", "status": "ok"})
    assert path.read_bytes() == original


def test_j8_delegates_checkpointed_workflow_without_a_whole_search_timeout(scratch, monkeypatch):
    from scripts import hard_timeout, training_search
    cell = next(c for c in queue.plan() if c.job == "J8")
    calls = []

    def workflow(root, track, retry, stop, expected_identity):
        assert json.loads((root / "logs" / "queue.lock").read_text())["pid"] == os.getpid()
        assert expected_identity == cell.identity and stop
        calls.append(track)
        return 0

    monkeypatch.setattr(training_search, "run", workflow)
    monkeypatch.setattr(hard_timeout, "run_with_hard_timeout", lambda *args, **kwargs: pytest.fail("the entire CV search must not share one fit timeout"))
    assert queue.run([cell], stop_on_error=True) == 0
    assert calls == ["diabetes"]
