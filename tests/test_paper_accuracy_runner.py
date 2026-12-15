import csv
import json
import subprocess

import pytest

from scripts import run_paper_accuracy as runner


def test_service_prerequisite_failure_refuses_to_continue(monkeypatch):
    result = subprocess.CompletedProcess([], 0, "LoadState=loaded\nActiveState=failed\nExecMainStatus=130\n", "")
    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: result)
    with pytest.raises(RuntimeError, match="did not complete successfully"):
        runner.wait_for_unit("synthetic.service")


def test_service_prerequisite_is_polled_without_starting_a_second_queue(monkeypatch):
    results = iter([subprocess.CompletedProcess([], 0, "LoadState=loaded\nActiveState=active\nExecMainStatus=0\n", ""),
                    subprocess.CompletedProcess([], 0, "LoadState=loaded\nActiveState=inactive\nExecMainStatus=0\n", "")])
    sleeps = []
    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: next(results))
    monkeypatch.setattr(runner.time, "sleep", sleeps.append)
    runner.wait_for_unit("synthetic.service")
    assert sleeps == [20]


def test_invalid_unit_and_dry_run_execution_flags_are_rejected():
    with pytest.raises(ValueError, match="Invalid prerequisite"):
        runner.wait_for_unit("../unexpected")
    with pytest.raises(SystemExit):
        runner.main(["--dry-run", "--finish-checks"])


def test_read_only_status_counts_only_its_config_checkpoints(tmp_path, monkeypatch, capsys):
    _, digest = runner.training_search.load_config(runner.CONFIG)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner.training_search, "workflow_state", lambda *args, **kwargs: ("pending", "ready"))
    monkeypatch.setattr(runner.training_search, "run", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("status must not fit")))
    path = tmp_path / "results" / "tuning_cv.csv"
    path.parent.mkdir()
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["track", "config_sha256", "candidate", "fold", "status"])
        writer.writeheader()
        writer.writerows([{"track": "heart", "config_sha256": digest, "candidate": "first", "fold": 0, "status": "ok"},
                          {"track": "heart", "config_sha256": "other-bank", "candidate": "first", "fold": 0, "status": "ok"}])
    assert runner.main(["--status"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["training_cv"] == {"completed": 1, "successful": 1, "failed": 0, "remaining": 35}
    assert data["final_evaluation_status"] == "not run"
