import csv
import json

import pytest

from scripts import final_status, run_queue
from scripts.execute_master import ORDER, commit_paths, consecutive_failures


def ledger(root, records):
    path = root / "results" / "component_experiments.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return path


def test_integrity_rejects_prefix_edits_and_new_duplicates(tmp_path):
    path = ledger(tmp_path, [{"run_key": "existing", "status": "ok"}])
    baseline = final_status.snapshot(tmp_path)
    with path.open("a") as stream:
        stream.write("new,failed\n")
    assert final_status.integrity(tmp_path, baseline) == []
    with path.open("a") as stream:
        stream.write("new,ok\n")
    assert "new duplicate" in str(final_status.integrity(tmp_path, baseline))
    path.write_text(path.read_text().replace("existing", "tampered"))
    assert "evidence bytes changed" in str(final_status.integrity(tmp_path, baseline))


def test_integrity_preserves_legacy_duplicates_and_rejects_partial_csv(tmp_path):
    path = ledger(tmp_path, [{"run_key": "legacy", "status": "ok"}] * 2)
    baseline = final_status.snapshot(tmp_path)
    assert final_status.integrity(tmp_path, baseline) == []
    with path.open("a") as stream:
        stream.write("incomplete")
    assert "corrupt ledger" in str(final_status.integrity(tmp_path, baseline))


def test_honest_inventory_excludes_diagnostic_protocol_and_failed_rows(tmp_path):
    base = {"run_key": "good", "status": "ok", "split_protocol": "fully_group_safe", "test_predictor_overlap_rows": "0", "accuracy": ".60", "track": "heart"}
    ledger(tmp_path, [base, dict(base, run_key="leaky", split_protocol="paper_random_reduce_first", accuracy=".99"), dict(base, run_key="bad", status="failed", accuracy="1")])
    assert [r["run_key"] for r in final_status.qualified(tmp_path)] == ["good"]
    assert final_status.maximum(final_status.qualified(tmp_path), "accuracy")["run_key"] == "good"


def test_wall_budget_does_not_claim_a_cell_or_write_a_result(tmp_path, monkeypatch):
    monkeypatch.setattr(run_queue, "ROOT", tmp_path)
    monkeypatch.setattr(run_queue, "source_hash", lambda track: "synthetic")
    cell = run_queue.Cell("J7", "heart")
    assert run_queue.run([cell], max_wall_seconds=1) == 2
    assert not run_queue.marker_path(cell).exists()
    assert not run_queue.ledger_path(cell).exists()


def test_track_filter_and_budget_cli_validation():
    selected = run_queue.selected(run_queue.plan(), only="J7", track="diabetes")
    assert len(selected) == 160 and {c.track for c in selected} == {"diabetes"}
    with pytest.raises(SystemExit):
        run_queue.main(["--run", "--only", "J2", "--max-wall-seconds", "10"])


def test_sampler_exclusion_preserves_the_plan_and_omits_only_component_cells():
    plan = run_queue.plan()
    cells = run_queue.selected(plan, only="J5", exclude_samplers=["MWMOTE_reference"])
    assert len(cells) == 20 and all(c.sampler == "RWOS_reference" for c in cells)
    assert len(run_queue.selected(plan, only="J5")) == 40
    assert run_queue.selected(plan, only="J8", exclude_samplers=["ROS"]) == run_queue.selected(plan, only="J8")


def test_master_records_interrupted_state_before_returning(tmp_path, monkeypatch):
    from scripts import execute_master as master
    monkeypatch.setattr(master, "ROOT", tmp_path)
    monkeypatch.setattr(run_queue, "plan", lambda: [run_queue.Cell("J5", "heart")])
    monkeypatch.setattr(run_queue, "run", lambda *args, **kwargs: 130)
    assert master.main(["--from-job", "J5", "--until-job", "J5"]) == 130
    state = json.loads((tmp_path / "logs" / "master_state.json").read_text())
    assert state["status"] == "interrupted" and state["exit_code"] == 130 and state["ended"]


def test_master_marks_a_successful_filtered_subset_partial(tmp_path, monkeypatch):
    from scripts import execute_master as master
    monkeypatch.setattr(master, "ROOT", tmp_path)
    monkeypatch.setattr(run_queue, "plan", lambda: [run_queue.Cell("J5", "heart", sampler=s) for s in ("MWMOTE_reference", "RWOS_reference")])
    ran = []
    monkeypatch.setattr(run_queue, "run", lambda cells, **kwargs: ran.extend(cells) or 0)
    monkeypatch.setattr(master, "job_success", lambda cells: True)
    monkeypatch.setattr(master, "boundary", lambda *args: None)
    assert master.main(["--from-job", "J5", "--until-job", "J5", "--exclude-sampler", "MWMOTE_reference"]) == 0
    assert [c.sampler for c in ran] == ["RWOS_reference"]
    state = json.loads((tmp_path / "logs" / "master_state.json").read_text())
    assert state["status"] == "partial" and state["excluded_cells"] == 1




def test_master_policy_resets_on_success_and_stops_after_three_failures():
    failures = 0
    for _ in range(3):
        failures = consecutive_failures(failures, False)
    assert failures == 3
    assert consecutive_failures(failures, True) == 0


def test_commit_allowlist_excludes_source_data_archives_and_caches():
    paths = commit_paths()
    assert paths and "scripts/run_queue.py" in paths
    assert all(not p.endswith(".zip") and "__pycache__" not in p and not p.startswith(".venv") for p in paths)
    assert not {"results/config.json", "cardio_train.csv", "diabetes_prediction_dataset.csv"} & set(paths)


def test_remaining_queue_and_master_prioritise_protocol_before_grid():
    expected = ("J6", "J4", "J8", "J5", "J7", "J9")
    assert ORDER[2:] == expected
    actual = tuple(dict.fromkeys(c.job for c in run_queue.plan() if c.job not in ("J1", "J2", "J3")))
    assert actual == expected


@pytest.mark.parametrize("successful,expected_exit", [(True, 0), (False, 2)])
def test_completed_controller_skips_fitting_and_preserves_failure_exit(tmp_path, monkeypatch, successful, expected_exit):
    from scripts import execute_master, finish_project
    config = tmp_path / "completion.json"
    config.write_text(json.dumps({"memory_limit_mb": 2048, "standalone_timeout_seconds": 600,
                                  "stack_timeout_seconds": 1800, "threads": 1, "jobs": ["J4"]}))
    baseline = tmp_path / "results" / "state" / "execution_baseline.json"
    baseline.parent.mkdir(parents=True)
    baseline.write_text("{}")
    monkeypatch.setattr(finish_project, "ROOT", tmp_path)
    monkeypatch.setattr(finish_project, "CONFIG", config)
    monkeypatch.setattr(finish_project, "status", lambda: {"done": 1, "pending": 0, "blocked": 0})
    monkeypatch.setattr(execute_master, "job_success", lambda cells: successful)
    monkeypatch.setattr(run_queue, "plan", lambda: [run_queue.Cell("J4", "heart")])
    def must_not_fit():
        raise AssertionError("Completed configurations must not initialise a fit")
    monkeypatch.setattr(finish_project, "warm_runtime", must_not_fit)
    assert finish_project.main(["--run"]) == expected_exit
    assert not (tmp_path / "results" / "completion_manifests").exists()
