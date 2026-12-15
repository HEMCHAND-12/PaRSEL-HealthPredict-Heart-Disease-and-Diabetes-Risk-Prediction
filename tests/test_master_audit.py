"""Audit interrupted component attempts without requiring a result CSV."""
import json

from scripts import master_audit


def test_component_audit_retains_unfinished_and_corrupt_markers(tmp_path, monkeypatch):
    monkeypatch.setattr(master_audit, "ROOT", tmp_path)
    monkeypatch.setattr(master_audit, "LEDGERS", ("component_experiments",))
    directory = tmp_path / "results" / "component_attempts"
    directory.mkdir(parents=True)
    (directory / "started.json").write_text(json.dumps({"run_key": "synthetic:started"}))
    (directory / "damaged.json").write_text("{")
    result = master_audit.audit()
    assert result["component_unresolved_markers"] == ["synthetic:started"]
    assert len(result["component_marker_errors"]) == 1
    (directory.parent / "component_experiments.csv").write_text("run_key,status\nsynthetic:started,failed\n")
    result = master_audit.audit()
    assert result["component_unresolved_markers"] == []
    assert result["component_experiments"]["statuses"] == {"failed": 1}
