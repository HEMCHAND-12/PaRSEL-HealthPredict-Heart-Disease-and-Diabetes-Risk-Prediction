from __future__ import annotations

import csv
from pathlib import Path

from scripts.heart_clean_v2 import LEDGER_COLUMNS, _append


def test_recovery_version_skips_a_previously_scored_configuration(tmp_path, monkeypatch):
    import scripts.heart_clean_v2 as runner

    ledger = tmp_path / "ledger.csv"
    monkeypatch.setattr(runner, "LEDGER", ledger)
    monkeypatch.setattr(runner, "SUMMARY", tmp_path / "summary.json")
    monkeypatch.setattr(runner, "load_raw", lambda: object())
    monkeypatch.setattr(runner, "_hash", lambda path: "hash")
    monkeypatch.setattr(runner, "load_or_build_split", lambda raw, digest: None)
    monkeypatch.setattr(runner, "datasets", lambda raw, split: {"raw_raw": ([1], [2])})
    monkeypatch.setattr(runner, "_inner_group_split", lambda train: ([1], [1]))
    monkeypatch.setattr(runner, "VERSIONS", ("raw_raw",))
    monkeypatch.setattr(runner, "CONFIGS", (("XGBoost", "none"),))
    _append({"run_key": "HEART:CLEAN:raw_raw:XGBoost:none:max_f1:clean_v2",
             "record_type": "test_evaluation", "status": "ok"})

    def forbidden(*args, **kwargs):
        raise AssertionError("a scored configuration must not be fitted again")

    monkeypatch.setattr(runner, "run_with_hard_timeout", forbidden)
    runner.run(None, None, None, "recovery_v3")
    assert len(list(csv.DictReader(ledger.open()))) == 1


def test_clean_v2_rejects_a_duplicate_attempt_key(tmp_path: Path, monkeypatch) -> None:
    ledger = tmp_path / "ledger.csv"
    monkeypatch.setattr("scripts.heart_clean_v2.LEDGER", ledger)
    row = {name: "" for name in LEDGER_COLUMNS}
    row.update({"run_key": "unique", "status": "started"})
    _append(row)
    try:
        _append(row)
    except ValueError as error:
        assert "Duplicate clean_v2 run key" in str(error)
    else:
        raise AssertionError("duplicate key was accepted")
    assert len(list(csv.DictReader(ledger.open()))) == 1
