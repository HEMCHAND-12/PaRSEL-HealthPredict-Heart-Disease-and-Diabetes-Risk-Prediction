"""Synthetic ledger checks; report generation cannot fit or modify models."""
import copy

import pytest

from scripts.evidence_report import (
    coverage,
    eligible_corrected_c,
    fixed_comparisons,
    planned_cells,
)


def fake_rows(grid):
    fields = ("track", "dataset_variant", "seed", "sampler", "reducer", "model")
    return [dict(zip(fields, cell, strict=True), run_key=f"fake:{i}", status="ok")
            for i, cell in enumerate(sorted(planned_cells(grid)))]


def matched():
    common = {"track": "heart", "seed": "42", "sampler": "ROS", "reducer": "LDA", "model": "PaRSEL", "status": "ok"}
    return [
        {**common, "run_key": "synthetic:A", "dataset_variant": "audited_v2_heart_A_literal_reduce_first",
         "split_protocol": "paper_random_reduce_first", "reducer_scope": "full_data_leaky",
         "test_predictor_overlap_rows": "5", "accuracy": "0.8", "roc_auc": "0.85"},
        {**common, "run_key": "synthetic:C", "dataset_variant": "audited_v2_heart_C_fully_group_safe",
         "split_protocol": "fully_group_safe", "reducer_scope": "train_only",
         "test_predictor_overlap_rows": "0", "accuracy": "0.7", "roc_auc": "0.81"},
    ]


@pytest.mark.parametrize("grid", ["legacy", "audited_v2"])
def test_each_grid_has_1152_distinct_configurations(grid):
    rows = fake_rows(grid)
    stats = coverage(rows, grid)
    assert stats["complete"]
    assert stats["terminal_cells"] == stats["expected"] == 1152
    rows[0]["status"] = "started"
    stats = coverage(rows, grid)
    assert not stats["complete"] and stats["missing"] == 1
    rows[0]["status"] = "failed"
    assert coverage(rows, grid)["complete"]  # terminal coverage, not all-success claim


def test_duplicate_versions_do_not_inflate_coverage_or_choose_a_best_result():
    rows = fake_rows("audited_v2")
    rows.append({**rows[0], "run_key": "new_version", "accuracy": "0.99"})
    stats = coverage(rows, "audited_v2")
    assert stats["rows"] == 1153 and stats["terminal_cells"] == 1152
    assert not stats["complete"] and stats["duplicate_configurations"] == 1
    rows[0]["run_key"] = rows[1]["run_key"]
    assert coverage(rows, "audited_v2")["duplicate_run_keys"] == 1


def test_unexpected_cells_and_mixed_grids_are_visible():
    rows = fake_rows("legacy") + fake_rows("audited_v2")
    assert coverage(rows, "legacy")["rows"] == coverage(rows, "audited_v2")["rows"] == 1152
    rows.append({**rows[-1], "dataset_variant": "audited_v2_heart_unknown"})
    assert coverage(rows, "audited_v2")["unexpected_cells"] == 1
    assert not coverage(rows, "audited_v2")["complete"]


def test_fixed_comparison_requires_matched_cell_and_records_exact_keys():
    rows = matched()
    assert eligible_corrected_c(rows[1])
    result = fixed_comparisons(rows)[-1]
    assert result["status"] == "ok"
    assert result["accuracy_gap_A_minus_C"] == pytest.approx(0.1)
    assert result["roc_auc_gap_A_minus_C"] == pytest.approx(0.04)
    assert result["A_run_key"] == "synthetic:A"
    assert result["C_run_key"] == "synthetic:C"
    assert all(r["status"] == "pending" for r in fixed_comparisons(rows)[:-1])
    rows[1]["sampler"] = "SMOTE"
    assert fixed_comparisons(rows)[-1]["status"] == "pending"


@pytest.mark.parametrize("field,value", [("status", "failed"), ("reducer_scope", "full_data_leaky"),
                                          ("test_predictor_overlap_rows", "1"), ("accuracy", "nan"),
                                          ("accuracy", "1.2"), ("split_protocol", "random")])
def test_invalid_corrected_c_cannot_supply_a_gap(field, value):
    rows = matched()
    rows[1][field] = value
    assert fixed_comparisons(rows)[-1]["status"] == "unavailable"


def test_duplicate_fixed_cells_are_ambiguous_even_if_a_later_score_is_higher():
    rows = matched()
    rows.append({**rows[1], "run_key": "synthetic:C:new", "accuracy": "0.99"})
    assert fixed_comparisons(rows)[-1]["status"] == "ambiguous"
    assert "accuracy_gap_A_minus_C" not in fixed_comparisons(rows)[-1]


def test_fixed_comparisons_do_not_mutate_input():
    rows = matched()
    preserved = copy.deepcopy(rows)
    result = fixed_comparisons(rows)
    assert rows == preserved
    assert result[-1]["A_run_key"] == "synthetic:A"
    assert result[-1]["C_run_key"] == "synthetic:C"
