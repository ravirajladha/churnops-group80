import json

import pandas as pd
import pytest
from conftest import make_config_dict

from churnops.config import parse_config
from churnops.quality import DataContractError, QualityReport, check_quality


def _check(report: QualityReport, name: str):
    matches = [c for c in report.checks if c.name == name]
    assert matches, f"no check named {name}: {[c.name for c in report.checks]}"
    return matches[0]


def test_clean_frame_passes(cfg, tiny_df):
    report = check_quality(tiny_df, cfg)
    assert report.passed is True, [c for c in report.checks if not c.passed]
    assert report.rows == len(tiny_df)


def test_missing_configured_column_is_a_hard_failure_naming_it(cfg, tiny_df):
    with pytest.raises(DataContractError, match="bill"):
        check_quality(tiny_df.drop(columns=["bill"]), cfg)


def test_duplicate_ids_are_recorded_not_raised(cfg, tiny_df):
    frame = pd.concat([tiny_df, tiny_df.head(3)], ignore_index=True)
    report = check_quality(frame, cfg)
    check = _check(report, "duplicate_ids")
    assert check.passed is False
    assert "3" in check.detail
    assert report.passed is False


def test_single_target_class_is_recorded_not_raised(cfg, tiny_df):
    frame = tiny_df[tiny_df["left"] == "No"]
    report = check_quality(frame, cfg)
    assert _check(report, "target_balance").passed is False


def test_unexpected_target_value_fails_validity(cfg, tiny_df):
    frame = tiny_df.copy()
    frame.loc[0, "left"] = "Maybe"
    assert _check(check_quality(frame, cfg), "target_values").passed is False


def test_min_rows_enforced_in_full_mode(cfg, tiny_df):
    report = check_quality(tiny_df.head(20), cfg)  # min_rows is 50
    assert _check(report, "row_count").passed is False


def test_min_rows_not_enforced_in_growing_mode(tmp_path, tiny_df):
    data = make_config_dict()
    data["batch"]["mode"] = "growing"
    cfg = parse_config(data, root=tmp_path)
    check = _check(check_quality(tiny_df.head(20), cfg), "row_count")
    assert check.passed is True
    assert "growing" in check.detail


def test_missing_values_reported_per_column(cfg, tiny_df):
    check = _check(check_quality(tiny_df, cfg), "missing_values")
    assert check.passed is True  # 2 of 300 is well under the limit
    assert "total" in check.detail


def test_mostly_empty_column_fails_completeness(cfg, tiny_df):
    frame = tiny_df.copy()
    frame.loc[frame.index[:200], "bill"] = float("nan")
    assert _check(check_quality(frame, cfg), "missing_values").passed is False


def test_report_is_json_safe(cfg, tiny_df):
    json.dumps(check_quality(tiny_df, cfg).to_dict(), allow_nan=False)


def test_does_not_mutate_input(cfg, tiny_df):
    before = tiny_df.copy()
    check_quality(tiny_df, cfg)
    pd.testing.assert_frame_equal(tiny_df, before)

def test_unexpected_target_value_fails_validity(cfg, tiny_df):
    frame = tiny_df.copy()
    frame.loc[0, "left"] = "Maybe"
    assert _check(check_quality(frame, cfg), "target_values").passed is False

def test_non_negative_passes_for_clean_data(cfg, tiny_df):
    check = _check(check_quality(tiny_df, cfg), "non_negative")
    assert check.passed is True

def test_negative_value_fails_validity(cfg, tiny_df):
    frame = tiny_df.copy()
    frame.loc[0, "bill"] = -5

    check = _check(check_quality(frame, cfg), "non_negative")

    assert check.passed is False
    assert "bill" in check.detail