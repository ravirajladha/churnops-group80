import json
import warnings

import numpy as np
import pandas as pd
import pytest
from conftest import make_config_dict

from churnops.config import parse_config
from churnops.preprocess import (
    cap_outliers,
    data_types,
    drop_duplicates,
    impute_numeric,
    missing_values,
    normalise,
    run_preprocess,
    summary_statistics,
)

NUMERIC = ["months", "bill", "total"]


def _cfg(tmp_path, **preprocess):
    data = make_config_dict()
    data["preprocess"].update(preprocess)
    return parse_config(data, root=tmp_path)


def test_summary_statistics_cover_numeric_and_categorical(cfg, tiny_df):
    stats = summary_statistics(tiny_df, cfg)
    assert set(stats["numeric"]) == set(NUMERIC)
    assert stats["numeric"]["months"]["min"] >= 1
    assert stats["numeric"]["total"]["count"] == 298  # 2 missing
    assert stats["categorical"]["plan"]["unique"] == 3
    assert stats["categorical"]["plan"]["top"] == "monthly"


def test_data_types_are_plain_strings(tiny_df):
    types = data_types(tiny_df)
    assert types["bill"] == "float64"
    assert all(isinstance(v, str) for v in types.values())


def test_missing_values_reports_count_and_percent(tiny_df):
    info = missing_values(tiny_df)
    assert info["total"].count == 2
    assert info["total"].percent == pytest.approx(2 / 300 * 100)
    assert info["bill"].count == 0


def test_impute_median_fills_and_does_not_touch_input(cfg, tiny_df):
    expected = tiny_df["total"].dropna().median()
    filled, fills = impute_numeric(tiny_df, cfg)
    assert fills["total"] == pytest.approx(expected)
    assert filled[NUMERIC].isna().sum().sum() == 0
    assert filled.loc[3, "total"] == pytest.approx(expected)
    assert tiny_df["total"].isna().sum() == 2  # input untouched


def test_impute_mean(tmp_path, tiny_df):
    cfg = _cfg(tmp_path, impute="mean")
    _, fills = impute_numeric(tiny_df, cfg)
    assert fills["total"] == pytest.approx(tiny_df["total"].mean())


def test_normalise_minmax(cfg, tiny_df):
    filled, _ = impute_numeric(tiny_df, cfg)
    scaled, params = normalise(filled, cfg)
    for column in NUMERIC:
        assert scaled[column].min() == pytest.approx(0.0)
        assert scaled[column].max() == pytest.approx(1.0)
    assert params["bill"].method == "minmax"


def test_normalise_zscore(tmp_path, tiny_df):
    cfg = _cfg(tmp_path, normalise="zscore")
    filled, _ = impute_numeric(tiny_df, cfg)
    scaled, _ = normalise(filled, cfg)
    for column in NUMERIC:
        assert scaled[column].mean() == pytest.approx(0.0, abs=1e-9)
        assert np.std(scaled[column]) == pytest.approx(1.0)


def test_constant_column_normalises_to_zero_without_warnings(cfg, tiny_df):
    frame = tiny_df.assign(bill=50.0)
    filled, _ = impute_numeric(frame, cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        scaled, _ = normalise(filled, cfg)
    assert (scaled["bill"] == 0.0).all()


def test_drop_duplicates_removes_exact_rows_and_repeated_ids(cfg, tiny_df):
    repeated_id = tiny_df.iloc[[5]].assign(bill=999.0)  # same id, different values
    frame = pd.concat([tiny_df, tiny_df.iloc[[0]], repeated_id], ignore_index=True)
    deduped, info = drop_duplicates(frame, cfg)
    assert info.exact_rows == 1
    assert info.repeated_ids == 1
    assert len(deduped) == len(tiny_df)
    assert deduped.loc[deduped["id"] == tiny_df.loc[5, "id"], "bill"].item() == tiny_df.loc[5, "bill"]  # first kept


def test_cap_outliers_clips_to_iqr_fence(cfg, tiny_df):
    frame, _ = impute_numeric(tiny_df, cfg)
    frame.loc[0, "bill"] = 10_000.0
    q1, q3 = frame["bill"].quantile([0.25, 0.75])
    fence = q3 + 1.5 * (q3 - q1)
    capped, info = cap_outliers(frame, cfg)
    assert info["bill"].capped == 1
    assert info["bill"].upper == pytest.approx(fence)
    assert capped.loc[0, "bill"] == pytest.approx(fence)
    assert frame.loc[0, "bill"] == 10_000.0  # input untouched


def test_cap_outliers_none_changes_nothing(tmp_path, tiny_df):
    cfg = _cfg(tmp_path, outliers="none")
    frame = tiny_df.copy()
    frame.loc[0, "bill"] = 10_000.0
    capped, info = cap_outliers(frame, cfg)
    assert info == {}
    pd.testing.assert_frame_equal(capped, frame)


def test_cap_outliers_leaves_constant_column_alone(cfg, tiny_df):
    frame = tiny_df.assign(bill=50.0)
    capped, info = cap_outliers(frame, cfg)
    assert info["bill"].capped == 0
    assert (capped["bill"] == 50.0).all()


def test_run_preprocess_returns_clean_scaled_and_result(cfg, tiny_df):
    frame = pd.concat([tiny_df, tiny_df.iloc[[0]]], ignore_index=True)
    before = frame.copy()
    clean, scaled, result = run_preprocess(frame, cfg)

    assert result.rows_in == 301 and result.rows_out == 300
    assert result.duplicates.exact_rows == 1
    assert clean[NUMERIC].isna().sum().sum() == 0
    assert clean["months"].max() > 1  # original units
    assert scaled["months"].max() == pytest.approx(1.0)
    assert result.missing_before["total"].count == 2
    assert result.missing_after["total"].count == 0
    assert set(result.fill_values) == set(NUMERIC)
    pd.testing.assert_frame_equal(frame, before)


def test_preprocess_result_is_strict_json(cfg, tiny_df):
    *_, result = run_preprocess(tiny_df.assign(bill=50.0), cfg)
    json.dumps(result.to_dict(), allow_nan=False)
