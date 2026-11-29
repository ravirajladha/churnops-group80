import json

import numpy as np
import pandas as pd
import pytest

from churnops.eda import (
    EdaResult,
    bin_features,
    categorical_associations,
    churn_rate_by,
    encode_features,
    feature_importance,
    numeric_correlations,
    numeric_target_association,
    run_eda,
)
from churnops.preprocess import run_preprocess

NUMERIC = ["months", "bill", "total"]


@pytest.fixture
def clean(cfg, tiny_df):
    return run_preprocess(tiny_df, cfg)[0]


def test_numeric_correlations_symmetric_with_unit_diagonal(cfg, clean):
    corr = numeric_correlations(clean, cfg)
    assert list(corr.columns) == NUMERIC
    np.testing.assert_allclose(corr.values, corr.values.T)
    np.testing.assert_allclose(np.diag(corr.values), 1.0)
    assert corr.loc["months", "total"] > 0.5  # total = months * bill


def test_constant_column_correlation_is_none_in_json(cfg, clean):
    result = run_eda(clean.assign(bill=50.0), cfg)
    data = result.to_dict()
    assert data["correlations"]["bill"]["months"] is None
    json.dumps(data, allow_nan=False)


def test_cramers_v_range_and_extremes(cfg, clean):
    rng = np.random.default_rng(1)
    frame = clean.assign(
        paperless=clean["left"],  # identical to the target
        plan=rng.choice(["a", "b", "c"], size=len(clean)),  # independent of it
    )
    scores = categorical_associations(frame, cfg)
    assert all(0.0 <= v <= 1.0 for v in scores.values() if v is not None)
    assert scores["paperless"] > 0.99
    assert scores["plan"] < 0.2


def test_cramers_v_drives_on_seeded_data(cfg, clean):
    scores = categorical_associations(clean, cfg)
    assert scores["plan"] > scores["paperless"]


def test_point_biserial_in_range_and_none_for_constant(cfg, clean):
    scores = numeric_target_association(clean.assign(bill=50.0), cfg)
    assert scores["bill"] is None
    assert -1.0 <= scores["months"] <= 1.0


def test_bin_features_uses_labels_and_never_gives_nan(cfg, clean):
    frame = clean.copy()
    frame.loc[0, "months"] = 0  # on the lowest edge
    frame.loc[1, "months"] = -5  # below the first edge
    frame.loc[2, "months"] = 500  # above the last edge
    binned = bin_features(frame, cfg)
    assert binned["months_bin"].notna().all()
    assert set(binned["months_bin"].astype(str)) <= {"new", "mid", "long"}
    assert binned.loc[0, "months_bin"] == "new"
    assert binned.loc[1, "months_bin"] == "new"
    assert binned.loc[2, "months_bin"] == "long"
    assert "months_bin" not in clean.columns


def test_encode_features_is_numeric_without_id_and_target_is_01(cfg, clean):
    encoded = encode_features(clean, cfg)
    assert "id" not in encoded.columns
    assert all(pd.api.types.is_numeric_dtype(encoded[c]) for c in encoded.columns)
    assert set(encoded["left"].unique()) <= {0, 1}
    assert encoded["left"].sum() == (clean["left"] == "Yes").sum()
    assert {"plan_monthly", "plan_yearly", "plan_two-year"} <= set(encoded.columns)  # one-hot
    assert "paperless_Yes" in encoded.columns and "paperless_No" not in encoded.columns  # binary -> one 0/1 column


def test_feature_importance_top_k_sorted_and_finds_the_driver(cfg, clean):
    frame = clean.assign(left=clean["paperless"])  # paperless fully determines the target
    scores = feature_importance(encode_features(frame, cfg), cfg)
    assert len(scores) == cfg.eda.top_k_features
    values = [s.score for s in scores]
    assert values == sorted(values, reverse=True)
    assert scores[0].name == "paperless_Yes"


def test_feature_importance_mutual_info(tmp_path, clean):
    from conftest import make_config_dict

    from churnops.config import parse_config

    data = make_config_dict()
    data["eda"]["importance"] = "mutual_info"
    cfg = parse_config(data, root=tmp_path)
    frame = clean.assign(left=clean["paperless"])
    scores = feature_importance(encode_features(frame, cfg), cfg)
    assert scores[0].name == "paperless_Yes"


def test_churn_rate_by_category(cfg, clean):
    rates = churn_rate_by(clean, "plan", cfg)
    assert rates["monthly"] > rates["two-year"]
    assert all(0.0 <= r <= 1.0 for r in rates.values())


def test_run_eda_returns_json_safe_result(cfg, clean):
    result = run_eda(clean, cfg)
    assert isinstance(result, EdaResult)
    data = result.to_dict()
    json.dumps(data, allow_nan=False)
    assert data["rows"] == len(clean)
    assert 0 < data["target_rate"] < 1
    assert data["feature_importance"][0]["name"].startswith("plan_")
    assert "months_bin" in data["churn_rate_by_bin"]
    assert "plan" in data["churn_rate_by_category"]
