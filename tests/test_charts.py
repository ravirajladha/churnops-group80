import re

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

from churnops.charts import (
    all_charts,
    bivariate_charts,
    confusion_matrix_chart,
    correlation_heatmap,
    importance_chart,
    univariate_charts,
)
from churnops.eda import numeric_correlations, run_eda
from churnops.preprocess import run_preprocess

SAFE = re.compile(r"^[A-Za-z0-9_.-]+$")


@pytest.fixture
def clean(cfg, tiny_df):
    return run_preprocess(tiny_df, cfg)[0]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _check_dict(figures):
    assert figures, "no figures returned"
    for key, fig in figures.items():
        assert SAFE.match(key), key
        assert isinstance(fig, Figure)


def test_univariate_and_bivariate_charts(cfg, clean):
    uni = univariate_charts(clean, cfg)
    bi = bivariate_charts(clean, cfg)
    _check_dict(uni)
    _check_dict(bi)
    assert {"uni_numeric_months", "uni_categorical_counts"} <= set(uni)
    assert {"bi_numeric_vs_target", "bi_churn_rate_by_category", "bi_churn_rate_months_bin"} <= set(bi)


def test_heatmap_and_importance(cfg, clean):
    assert isinstance(correlation_heatmap(numeric_correlations(clean, cfg)), Figure)
    assert isinstance(importance_chart(run_eda(clean, cfg).feature_importance), Figure)


def test_confusion_matrix_chart():
    assert isinstance(confusion_matrix_chart([[50, 10], [5, 35]]), Figure)
    # Training skipped -> empty matrix -> a message image, not a crash.
    assert isinstance(confusion_matrix_chart([]), Figure)


def test_everything_works_on_a_30_row_batch_with_an_absent_category(cfg, clean):
    small = clean[clean["plan"] != "two-year"].head(30)
    result = run_eda(small, cfg)
    _check_dict(all_charts(small, cfg, result))


def test_everything_works_with_a_single_target_class(cfg, clean):
    one_class = clean[clean["left"] == "No"].head(40)
    result = run_eda(one_class, cfg)
    assert result.feature_importance == []
    figures = all_charts(one_class, cfg, result)
    _check_dict(figures)
    assert "feature_importance" in figures


def test_all_charts_names_are_unique_png_stems(cfg, clean):
    figures = all_charts(clean, cfg, run_eda(clean, cfg))
    assert "correlation_heatmap" in figures and "feature_importance" in figures
    assert len(figures) == len(set(figures))
