"""Charts for the EDA (assignment step 1.4). Each function returns matplotlib figures; saving is
the caller's job (`RunContext.save_figure`). Uses the non-interactive Agg backend: no windows,
safe inside a scheduled pipeline.
"""

from __future__ import annotations

import math
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from churnops.config import PipelineConfig  # noqa: E402
from churnops.eda import EdaResult, FeatureScore, bin_features, churn_rate_by, numeric_correlations  # noqa: E402

STAY, LEAVE = "#4C78A8", "#E45756"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _grid(count: int, columns: int = 4) -> tuple[Figure, list]:
    rows = max(1, math.ceil(count / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.2 * rows), squeeze=False)
    flat = list(axes.flat)
    for ax in flat[count:]:
        ax.set_visible(False)
    return fig, flat[:count]


def _message(fig_title: str, text: str) -> Figure:
    fig, ax = plt.subplots(figsize=(6, 2.5))
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=11)
    ax.set_title(fig_title)
    return fig


# ---------------------------------------------------------------- univariate


def univariate_charts(df: pd.DataFrame, cfg: PipelineConfig) -> dict[str, Figure]:
    figures: dict[str, Figure] = {}
    for column in cfg.dataset.numeric:
        values = df[column].astype("float64").dropna()
        fig, (hist, box) = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"width_ratios": [3, 1]})
        hist.hist(values, bins=30, color=STAY, edgecolor="white")
        hist.set_title(f"{column}: distribution ({len(values)} rows)")
        hist.set_xlabel(column)
        hist.set_ylabel("customers")
        box.boxplot(values, vert=True, widths=0.5)
        box.set_title("box plot")
        box.set_xticks([])
        fig.tight_layout()
        figures[_safe(f"uni_numeric_{column}")] = fig

    columns = [*cfg.dataset.categorical, cfg.dataset.target]
    fig, axes = _grid(len(columns))
    for ax, column in zip(axes, columns):
        counts = df[column].astype(str).value_counts()
        ax.bar(range(len(counts)), counts.values, color=STAY)
        ax.set_xticks(range(len(counts)), [str(v) for v in counts.index], rotation=25, ha="right", fontsize=8)
        ax.set_title(column, fontsize=10)
    fig.suptitle("Categorical columns: customers per value", fontsize=13)
    fig.tight_layout()
    figures["uni_categorical_counts"] = fig
    return figures


# ---------------------------------------------------------------- bivariate


def bivariate_charts(df: pd.DataFrame, cfg: PipelineConfig) -> dict[str, Figure]:
    target, positive = cfg.dataset.target, cfg.dataset.positive_label
    figures: dict[str, Figure] = {}
    is_positive = df[target].astype(str) == positive

    fig, axes = _grid(len(cfg.dataset.numeric), columns=min(3, len(cfg.dataset.numeric)))
    for ax, column in zip(axes, cfg.dataset.numeric):
        groups = [df.loc[~is_positive, column].astype("float64"), df.loc[is_positive, column].astype("float64")]
        labels = [f"{target}: other", f"{target}: {positive}"]
        ax.boxplot([g.dropna() for g in groups], tick_labels=labels, widths=0.5)
        ax.set_title(f"{column} by {target}", fontsize=10)
    fig.suptitle(f"Numeric columns vs {target}", fontsize=13)
    fig.tight_layout()
    figures["bi_numeric_vs_target"] = fig

    overall = float(is_positive.mean()) if len(df) else 0.0
    fig, axes = _grid(len(cfg.dataset.categorical))
    for ax, column in zip(axes, cfg.dataset.categorical):
        rates = churn_rate_by(df, column, cfg)
        names = list(rates)
        ax.bar(range(len(names)), [rates[n] * 100 for n in names], color=LEAVE)
        ax.axhline(overall * 100, color="grey", linestyle="--", linewidth=1)
        ax.set_xticks(range(len(names)), names, rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_title(column, fontsize=10)
    fig.suptitle(f"{target} rate (%) per category value; dashed line = overall {overall:.1%}", fontsize=13)
    fig.tight_layout()
    figures["bi_churn_rate_by_category"] = fig

    binned = bin_features(df, cfg)
    for column in cfg.eda.bins:
        rates = churn_rate_by(binned, f"{column}_bin", cfg)
        labels = [label for label in cfg.eda.bins[column].labels if label in rates]
        fig, ax = plt.subplots(figsize=(7, 3.8))
        bars = ax.bar(labels, [rates[label] * 100 for label in labels], color=LEAVE)
        ax.bar_label(bars, fmt="%.1f%%")
        ax.set_ylim(0, 100)
        ax.set_ylabel(f"{target} rate (%)")
        ax.set_title(f"{target} rate by {column} band")
        fig.tight_layout()
        figures[_safe(f"bi_churn_rate_{column}_bin")] = fig
    return figures


# ---------------------------------------------------------------- summary charts


def correlation_heatmap(corr: pd.DataFrame) -> Figure:
    fig, ax = plt.subplots(figsize=(1.6 * len(corr) + 2, 1.3 * len(corr) + 1.5))
    image = ax.imshow(corr.fillna(0).values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            value = corr.iat[i, j]
            colour = "white" if pd.notna(value) and abs(value) > 0.6 else "black"
            ax.text(j, i, "n/a" if pd.isna(value) else f"{value:.2f}", ha="center", va="center", fontsize=10, color=colour)
    fig.colorbar(image, ax=ax, shrink=0.8)
    ax.set_title("Pearson correlation (numeric columns)")
    fig.tight_layout()
    return fig


def importance_chart(scores: list[FeatureScore]) -> Figure:
    if not scores:
        return _message("Feature importance", "Not available: this batch has only one target class.")
    names = [s.name for s in scores][::-1]
    values = [s.score for s in scores][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(scores) + 1.5))
    ax.barh(names, values, color=STAY)
    ax.set_xlabel("importance")
    ax.set_title(f"Top {len(scores)} features")
    fig.tight_layout()
    return fig


def all_charts(df: pd.DataFrame, cfg: PipelineConfig, eda: EdaResult) -> dict[str, Figure]:
    figures = {**univariate_charts(df, cfg), **bivariate_charts(df, cfg)}
    figures["correlation_heatmap"] = correlation_heatmap(numeric_correlations(df, cfg))
    figures["feature_importance"] = importance_chart(eda.feature_importance)
    return figures
