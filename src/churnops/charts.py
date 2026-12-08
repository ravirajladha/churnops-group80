"""Charts for the EDA (assignment step 1.4). Each function returns matplotlib figures; saving is
the caller's job (`RunContext.save_figure`). Uses the non-interactive Agg backend: no windows,
safe inside a scheduled pipeline.
"""

# ---------------------------------------------------------------
# IN PLAIN WORDS
# What this file does: draws the EDA pictures: how each column's values are spread out,
#   churn rate per category and per band, a correlation heatmap and a top-features bar chart.
#   It only builds the images; another part of the code saves them as PNG files.
# Where it fits: pipeline step "eda" = assignment step 1.4. The flow calls all_charts() after
#   run_eda(), then saves every figure into the run's artifacts folder.
# Words to know:
#   matplotlib = Python's standard charting library; figure = one image, axes (ax) = one panel in it
#   univariate = looking at one column on its own; bivariate = one column against the target
#   histogram = bar chart of how many rows fall into each value range
#   box plot = a box from Q1 to Q3 with a line at the median; dots beyond the whiskers are outliers
#   heatmap = a grid of coloured squares, colour = size of the number (here: correlation)
#   correlation = -1..1, how much two number columns rise and fall together
#   binning / band = a number range given a label, e.g. tenure 0-12 months = "0-1 yr"
#   feature importance = a score for how much each input column helps predict churn
# ---------------------------------------------------------------

from __future__ import annotations

import math
import re

import matplotlib

# "Agg" draws into memory only (no pop-up windows), which a server with no screen needs.
# It must be set before pyplot is imported, which is why the imports below are out of the usual order.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from churnops.config import PipelineConfig  # noqa: E402
from churnops.eda import EdaResult, FeatureScore, bin_features, churn_rate_by, numeric_correlations  # noqa: E402

# Two hex colours used everywhere: blue for "stayed" / neutral counts, red for "left" (churn rates).
STAY, LEAVE = "#4C78A8", "#E45756"


# Make a name safe for a file name: any run of odd characters becomes "_".
def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


# Make one image holding a grid of small panels (4 per row by default), one per column to draw.
# Spare panels in the last row are hidden so no empty boxes show.
def _grid(count: int, columns: int = 4) -> tuple[Figure, list]:
    # math.ceil rounds up: 17 charts at 4 per row need 5 rows.
    rows = max(1, math.ceil(count / columns))
    # figsize is in inches (width, height); squeeze=False always gives a 2-D grid of panels.
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.2 * rows), squeeze=False)
    # Flatten the 2-D grid into one simple list, left to right, top to bottom.
    flat = list(axes.flat)
    for ax in flat[count:]:
        ax.set_visible(False)
    return fig, flat[:count]


# A placeholder image with just a sentence, used when a chart cannot be drawn.
def _message(fig_title: str, text: str) -> Figure:
    fig, ax = plt.subplots(figsize=(6, 2.5))
    # Hide the axes lines and ticks: this image is only text.
    ax.axis("off")
    # (0.5, 0.5) = the centre of the panel.
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=11)
    ax.set_title(fig_title)
    return fig


# ---------------------------------------------------------------- univariate


# One column at a time: a histogram + box plot for each number column,
# and one grid of bar charts showing how many customers have each category value.
def univariate_charts(df: pd.DataFrame, cfg: PipelineConfig) -> dict[str, Figure]:
    figures: dict[str, Figure] = {}
    for column in cfg.dataset.numeric:
        # dropna() removes empty cells, which the drawing functions cannot handle.
        values = df[column].astype("float64").dropna()
        # Two panels side by side; width_ratios [3, 1] makes the histogram 3x wider than the box plot.
        fig, (hist, box) = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"width_ratios": [3, 1]})
        # Split the value range into 30 buckets and count the customers in each.
        hist.hist(values, bins=30, color=STAY, edgecolor="white")
        hist.set_title(f"{column}: distribution ({len(values)} rows)")
        hist.set_xlabel(column)
        hist.set_ylabel("customers")
        box.boxplot(values, vert=True, widths=0.5)
        box.set_title("box plot")
        box.set_xticks([])
        # tight_layout nudges titles and labels so they do not overlap.
        fig.tight_layout()
        figures[_safe(f"uni_numeric_{column}")] = fig

    columns = [*cfg.dataset.categorical, cfg.dataset.target]
    fig, axes = _grid(len(columns))
    # zip pairs each panel with a column name, like iterating two arrays together.
    for ax, column in zip(axes, columns):
        # Number of customers per value, most common first.
        counts = df[column].astype(str).value_counts()
        # Bars are placed at positions 0, 1, 2...; the next line writes the value names under them.
        ax.bar(range(len(counts)), counts.values, color=STAY)
        ax.set_xticks(range(len(counts)), [str(v) for v in counts.index], rotation=25, ha="right", fontsize=8)
        ax.set_title(column, fontsize=10)
    fig.suptitle("Categorical columns: customers per value", fontsize=13)
    fig.tight_layout()
    figures["uni_categorical_counts"] = fig
    return figures


# ---------------------------------------------------------------- bivariate


# Each column compared with Churn: do leavers look different from stayers?
def bivariate_charts(df: pd.DataFrame, cfg: PipelineConfig) -> dict[str, Figure]:
    target, positive = cfg.dataset.target, cfg.dataset.positive_label
    figures: dict[str, Figure] = {}
    # True for each customer who left, False for those who stayed.
    is_positive = df[target].astype(str) == positive

    # Chart 1: for each number column, a box plot of stayers next to a box plot of leavers.
    fig, axes = _grid(len(cfg.dataset.numeric), columns=min(3, len(cfg.dataset.numeric)))
    for ax, column in zip(axes, cfg.dataset.numeric):
        # Split the column into two groups: ~is_positive (stayed) and is_positive (left).
        groups = [df.loc[~is_positive, column].astype("float64"), df.loc[is_positive, column].astype("float64")]
        labels = [f"{target}: other", f"{target}: {positive}"]
        ax.boxplot([g.dropna() for g in groups], tick_labels=labels, widths=0.5)
        ax.set_title(f"{column} by {target}", fontsize=10)
    fig.suptitle(f"Numeric columns vs {target}", fontsize=13)
    fig.tight_layout()
    figures["bi_numeric_vs_target"] = fig

    # Chart 2: churn rate (%) for every value of every category, with the overall rate as a dashed line.
    # Average of True/False = share of True = overall churn rate.
    overall = float(is_positive.mean()) if len(df) else 0.0
    fig, axes = _grid(len(cfg.dataset.categorical))
    for ax, column in zip(axes, cfg.dataset.categorical):
        rates = churn_rate_by(df, column, cfg)
        names = list(rates)
        # Rates are 0..1; multiply by 100 to show percentages.
        ax.bar(range(len(names)), [rates[n] * 100 for n in names], color=LEAVE)
        # axhline = a horizontal line across the panel; bars above it churn more than average.
        ax.axhline(overall * 100, color="grey", linestyle="--", linewidth=1)
        ax.set_xticks(range(len(names)), names, rotation=25, ha="right", fontsize=8)
        # Fix the y-axis at 0..100% so every panel uses the same scale and is comparable.
        ax.set_ylim(0, 100)
        ax.set_title(column, fontsize=10)
    fig.suptitle(f"{target} rate (%) per category value; dashed line = overall {overall:.1%}", fontsize=13)
    fig.tight_layout()
    figures["bi_churn_rate_by_category"] = fig

    # Chart 3: churn rate per band (e.g. tenure "0-1 yr" vs "4-6 yr"), one chart per binned column.
    binned = bin_features(df, cfg)
    for column in cfg.eda.bins:
        rates = churn_rate_by(binned, f"{column}_bin", cfg)
        # Keep the band order from the config (not alphabetical) and skip bands with no customers.
        labels = [label for label in cfg.eda.bins[column].labels if label in rates]
        fig, ax = plt.subplots(figsize=(7, 3.8))
        bars = ax.bar(labels, [rates[label] * 100 for label in labels], color=LEAVE)
        # Write the percentage on top of each bar, e.g. "47.4%".
        ax.bar_label(bars, fmt="%.1f%%")
        ax.set_ylim(0, 100)
        ax.set_ylabel(f"{target} rate (%)")
        ax.set_title(f"{target} rate by {column} band")
        fig.tight_layout()
        figures[_safe(f"bi_churn_rate_{column}_bin")] = fig
    return figures


# ---------------------------------------------------------------- summary charts


# Draw the correlation grid as coloured squares: red = rise together, blue = move opposite.
def correlation_heatmap(corr: pd.DataFrame) -> Figure:
    # The image grows with the number of columns so labels always fit.
    fig, ax = plt.subplots(figsize=(1.6 * len(corr) + 2, 1.3 * len(corr) + 1.5))
    # imshow paints a grid of numbers as colours; RdBu_r = red for +1, blue for -1, white near 0.
    # fillna(0) paints undefined cells white; their text below still says "n/a".
    image = ax.imshow(corr.fillna(0).values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    # Write each number inside its square (row i, column j).
    for i in range(len(corr)):
        for j in range(len(corr)):
            # iat[i, j] = the single cell at row i, column j.
            value = corr.iat[i, j]
            # White text on dark squares, black on light ones, so it stays readable.
            colour = "white" if pd.notna(value) and abs(value) > 0.6 else "black"
            ax.text(j, i, "n/a" if pd.isna(value) else f"{value:.2f}", ha="center", va="center", fontsize=10, color=colour)
    # The colour legend bar at the side.
    fig.colorbar(image, ax=ax, shrink=0.8)
    ax.set_title("Pearson correlation (numeric columns)")
    fig.tight_layout()
    return fig


# Horizontal bar chart of the top features, most important at the top.
def importance_chart(scores: list[FeatureScore]) -> Figure:
    if not scores:
        return _message("Feature importance", "Not available: this batch has only one target class.")
    # [::-1] reverses the list: barh draws the first item at the bottom, so this puts the best on top.
    names = [s.name for s in scores][::-1]
    values = [s.score for s in scores][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(scores) + 1.5))
    # barh = horizontal bars, so long feature names fit on the left.
    ax.barh(names, values, color=STAY)
    ax.set_xlabel("importance")
    ax.set_title(f"Top {len(scores)} features")
    fig.tight_layout()
    return fig


# 2x2 picture of the model's right and wrong guesses on the test set.
# matrix = [[TN, FP], [FN, TP]]: rows are what really happened, columns are what the model said.
def confusion_matrix_chart(matrix: list[list[int]]) -> Figure:
    if not matrix:
        return _message("Confusion matrix", "model not trained in this run")
    fig, ax = plt.subplots(figsize=(5, 4.5))
    # imshow colours each cell by its count: darker = more customers.
    ax.imshow(matrix, cmap="Blues")
    # Write the count in the middle of each cell; white text on the darkest cells so it stays readable.
    biggest = max(max(row) for row in matrix)
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            colour = "white" if count > biggest / 2 else "black"
            ax.text(j, i, str(count), ha="center", va="center", fontsize=14, color=colour)
    ax.set_xticks([0, 1], labels=["Stay", "Leave"])
    ax.set_yticks([0, 1], labels=["Stay", "Leave"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    return fig


# Build every chart for one run and return them as {file name: figure}.
def all_charts(df: pd.DataFrame, cfg: PipelineConfig, eda: EdaResult) -> dict[str, Figure]:
    # {**a, **b} merges two dicts into one (like {...a, ...b} in JavaScript).
    figures = {**univariate_charts(df, cfg), **bivariate_charts(df, cfg)}
    figures["correlation_heatmap"] = correlation_heatmap(numeric_correlations(df, cfg))
    figures["feature_importance"] = importance_chart(eda.feature_importance)
    return figures
