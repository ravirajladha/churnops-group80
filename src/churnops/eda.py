"""Exploratory data analysis (assignment step 1.4): the numbers behind the charts.

Works on the `clean` frame from `run_preprocess` (missing values filled, original units).
Every function is safe on a tiny batch: an absent category, a constant column or a single
target class gives `None` / an empty list instead of an error.
"""

# ---------------------------------------------------------------
# IN PLAIN WORDS
# What this file does: asks the cleaned table "what is related to customers leaving?"
#   It computes how columns move together, the churn rate per group (e.g. per contract type),
#   turns text columns into 0/1 numbers, and ranks which columns matter most.
# Where it fits: pipeline step "eda" = assignment step 1.4. The flow calls run_eda() on the
#   clean table from preprocess.py; charts.py draws pictures of these numbers, and train.py
#   reuses encode_features() to build the model's input.
# Words to know:
#   EDA (exploratory data analysis) = poking at the data to find patterns before modelling
#   target = the column we want to predict (Churn: did the customer leave, Yes/No)
#   churn rate = share of customers in a group who left (0.27 = 27%)
#   correlation (Pearson) = -1..1, how much two number columns rise and fall together
#   point-biserial = the same correlation, but between a number column and a Yes/No column
#   Cramer's V = 0..1, how strongly two category columns are linked (0 = unrelated)
#   chi-square = a test score for "do these two category columns depend on each other?"
#   binning = grouping a number into bands, e.g. tenure 0-12 months -> "0-1 yr"
#   one-hot encoding = one text column becomes several 0/1 columns, one per value
#   feature = an input column the model learns from
#   feature importance = a score for how much each feature helps the prediction
#   random forest = many small decision trees voting together
#   mutual information = how much knowing one column reduces the guesswork about the target
# ---------------------------------------------------------------

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from churnops.config import PipelineConfig
from churnops.runs import to_jsonable


# One feature's name and its importance score (bigger = more useful for predicting churn).
@dataclass(frozen=True)
class FeatureScore:
    name: str
    score: float


# The full EDA report for one run; saved as JSON and used by the charts and the API.
@dataclass(frozen=True)
class EdaResult:
    rows: int
    target_rate: float | None  # share of rows with the positive label
    correlations: dict  # Pearson, numeric x numeric
    numeric_target_association: dict[str, float | None]  # point-biserial r against the target
    categorical_associations: dict[str, float | None]  # Cramer's V against the target
    churn_rate_by_category: dict[str, dict[str, float]]
    churn_rate_by_bin: dict[str, dict[str, float]]
    encoded_columns: int
    # default_factory=list gives each result its own new empty list (a shared [] default is a bug).
    feature_importance: list[FeatureScore] = field(default_factory=list)
    importance_method: str = "random_forest"

    # Convert to plain JSON-friendly dicts and lists.
    def to_dict(self) -> dict:
        return to_jsonable(self.__dict__)


# Turn the target text ("Yes"/"No") into 1/0, so averages become churn rates.
def _target01(df: pd.DataFrame, cfg: PipelineConfig) -> pd.Series:
    # Compare every row to "Yes" (True/False), then astype(int) makes True -> 1, False -> 0.
    return (df[cfg.dataset.target].astype(str) == cfg.dataset.positive_label).astype(int)


# Return the number, or None if it is NaN/infinity, so the JSON report never holds invalid numbers.
def _finite_or_none(value) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


# ---------------------------------------------------------------- associations


# Pearson correlation between every pair of number columns (a small square grid of -1..1 scores).
def numeric_correlations(df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    # Silence the warning numpy prints when a column never changes (its correlation is undefined).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # constant column -> NaN, reported as None
        # .corr() builds the whole grid in one call; e.g. tenure vs TotalCharges is strongly positive.
        return df[cfg.dataset.numeric].astype("float64").corr(method="pearson")


# Measure how strongly two category columns are linked, e.g. Contract and Churn.
def cramers_v(x: pd.Series, y: pd.Series) -> float | None:
    """Strength of association between two categorical columns, 0 (none) to 1 (identical)."""
    # crosstab = a count table: rows = values of x, columns = values of y (like a pivot table).
    table = pd.crosstab(x, y)
    # Need at least 2 values on each side, otherwise there is nothing to compare.
    if min(table.shape) < 2:
        return None
    # Chi-square: how far the real counts are from what we would see if x and y were unrelated.
    # correction=False skips a small-table adjustment so the score matches the textbook formula.
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    # Cramer's V formula: scale chi-square by the row count and table size to get 0..1.
    v = math.sqrt(chi2 / (n * (min(table.shape) - 1)))
    # Rounding can push it a hair over 1; cap it.
    return min(v, 1.0)


# Cramer's V of every category column against Churn: which categories are linked to leaving.
def categorical_associations(df: pd.DataFrame, cfg: PipelineConfig) -> dict[str, float | None]:
    target = df[cfg.dataset.target]
    return {column: cramers_v(df[column], target) for column in cfg.dataset.categorical}


# For each number column, does a higher value go with more churn (positive) or less (negative)?
def numeric_target_association(df: pd.DataFrame, cfg: PipelineConfig) -> dict[str, float | None]:
    """Point-biserial correlation of each numeric column with the 0/1 target (-1 to 1)."""
    y = _target01(df, cfg)
    scores: dict[str, float | None] = {}
    for column in cfg.dataset.numeric:
        x = df[column].astype("float64")
        # nunique() = number of distinct values; with only one value a correlation is meaningless.
        if y.nunique() < 2 or x.nunique() < 2:
            scores[column] = None
            continue
        # pointbiserialr returns (correlation, p-value); [0] keeps just the correlation.
        scores[column] = _finite_or_none(stats.pointbiserialr(y, x)[0])
    return scores


# Churn rate for each value of one column, e.g. {"Month-to-month": 0.43, "Two year": 0.03}.
def churn_rate_by(df: pd.DataFrame, column: str, cfg: PipelineConfig) -> dict[str, float]:
    y = _target01(df, cfg)
    # groupby + mean of a 0/1 column = share of 1s in each group = churn rate (SQL: GROUP BY, AVG).
    # observed=False keeps empty bins too; their NaN rate is dropped below.
    rates = y.groupby(df[column].astype(str), observed=False).mean()
    return {str(k): float(v) for k, v in rates.items() if pd.notna(v)}


# ---------------------------------------------------------------- binning and encoding


# Add band columns such as tenure_bin ("0-1 yr", "1-2 yr", ...) using the edges in pipeline.yaml.
# Bands make patterns easy to read: "new customers leave far more often".
def bin_features(df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """Add `<column>_bin` for each configured bin spec. Values outside the edges go to the end bins."""
    out = df.copy()
    for column, spec in cfg.eda.bins.items():
        edges = list(spec.edges)
        # Clip first so a value past the last edge lands in the last band instead of nowhere.
        values = out[column].astype("float64").clip(lower=edges[0], upper=edges[-1])
        # pd.cut sorts each value into the band between two edges; include_lowest keeps the 0 itself.
        out[f"{column}_bin"] = pd.cut(values, bins=edges, labels=spec.labels, include_lowest=True)
    return out


# Models only understand numbers, so turn every text column into 0/1 columns (one-hot encoding).
# Example: Contract -> Contract_Month-to-month, Contract_One year, Contract_Two year.
def encode_features(df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """All-numeric frame for modelling: numeric columns as they are, a binary category as one 0/1
    column (`<col>_<second value>`), a multi-valued category one-hot, target 0/1. No id column."""
    # Start with the number columns unchanged; more pieces are added and glued together at the end.
    parts = [df[cfg.dataset.numeric].astype("float64")]
    for column in cfg.dataset.categorical:
        # Make everything text, but keep empty cells empty (where() puts NaN back where it was).
        values = df[column].astype("str").where(df[column].notna())
        # A Yes/No column needs only one 0/1 column (the other is implied), so drop the first.
        binary = values.nunique(dropna=True) == 2
        # get_dummies = pandas' one-hot encoder: one new 0/1 column per distinct value.
        dummies = pd.get_dummies(values, prefix=column, prefix_sep="_", drop_first=binary, dtype="int64")
        parts.append(dummies)
    parts.append(_target01(df, cfg).rename(cfg.dataset.target))
    # concat(axis=1) glues the pieces side by side (adds columns), row by row.
    return pd.concat(parts, axis=1)


# Rank the input columns by how much they help predict churn and keep the top k (10 by default).
def feature_importance(encoded: pd.DataFrame, cfg: PipelineConfig) -> list[FeatureScore]:
    target = cfg.dataset.target
    # Usual naming: X = the inputs (all columns but the target), y = the answer to predict.
    y = encoded[target]
    X = encoded.drop(columns=[target])
    # A batch where nobody (or everybody) churned has nothing to learn from.
    if y.nunique() < 2 or X.empty:
        return []
    if cfg.eda.importance == "random_forest":
        # Imported here, not at the top, so the module loads fast when this branch is not used.
        from sklearn.ensemble import RandomForestClassifier

        # 200 trees; random_state fixes the dice so every run gives the same answer; n_jobs=-1 = all CPUs.
        model = RandomForestClassifier(n_estimators=200, random_state=cfg.eda.random_state, n_jobs=-1)
        # fit = train: the trees learn which splits separate leavers from stayers.
        model.fit(X, y)
        # How much each column helped the trees split the data; the scores add up to 1.
        raw = model.feature_importances_
    else:
        from sklearn.feature_selection import mutual_info_classif

        # Tell the scorer which columns are 0/1 flags (discrete) and which are real numbers.
        discrete = [not pd.api.types.is_float_dtype(X[c]) for c in X.columns]
        raw = mutual_info_classif(X, y, discrete_features=discrete, random_state=cfg.eda.random_state)
    # Pair each column name with its score and sort, biggest first.
    ranked = sorted(zip(X.columns, raw), key=lambda pair: pair[1], reverse=True)
    return [FeatureScore(name=str(n), score=float(s)) for n, s in ranked[: cfg.eda.top_k_features]]


# ---------------------------------------------------------------- the whole step


# Run every EDA calculation on the clean table and collect the answers in one report.
def run_eda(df: pd.DataFrame, cfg: PipelineConfig) -> EdaResult:
    y = _target01(df, cfg)
    binned = bin_features(df, cfg)
    encoded = encode_features(df, cfg)
    return EdaResult(
        rows=len(df),
        # Average of the 0/1 target = overall churn rate (about 0.27 on the full Telco file).
        target_rate=float(y.mean()) if len(y) else None,
        correlations=numeric_correlations(df, cfg).to_dict(),
        numeric_target_association=numeric_target_association(df, cfg),
        categorical_associations=categorical_associations(df, cfg),
        churn_rate_by_category={c: churn_rate_by(df, c, cfg) for c in cfg.dataset.categorical},
        churn_rate_by_bin={f"{c}_bin": churn_rate_by(binned, f"{c}_bin", cfg) for c in cfg.eda.bins},
        # shape[1] = number of columns; minus 1 because the target is not an input.
        encoded_columns=encoded.shape[1] - 1,
        feature_importance=feature_importance(encoded, cfg),
        importance_method=cfg.eda.importance,
    )
