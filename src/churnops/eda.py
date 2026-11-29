"""Exploratory data analysis (assignment step 1.4): the numbers behind the charts.

Works on the `clean` frame from `run_preprocess` (missing values filled, original units).
Every function is safe on a tiny batch: an absent category, a constant column or a single
target class gives `None` / an empty list instead of an error.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from churnops.config import PipelineConfig
from churnops.runs import to_jsonable


@dataclass(frozen=True)
class FeatureScore:
    name: str
    score: float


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
    feature_importance: list[FeatureScore] = field(default_factory=list)
    importance_method: str = "random_forest"

    def to_dict(self) -> dict:
        return to_jsonable(self.__dict__)


def _target01(df: pd.DataFrame, cfg: PipelineConfig) -> pd.Series:
    return (df[cfg.dataset.target].astype(str) == cfg.dataset.positive_label).astype(int)


def _finite_or_none(value) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


# ---------------------------------------------------------------- associations


def numeric_correlations(df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # constant column -> NaN, reported as None
        return df[cfg.dataset.numeric].astype("float64").corr(method="pearson")


def cramers_v(x: pd.Series, y: pd.Series) -> float | None:
    """Strength of association between two categorical columns, 0 (none) to 1 (identical)."""
    table = pd.crosstab(x, y)
    if min(table.shape) < 2:
        return None
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    v = math.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return min(v, 1.0)


def categorical_associations(df: pd.DataFrame, cfg: PipelineConfig) -> dict[str, float | None]:
    target = df[cfg.dataset.target]
    return {column: cramers_v(df[column], target) for column in cfg.dataset.categorical}


def numeric_target_association(df: pd.DataFrame, cfg: PipelineConfig) -> dict[str, float | None]:
    """Point-biserial correlation of each numeric column with the 0/1 target (-1 to 1)."""
    y = _target01(df, cfg)
    scores: dict[str, float | None] = {}
    for column in cfg.dataset.numeric:
        x = df[column].astype("float64")
        if y.nunique() < 2 or x.nunique() < 2:
            scores[column] = None
            continue
        scores[column] = _finite_or_none(stats.pointbiserialr(y, x)[0])
    return scores


def churn_rate_by(df: pd.DataFrame, column: str, cfg: PipelineConfig) -> dict[str, float]:
    y = _target01(df, cfg)
    rates = y.groupby(df[column].astype(str), observed=False).mean()
    return {str(k): float(v) for k, v in rates.items() if pd.notna(v)}


# ---------------------------------------------------------------- binning and encoding


def bin_features(df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """Add `<column>_bin` for each configured bin spec. Values outside the edges go to the end bins."""
    out = df.copy()
    for column, spec in cfg.eda.bins.items():
        edges = list(spec.edges)
        values = out[column].astype("float64").clip(lower=edges[0], upper=edges[-1])
        out[f"{column}_bin"] = pd.cut(values, bins=edges, labels=spec.labels, include_lowest=True)
    return out


def encode_features(df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """All-numeric frame for modelling: numeric columns as they are, a binary category as one 0/1
    column (`<col>_<second value>`), a multi-valued category one-hot, target 0/1. No id column."""
    parts = [df[cfg.dataset.numeric].astype("float64")]
    for column in cfg.dataset.categorical:
        values = df[column].astype("str").where(df[column].notna())
        binary = values.nunique(dropna=True) == 2
        dummies = pd.get_dummies(values, prefix=column, prefix_sep="_", drop_first=binary, dtype="int64")
        parts.append(dummies)
    parts.append(_target01(df, cfg).rename(cfg.dataset.target))
    return pd.concat(parts, axis=1)


def feature_importance(encoded: pd.DataFrame, cfg: PipelineConfig) -> list[FeatureScore]:
    target = cfg.dataset.target
    y = encoded[target]
    X = encoded.drop(columns=[target])
    if y.nunique() < 2 or X.empty:
        return []
    if cfg.eda.importance == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(n_estimators=200, random_state=cfg.eda.random_state, n_jobs=-1)
        model.fit(X, y)
        raw = model.feature_importances_
    else:
        from sklearn.feature_selection import mutual_info_classif

        discrete = [not pd.api.types.is_float_dtype(X[c]) for c in X.columns]
        raw = mutual_info_classif(X, y, discrete_features=discrete, random_state=cfg.eda.random_state)
    ranked = sorted(zip(X.columns, raw), key=lambda pair: pair[1], reverse=True)
    return [FeatureScore(name=str(n), score=float(s)) for n, s in ranked[: cfg.eda.top_k_features]]


# ---------------------------------------------------------------- the whole step


def run_eda(df: pd.DataFrame, cfg: PipelineConfig) -> EdaResult:
    y = _target01(df, cfg)
    binned = bin_features(df, cfg)
    encoded = encode_features(df, cfg)
    return EdaResult(
        rows=len(df),
        target_rate=float(y.mean()) if len(y) else None,
        correlations=numeric_correlations(df, cfg).to_dict(),
        numeric_target_association=numeric_target_association(df, cfg),
        categorical_associations=categorical_associations(df, cfg),
        churn_rate_by_category={c: churn_rate_by(df, c, cfg) for c in cfg.dataset.categorical},
        churn_rate_by_bin={f"{c}_bin": churn_rate_by(binned, f"{c}_bin", cfg) for c in cfg.eda.bins},
        encoded_columns=encoded.shape[1] - 1,
        feature_importance=feature_importance(encoded, cfg),
        importance_method=cfg.eda.importance,
    )
