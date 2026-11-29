"""Pre-processing (assignment step 1.3): describe the data, then clean and scale it.

Order of the cleaning steps in `run_preprocess`:
    duplicates -> impute missing numbers -> cap outliers -> normalise
Imputation comes before outlier capping so the fences are computed on complete columns.

Every function returns a new DataFrame; the one passed in is never changed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from churnops.config import PipelineConfig
from churnops.runs import to_jsonable


@dataclass(frozen=True)
class MissingInfo:
    count: int
    percent: float


@dataclass(frozen=True)
class DuplicateInfo:
    exact_rows: int  # rows identical in every column
    repeated_ids: int  # same id, different values (first one kept)


@dataclass(frozen=True)
class OutlierInfo:
    lower: float
    upper: float
    capped: int  # how many values were clipped to a fence


@dataclass(frozen=True)
class ScaleParams:
    """scaled = (value - center) / scale, or 0.0 when scale is 0 (constant column)."""

    method: str
    center: float
    scale: float

    def apply(self, values: pd.Series) -> pd.Series:
        if self.scale == 0:
            return pd.Series(0.0, index=values.index)
        return (values.astype("float64") - self.center) / self.scale


@dataclass(frozen=True)
class PreprocessResult:
    rows_in: int
    rows_out: int
    duplicates: DuplicateInfo
    data_types: dict[str, str]
    summary_before: dict
    summary_after: dict
    missing_before: dict[str, MissingInfo]
    missing_after: dict[str, MissingInfo]
    fill_values: dict[str, float]
    outliers: dict[str, OutlierInfo]
    scale_params: dict[str, ScaleParams]

    def to_dict(self) -> dict:
        return to_jsonable(self.__dict__)


# ---------------------------------------------------------------- describe


def summary_statistics(df: pd.DataFrame, cfg: PipelineConfig) -> dict:
    numeric = {}
    for column in cfg.dataset.numeric:
        values = df[column]
        quartiles = values.quantile([0.25, 0.5, 0.75]) if values.notna().any() else pd.Series([np.nan] * 3)
        numeric[column] = {
            "count": int(values.notna().sum()),
            "mean": values.mean(),
            "std": values.std(),
            "min": values.min(),
            "25%": quartiles.iloc[0],
            "50%": quartiles.iloc[1],
            "75%": quartiles.iloc[2],
            "max": values.max(),
        }
    categorical = {}
    for column in [*cfg.dataset.categorical, cfg.dataset.target]:
        counts = df[column].value_counts()
        categorical[column] = {
            "count": int(df[column].notna().sum()),
            "unique": int(counts.size),
            "top": str(counts.index[0]) if counts.size else None,
            "freq": int(counts.iloc[0]) if counts.size else 0,
        }
    return to_jsonable({"numeric": numeric, "categorical": categorical})


def data_types(df: pd.DataFrame) -> dict[str, str]:
    return {column: str(dtype) for column, dtype in df.dtypes.items()}


def missing_values(df: pd.DataFrame) -> dict[str, MissingInfo]:
    rows = len(df)
    return {
        column: MissingInfo(count=int(n), percent=float(n / rows * 100) if rows else 0.0)
        for column, n in df.isna().sum().items()
    }


# ---------------------------------------------------------------- clean


def drop_duplicates(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, DuplicateInfo]:
    exact = df.duplicated()
    out = df.loc[~exact]
    repeated = 0
    id_column = cfg.dataset.id_column
    if id_column and id_column in out.columns:
        same_id = out[id_column].duplicated()
        repeated = int(same_id.sum())
        out = out.loc[~same_id]
    return out.copy(), DuplicateInfo(exact_rows=int(exact.sum()), repeated_ids=repeated)


def impute_numeric(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, dict[str, float]]:
    out = df.copy()
    fills: dict[str, float] = {}
    for column in cfg.dataset.numeric:
        values = out[column].astype("float64")
        if values.notna().any():
            fill = values.median() if cfg.preprocess.impute == "median" else values.mean()
        else:
            fill = 0.0  # nothing to learn from; keeps the column usable
        fills[column] = float(fill)
        out[column] = values.fillna(fill)
    return out, fills


def cap_outliers(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, dict[str, OutlierInfo]]:
    """Clip values outside [Q1 - k*IQR, Q3 + k*IQR] to the fence (k = iqr_factor).

    Clipping keeps the row (a customer with a huge bill is still a customer). A column whose
    IQR is 0 is left alone, otherwise every value that differs from the middle would be clipped.
    """
    out = df.copy()
    if cfg.preprocess.outliers == "none":
        return out, {}
    k = cfg.preprocess.iqr_factor
    info: dict[str, OutlierInfo] = {}
    for column in cfg.dataset.numeric:
        values = out[column].astype("float64")
        if values.notna().sum() == 0:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr
        if iqr == 0:
            info[column] = OutlierInfo(lower=float(lower), upper=float(upper), capped=0)
            continue
        outside = (values < lower) | (values > upper)
        out[column] = values.clip(lower=lower, upper=upper)
        info[column] = OutlierInfo(lower=float(lower), upper=float(upper), capped=int(outside.sum()))
    return out, info


def normalise(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, dict[str, ScaleParams]]:
    out = df.copy()
    params: dict[str, ScaleParams] = {}
    for column in cfg.dataset.numeric:
        values = out[column].astype("float64")
        if cfg.preprocess.normalise == "minmax":
            center, scale = values.min(), values.max() - values.min()
        else:
            center, scale = values.mean(), values.std(ddof=0)
        if not np.isfinite(scale):
            scale = 0.0
        param = ScaleParams(method=cfg.preprocess.normalise, center=float(center), scale=float(scale))
        out[column] = param.apply(values)
        params[column] = param
    return out, params


# ---------------------------------------------------------------- the whole step


def run_preprocess(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, pd.DataFrame, PreprocessResult]:
    """Returns (clean, scaled, result).

    clean  = deduplicated, imputed, outliers capped, original units -> for EDA and charts
    scaled = clean + numeric columns normalised                      -> for the model
    """
    summary_before = summary_statistics(df, cfg)
    missing_before = missing_values(df)

    deduped, duplicates = drop_duplicates(df, cfg)
    filled, fills = impute_numeric(deduped, cfg)
    clean, outliers = cap_outliers(filled, cfg)
    scaled, scale_params = normalise(clean, cfg)

    result = PreprocessResult(
        rows_in=len(df),
        rows_out=len(clean),
        duplicates=duplicates,
        data_types=data_types(df),
        summary_before=summary_before,
        summary_after=summary_statistics(clean, cfg),
        missing_before=missing_before,
        missing_after=missing_values(clean),
        fill_values=fills,
        outliers=outliers,
        scale_params=scale_params,
    )
    return clean, scaled, result
