"""Pre-processing (assignment step 1.3): describe the data, then clean and scale it.

Order of the cleaning steps in `run_preprocess`:
    duplicates -> impute missing numbers -> cap outliers -> normalise
Imputation comes before outlier capping so the fences are computed on complete columns.

Every function returns a new DataFrame; the one passed in is never changed.
"""

# ---------------------------------------------------------------
# IN PLAIN WORDS
# What this file does: takes the raw customer table, measures it (counts, averages, gaps),
#   then cleans it: removes repeated rows, fills empty numbers, tames extreme values,
#   and rescales numbers to a common 0..1 range so the model can compare them fairly.
# Where it fits: pipeline step "preprocess" = assignment step 1.3. The flow calls
#   run_preprocess() right after the CSV is loaded; its output feeds eda.py and train.py.
# Words to know:
#   DataFrame = a table in memory (like a SQL result set) from the pandas library
#   impute = fill a missing value with a sensible guess
#   mean = the average; median = the middle value, so one huge bill does not drag it
#   quartile = cut points that split sorted values into 4 equal groups (Q1 = 25%, Q3 = 75%)
#   IQR = Q3 - Q1, the width of the "normal middle half" of the values
#   outlier = a value far away from the rest; fence = the limit beyond which we call it one
#   clip / cap = replace a too-big value with the fence value (row is kept)
#   min-max scaling = (value - min) / (max - min), squeezes every number into 0..1
#   z-score = (value - mean) / std, "how many standard deviations from average"
#   std (standard deviation) = how spread out the values are around the average
# ---------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from churnops.config import PipelineConfig
from churnops.runs import to_jsonable


# Small read-only record types (think TypeScript interfaces) for the report of each step.
# frozen=True makes them immutable, like a const object.
# How many cells in one column are empty, as a count and a percentage.
@dataclass(frozen=True)
class MissingInfo:
    count: int
    percent: float


# How many repeated rows were removed, split into two kinds of duplicate.
@dataclass(frozen=True)
class DuplicateInfo:
    exact_rows: int  # rows identical in every column
    repeated_ids: int  # same id, different values (first one kept)


# The fences used for one column and how many values were pulled back inside them.
@dataclass(frozen=True)
class OutlierInfo:
    lower: float
    upper: float
    capped: int  # how many values were clipped to a fence


# The two numbers needed to rescale a column; saved so /predict can rescale new data the same way.
@dataclass(frozen=True)
class ScaleParams:
    """scaled = (value - center) / scale, or 0.0 when scale is 0 (constant column)."""

    method: str
    center: float
    scale: float

    # Rescale a column using the saved center and scale.
    def apply(self, values: pd.Series) -> pd.Series:
        # Every value is the same (max == min): avoid dividing by zero, just return all zeros.
        if self.scale == 0:
            return pd.Series(0.0, index=values.index)
        # A pandas Series does the math on every row at once (no loop needed).
        return (values.astype("float64") - self.center) / self.scale


# The full report of the preprocess step: before/after numbers, fill values, fences, scaling.
# It ends up as JSON in the run's artifacts.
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

    # Turn the whole result into plain dicts/lists/numbers that json.dumps can save.
    def to_dict(self) -> dict:
        return to_jsonable(self.__dict__)


# ---------------------------------------------------------------- describe


# Describe the table: for number columns the count, average, spread and quartiles;
# for category columns how many distinct values and which one is most common.
def summary_statistics(df: pd.DataFrame, cfg: PipelineConfig) -> dict:
    numeric = {}
    for column in cfg.dataset.numeric:
        values = df[column]
        # quantile(0.25/0.5/0.75) = Q1, median, Q3. If the column is all empty, use NaN placeholders.
        quartiles = values.quantile([0.25, 0.5, 0.75]) if values.notna().any() else pd.Series([np.nan] * 3)
        numeric[column] = {
            # notna() is True for filled cells; summing True/False counts the filled ones.
            "count": int(values.notna().sum()),
            "mean": values.mean(),
            "std": values.std(),
            "min": values.min(),
            # iloc[i] = "the i-th item by position", like array[i].
            "25%": quartiles.iloc[0],
            "50%": quartiles.iloc[1],
            "75%": quartiles.iloc[2],
            "max": values.max(),
        }
    categorical = {}
    # Categories plus the target column (Churn Yes/No) are described the same way.
    for column in [*cfg.dataset.categorical, cfg.dataset.target]:
        # value_counts() = how many rows have each value, most common first (a GROUP BY + COUNT).
        counts = df[column].value_counts()
        categorical[column] = {
            "count": int(df[column].notna().sum()),
            "unique": int(counts.size),
            "top": str(counts.index[0]) if counts.size else None,
            "freq": int(counts.iloc[0]) if counts.size else 0,
        }
    return to_jsonable({"numeric": numeric, "categorical": categorical})


# Record the type pandas guessed for each column (e.g. int64, float64, object = text).
def data_types(df: pd.DataFrame) -> dict[str, str]:
    return {column: str(dtype) for column, dtype in df.dtypes.items()}


# Count the empty cells in every column, also as a percentage of all rows.
def missing_values(df: pd.DataFrame) -> dict[str, MissingInfo]:
    rows = len(df)
    return {
        # Guard against an empty table so we never divide by zero.
        column: MissingInfo(count=int(n), percent=float(n / rows * 100) if rows else 0.0)
        # isna() marks empty cells True; .sum() counts them per column.
        for column, n in df.isna().sum().items()
    }


# ---------------------------------------------------------------- clean


# Remove repeated rows: first rows that are fully identical, then rows that reuse a customer id.
# One customer should count once, or the model would "see" them twice.
def drop_duplicates(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, DuplicateInfo]:
    # duplicated() is True for every row that is a copy of an earlier row.
    exact = df.duplicated()
    # ~ means NOT, so this keeps only the rows that are not copies.
    out = df.loc[~exact]
    repeated = 0
    id_column = cfg.dataset.id_column
    if id_column and id_column in out.columns:
        # Same customerID seen before (even if other fields differ): keep the first, drop the rest.
        same_id = out[id_column].duplicated()
        repeated = int(same_id.sum())
        out = out.loc[~same_id]
    # .copy() hands back an independent table, so later edits never touch the caller's data.
    return out.copy(), DuplicateInfo(exact_rows=int(exact.sum()), repeated_ids=repeated)


# Fill empty number cells with the column's median (or mean, per config) and remember the fill value.
# The fill values are saved so a new customer sent to /predict gets the same treatment.
def impute_numeric(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, dict[str, float]]:
    out = df.copy()
    fills: dict[str, float] = {}
    for column in cfg.dataset.numeric:
        # float64 = a decimal number type; empty cells are stored as NaN ("not a number").
        values = out[column].astype("float64")
        if values.notna().any():
            # Median is the default: the middle value, so a few giant bills do not drag it up.
            fill = values.median() if cfg.preprocess.impute == "median" else values.mean()
        else:
            fill = 0.0  # nothing to learn from; keeps the column usable
        fills[column] = float(fill)
        # fillna() replaces every empty cell with the fill value.
        out[column] = values.fillna(fill)
    return out, fills


# Pull extreme values back to a fence instead of deleting the row (like a speed limiter, not a ban).
def cap_outliers(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, dict[str, OutlierInfo]]:
    """Clip values outside [Q1 - k*IQR, Q3 + k*IQR] to the fence (k = iqr_factor).

    Clipping keeps the row (a customer with a huge bill is still a customer). A column whose
    IQR is 0 is left alone, otherwise every value that differs from the middle would be clipped.
    """
    out = df.copy()
    # Config can switch outlier handling off entirely.
    if cfg.preprocess.outliers == "none":
        return out, {}
    # k = 1.5 by default, the usual "box plot whisker" rule.
    k = cfg.preprocess.iqr_factor
    info: dict[str, OutlierInfo] = {}
    for column in cfg.dataset.numeric:
        values = out[column].astype("float64")
        if values.notna().sum() == 0:
            continue
        # Q1 = value 25% of the way up the sorted list, Q3 = 75% of the way up.
        q1, q3 = values.quantile([0.25, 0.75])
        # IQR = width of the middle half; fences sit 1.5 IQRs below Q1 and above Q3.
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr
        if iqr == 0:
            info[column] = OutlierInfo(lower=float(lower), upper=float(upper), capped=0)
            continue
        # | means OR on every row: True where the value is below the low fence or above the high one.
        outside = (values < lower) | (values > upper)
        # clip() replaces anything below lower with lower and above upper with upper.
        out[column] = values.clip(lower=lower, upper=upper)
        info[column] = OutlierInfo(lower=float(lower), upper=float(upper), capped=int(outside.sum()))
    return out, info


# Rescale each number column so big-unit columns (TotalCharges in thousands) do not
# outweigh small ones (tenure in months). Min-max gives 0..1; z-score centres on 0.
def normalise(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, dict[str, ScaleParams]]:
    out = df.copy()
    params: dict[str, ScaleParams] = {}
    for column in cfg.dataset.numeric:
        values = out[column].astype("float64")
        if cfg.preprocess.normalise == "minmax":
            # Min-max: subtract the smallest value, divide by the range -> smallest = 0, largest = 1.
            center, scale = values.min(), values.max() - values.min()
        else:
            # Z-score: subtract the average, divide by the spread. ddof=0 = plain population std.
            center, scale = values.mean(), values.std(ddof=0)
        # An empty column gives NaN; treat it like a constant column (scale 0 -> all zeros).
        if not np.isfinite(scale):
            scale = 0.0
        param = ScaleParams(method=cfg.preprocess.normalise, center=float(center), scale=float(scale))
        out[column] = param.apply(values)
        params[column] = param
    return out, params


# ---------------------------------------------------------------- the whole step


# Run the whole step in order and return two tables plus a report:
# "clean" keeps real units (good for charts), "scaled" is what the model trains on.
def run_preprocess(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, pd.DataFrame, PreprocessResult]:
    """Returns (clean, scaled, result).

    clean  = deduplicated, imputed, outliers capped, original units -> for EDA and charts
    scaled = clean + numeric columns normalised                      -> for the model
    """
    # Take the "before" snapshot first, so the report can show what cleaning changed.
    summary_before = summary_statistics(df, cfg)
    missing_before = missing_values(df)

    # Each step takes the previous step's output, like a chain of middleware.
    deduped, duplicates = drop_duplicates(df, cfg)
    filled, fills = impute_numeric(deduped, cfg)
    clean, outliers = cap_outliers(filled, cfg)
    scaled, scale_params = normalise(clean, cfg)

    # Bundle everything learned along the way into one report object.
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
