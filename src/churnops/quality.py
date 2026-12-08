"""Data quality gates (monitoring): may this batch go on to pre-processing?

Gates follow the course's list: schema, completeness, validity, uniqueness.
A missing configured column breaks the data contract and stops the run (fail fast).
Everything else is recorded as a failed check, so the run still completes and the problem
shows up on the dashboard instead of hiding behind a crash.
"""

# ---------------------------------------------------------------
# IN PLAIN WORDS
# What this file does: runs a set of checks on the freshly loaded data (right columns?
#   enough rows? too many blanks? sensible Yes/No target? duplicates?) and returns a
#   pass/fail report, like a test suite for data instead of code.
# Where it fits: step 2 of the pipeline, right after ingest.py and before cleaning
#   (preprocess.py). Called by flow.py and pipeline.py; the report is saved per run.
# Words to know:
#   quality gate = a check the data must pass before moving on
#   schema = the expected list of columns
#   completeness = are values present (not blank)?
#   validity = do values make sense (target only Yes/No)?
#   uniqueness = no repeated customers / rows
#   data contract = the promise in pipeline.yaml about which columns exist
#   target = the column we predict (Churn); positive label = the value meaning "churned" (Yes)
#   minority class = the rarer answer; if it is too rare the model cannot learn it
# ---------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from churnops.config import PipelineConfig

MAX_MISSING_PCT = 50.0  # a column more than half empty is not usable
MIN_MINORITY_PCT = 5.0  # below this, the target is too imbalanced to learn from


# Raised (not just recorded) when columns are missing: the run must stop.
class DataContractError(ValueError):
    """The data does not have the columns the config promises. Retrying will not fix it."""


# The result of one check: its name, which gate it belongs to, pass/fail, and a readable note.
# @dataclass(frozen=True) = a simple record whose fields cannot change after creation.
@dataclass(frozen=True)
class Check:
    name: str
    gate: str  # schema | completeness | validity | uniqueness
    passed: bool
    detail: str

    # Plain dict version for saving as JSON.
    def to_dict(self) -> dict:
        return {"name": self.name, "gate": self.gate, "passed": self.passed, "detail": self.detail}


# All checks for one batch together, like a test-run summary.
@dataclass(frozen=True)
class QualityReport:
    rows: int
    # field(default_factory=list) = a fresh empty list per report if none is given.
    checks: list[Check] = field(default_factory=list)

    # True only if every single check passed (all() = "every item is true").
    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    # Just the checks that failed.
    @property
    def failed(self) -> list[Check]:
        return [check for check in self.checks if not check.passed]

    def to_dict(self) -> dict:
        return {"rows": self.rows, "passed": self.passed, "checks": [c.to_dict() for c in self.checks]}


# Schema gate: every column named in the config must exist, otherwise stop the whole run.
def _schema(df: pd.DataFrame, cfg: PipelineConfig) -> Check:
    # df.columns = the table's column names.
    missing = [column for column in cfg.dataset.required_columns if column not in df.columns]
    if missing:
        raise DataContractError(f"configured column(s) missing from the data: {', '.join(missing)}")
    # Check(...) with positional values: name, gate, passed, detail (in field order).
    return Check("schema", "schema", True, f"all {len(cfg.dataset.required_columns)} configured columns present")


# Completeness gate: does the batch have at least min_rows rows?
def _row_count(df: pd.DataFrame, cfg: PipelineConfig) -> Check:
    # Two assignments in one line: rows = len(df), needed = min_rows.
    rows, needed = len(df), cfg.dataset.min_rows
    if rows >= needed:
        return Check("row_count", "completeness", True, f"{rows} rows (minimum {needed})")
    # A growing batch starts small on purpose, so a low count is allowed there.
    if cfg.batch.mode == "growing":
        return Check("row_count", "completeness", True, f"{rows} rows; minimum {needed} not enforced for a growing batch")
    return Check("row_count", "completeness", False, f"only {rows} rows, minimum is {needed}")


# Completeness gate: how many blanks per column; fail if any column is more than half empty.
def _missing_values(df: pd.DataFrame, cfg: PipelineConfig) -> Check:
    columns = cfg.dataset.required_columns
    # isna() marks blanks as True; mean() of True/False = share of blanks; *100 = percent.
    # An empty table would divide by zero, so then every column gets 0%.
    pct = (df[columns].isna().mean() * 100) if len(df) else pd.Series(0.0, index=columns)
    # Dict of only the columns with gaps: {column: (blank count, blank percent)}.
    with_gaps = {column: (int(df[column].isna().sum()), float(pct[column])) for column in columns if pct[column] > 0}
    # "_" = a value we do not need (the count); keep columns whose share is over the limit.
    too_empty = [column for column, (_, share) in with_gaps.items() if share > MAX_MISSING_PCT]
    if not with_gaps:
        detail = "no missing values"
    else:
        # {share:.1f} = show the number with one decimal place, e.g. 0.2.
        detail = "; ".join(f"{column}: {count} ({share:.1f}%)" for column, (count, share) in with_gaps.items())
    if too_empty:
        return Check("missing_values", "completeness", False, f"over {MAX_MISSING_PCT:.0f}% missing in {', '.join(too_empty)}; {detail}")
    return Check("missing_values", "completeness", True, detail)


# Validity gate: the target must be filled in, have at most 2 values, and include the positive label.
def _target_values(df: pd.DataFrame, cfg: PipelineConfig) -> Check:
    target = df[cfg.dataset.target]
    if target.isna().any():
        return Check("target_values", "validity", False, f"{int(target.isna().sum())} rows have no target value")
    # unique() = the distinct values in the column, e.g. ["No", "Yes"].
    values = sorted(str(v) for v in target.unique())
    if len(values) > 2:
        # values[:5] = at most the first five, to keep the message short.
        return Check("target_values", "validity", False, f"target must have 2 values, found {len(values)}: {', '.join(values[:5])}")
    if values and cfg.dataset.positive_label not in values and len(values) == 2:
        return Check("target_values", "validity", False, f"positive label '{cfg.dataset.positive_label}' not among {values}")
    return Check("target_values", "validity", True, f"values: {', '.join(values) or 'none'}")


# Validity gate: the rarer answer (usually "churned") must be at least 5% of rows.
def _target_balance(df: pd.DataFrame, cfg: PipelineConfig) -> Check:
    # dropna() = leave out the blank cells.
    target = df[cfg.dataset.target].dropna()
    if target.empty:
        return Check("target_balance", "validity", False, "no target values")
    # Compare each value to "Yes" -> True/False; the mean of that is the share of Yes.
    positive_pct = float((target.astype(str) == cfg.dataset.positive_label).mean() * 100)
    minority = min(positive_pct, 100 - positive_pct)
    detail = f"{cfg.dataset.positive_label}: {positive_pct:.1f}%"
    if minority < MIN_MINORITY_PCT:
        return Check("target_balance", "validity", False, f"{detail}; minority class under {MIN_MINORITY_PCT:.0f}%")
    return Check("target_balance", "validity", True, detail)


# Uniqueness gate: no customer id twice (or, with no id column, no fully identical rows).
def _duplicate_ids(df: pd.DataFrame, cfg: PipelineConfig) -> Check:
    id_column = cfg.dataset.id_column
    if not id_column:
        # duplicated() marks each row that repeats an earlier one; sum() counts the Trues.
        repeats = int(df.duplicated().sum())
        return Check("duplicate_rows", "uniqueness", repeats == 0, f"{repeats} exact duplicate rows")
    repeats = int(df[id_column].duplicated().sum())
    return Check("duplicate_ids", "uniqueness", repeats == 0, f"{repeats} repeated {id_column} values")

# Validity gate: numeric columns must not contain negative values.
def _non_negative(df: pd.DataFrame, cfg: PipelineConfig) -> Check:
    negative_counts = []

    # Loop through all configured numeric columns.
    for column in cfg.dataset.numeric:

        # Count negative values in the current column.
        negatives = int((df[column] < 0).sum())

        # Record columns that contain negative values.
        if negatives > 0:
            negative_counts.append(f"{column}: {negatives} negative values")

    # If no negative values are found, the check passes.
    if not negative_counts:
        return Check("non_negative", "validity", True, "no negative values")

    # If negative values exist, the check fails.
    return Check("non_negative", "validity", False, "; ".join(negative_counts))


# Runs every check in order and bundles the results into one QualityReport.
def check_quality(df: pd.DataFrame, cfg: PipelineConfig) -> QualityReport:
    checks = [_schema(df, cfg)]  # raises on a broken contract
    # "+=" on a list appends all items of the other list.
    checks += [
        _row_count(df, cfg),
        _missing_values(df, cfg),
        _target_values(df, cfg),
        _target_balance(df, cfg),
        _duplicate_ids(df, cfg),
        _non_negative(df, cfg),
    ]
    return QualityReport(rows=len(df), checks=checks)
