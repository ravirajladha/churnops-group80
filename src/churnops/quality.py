"""Data quality gates (monitoring): may this batch go on to pre-processing?

Gates follow the course's list: schema, completeness, validity, uniqueness.
A missing configured column breaks the data contract and stops the run (fail fast).
Everything else is recorded as a failed check, so the run still completes and the problem
shows up on the dashboard instead of hiding behind a crash.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from churnops.config import PipelineConfig

MAX_MISSING_PCT = 50.0  # a column more than half empty is not usable
MIN_MINORITY_PCT = 5.0  # below this, the target is too imbalanced to learn from


class DataContractError(ValueError):
    """The data does not have the columns the config promises. Retrying will not fix it."""


@dataclass(frozen=True)
class Check:
    name: str
    gate: str  # schema | completeness | validity | uniqueness
    passed: bool
    detail: str

    def to_dict(self) -> dict:
        return {"name": self.name, "gate": self.gate, "passed": self.passed, "detail": self.detail}


@dataclass(frozen=True)
class QualityReport:
    rows: int
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def failed(self) -> list[Check]:
        return [check for check in self.checks if not check.passed]

    def to_dict(self) -> dict:
        return {"rows": self.rows, "passed": self.passed, "checks": [c.to_dict() for c in self.checks]}


def _schema(df: pd.DataFrame, cfg: PipelineConfig) -> Check:
    missing = [column for column in cfg.dataset.required_columns if column not in df.columns]
    if missing:
        raise DataContractError(f"configured column(s) missing from the data: {', '.join(missing)}")
    return Check("schema", "schema", True, f"all {len(cfg.dataset.required_columns)} configured columns present")


def _row_count(df: pd.DataFrame, cfg: PipelineConfig) -> Check:
    rows, needed = len(df), cfg.dataset.min_rows
    if rows >= needed:
        return Check("row_count", "completeness", True, f"{rows} rows (minimum {needed})")
    if cfg.batch.mode == "growing":
        return Check("row_count", "completeness", True, f"{rows} rows; minimum {needed} not enforced for a growing batch")
    return Check("row_count", "completeness", False, f"only {rows} rows, minimum is {needed}")


def _missing_values(df: pd.DataFrame, cfg: PipelineConfig) -> Check:
    columns = cfg.dataset.required_columns
    pct = (df[columns].isna().mean() * 100) if len(df) else pd.Series(0.0, index=columns)
    with_gaps = {column: (int(df[column].isna().sum()), float(pct[column])) for column in columns if pct[column] > 0}
    too_empty = [column for column, (_, share) in with_gaps.items() if share > MAX_MISSING_PCT]
    if not with_gaps:
        detail = "no missing values"
    else:
        detail = "; ".join(f"{column}: {count} ({share:.1f}%)" for column, (count, share) in with_gaps.items())
    if too_empty:
        return Check("missing_values", "completeness", False, f"over {MAX_MISSING_PCT:.0f}% missing in {', '.join(too_empty)}; {detail}")
    return Check("missing_values", "completeness", True, detail)


def _target_values(df: pd.DataFrame, cfg: PipelineConfig) -> Check:
    target = df[cfg.dataset.target]
    if target.isna().any():
        return Check("target_values", "validity", False, f"{int(target.isna().sum())} rows have no target value")
    values = sorted(str(v) for v in target.unique())
    if len(values) > 2:
        return Check("target_values", "validity", False, f"target must have 2 values, found {len(values)}: {', '.join(values[:5])}")
    if values and cfg.dataset.positive_label not in values and len(values) == 2:
        return Check("target_values", "validity", False, f"positive label '{cfg.dataset.positive_label}' not among {values}")
    return Check("target_values", "validity", True, f"values: {', '.join(values) or 'none'}")


def _target_balance(df: pd.DataFrame, cfg: PipelineConfig) -> Check:
    target = df[cfg.dataset.target].dropna()
    if target.empty:
        return Check("target_balance", "validity", False, "no target values")
    positive_pct = float((target.astype(str) == cfg.dataset.positive_label).mean() * 100)
    minority = min(positive_pct, 100 - positive_pct)
    detail = f"{cfg.dataset.positive_label}: {positive_pct:.1f}%"
    if minority < MIN_MINORITY_PCT:
        return Check("target_balance", "validity", False, f"{detail}; minority class under {MIN_MINORITY_PCT:.0f}%")
    return Check("target_balance", "validity", True, detail)


def _duplicate_ids(df: pd.DataFrame, cfg: PipelineConfig) -> Check:
    id_column = cfg.dataset.id_column
    if not id_column:
        repeats = int(df.duplicated().sum())
        return Check("duplicate_rows", "uniqueness", repeats == 0, f"{repeats} exact duplicate rows")
    repeats = int(df[id_column].duplicated().sum())
    return Check("duplicate_ids", "uniqueness", repeats == 0, f"{repeats} repeated {id_column} values")


def check_quality(df: pd.DataFrame, cfg: PipelineConfig) -> QualityReport:
    checks = [_schema(df, cfg)]  # raises on a broken contract
    checks += [
        _row_count(df, cfg),
        _missing_values(df, cfg),
        _target_values(df, cfg),
        _target_balance(df, cfg),
        _duplicate_ids(df, cfg),
    ]
    return QualityReport(rows=len(df), checks=checks)
