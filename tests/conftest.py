"""Shared fixtures: a tiny synthetic dataset and a config that describes it.

Tests never read the real dataset, the network or Prefect Cloud.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churnops.config import PipelineConfig, parse_config

SECRET_VARIABLES = ("PREFECT_API_KEY", "PREFECT_ACCOUNT_ID", "PREFECT_WORKSPACE_ID")


@pytest.fixture(autouse=True)
def _no_real_secrets(monkeypatch):
    """Whatever is in the developer's shell must not leak into a test."""
    for variable in SECRET_VARIABLES:
        monkeypatch.delenv(variable, raising=False)


def make_config_dict() -> dict:
    return {
        "dataset": {
            "name": "tiny",
            "url": "https://example.invalid/tiny.csv",
            "filename": "tiny.csv",
            "id_column": "id",
            "target": "left",
            "positive_label": "Yes",
            "min_rows": 50,
            "numeric": ["months", "bill", "total"],
            "categorical": ["plan", "paperless"],
        },
        "batch": {"mode": "full", "base_rows": 100, "step_rows": 50},
        "preprocess": {"impute": "median", "normalise": "minmax"},
        "eda": {
            "top_k_features": 5,
            "importance": "random_forest",
            "random_state": 0,
            "bins": {"months": {"edges": [0, 12, 36, 72], "labels": ["new", "mid", "long"]}},
        },
        "schedule": {"interval_seconds": 120},
    }


@pytest.fixture
def config_dict() -> dict:
    return make_config_dict()


@pytest.fixture
def cfg(tmp_path) -> PipelineConfig:
    return parse_config(make_config_dict(), root=tmp_path)


def make_tiny_df(rows: int = 300, seed: int = 0) -> pd.DataFrame:
    """Synthetic churn-like data. `plan == "monthly"` strongly drives the target."""
    rng = np.random.default_rng(seed)
    months = rng.integers(1, 72, size=rows)
    bill = rng.uniform(20, 110, size=rows).round(2)
    plan = rng.choice(["monthly", "yearly", "two-year"], size=rows, p=[0.5, 0.3, 0.2])
    paperless = rng.choice(["Yes", "No"], size=rows)
    leave_probability = np.where(plan == "monthly", 0.7, 0.08)
    left = np.where(rng.uniform(size=rows) < leave_probability, "Yes", "No")
    frame = pd.DataFrame(
        {
            "id": [f"c{i:04d}" for i in range(rows)],
            "months": months,
            "bill": bill,
            "total": (months * bill).round(2),
            "plan": plan,
            "paperless": paperless,
            "left": left,
        }
    )
    # two planted missing values in a numeric column (Review Focus 1)
    frame.loc[[3, 7], "total"] = np.nan
    return frame


@pytest.fixture
def tiny_df() -> pd.DataFrame:
    return make_tiny_df()
