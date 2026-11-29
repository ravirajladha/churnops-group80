"""Pipeline configuration: one YAML file, validated into typed objects.

Nothing else in the package hard-codes a column name, a bin edge or the schedule.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

# src/churnops/config.py -> project root is two levels above the package folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "pipeline.yaml"


class ConfigError(ValueError):
    """The config file is missing, unreadable or fails validation."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetConfig(_Model):
    name: str
    url: str
    filename: str
    sha256: str | None = None
    id_column: str | None = None
    target: str
    positive_label: str
    numeric: list[str] = Field(min_length=1)
    categorical: list[str] = Field(default_factory=list)
    min_rows: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _roles_do_not_overlap(self) -> "DatasetConfig":
        roles: dict[str, str] = {}
        named = [("numeric", c) for c in self.numeric] + [("categorical", c) for c in self.categorical]
        named.append(("target", self.target))
        if self.id_column:
            named.append(("id_column", self.id_column))
        for role, column in named:
            if column in roles:
                raise ValueError(f"column '{column}' is listed as both {roles[column]} and {role}")
            roles[column] = role
        return self

    @property
    def feature_columns(self) -> list[str]:
        return [*self.numeric, *self.categorical]

    @property
    def required_columns(self) -> list[str]:
        columns = [*self.feature_columns, self.target]
        if self.id_column:
            columns.insert(0, self.id_column)
        return columns


class BatchConfig(_Model):
    mode: Literal["full", "growing"] = "full"
    base_rows: int = Field(default=1000, ge=1)
    step_rows: int = Field(default=250, ge=1)


class PreprocessConfig(_Model):
    impute: Literal["median", "mean"] = "median"
    normalise: Literal["minmax", "zscore"] = "minmax"
    outliers: Literal["iqr_clip", "none"] = "iqr_clip"
    iqr_factor: float = Field(default=1.5, gt=0)


class BinSpec(_Model):
    edges: list[float] = Field(min_length=2)
    labels: list[str]

    @model_validator(mode="after")
    def _labels_match_edges(self) -> "BinSpec":
        if list(self.edges) != sorted(set(self.edges)):
            raise ValueError("bin edges must be strictly increasing")
        if len(self.labels) != len(self.edges) - 1:
            raise ValueError(f"{len(self.edges)} edges need {len(self.edges) - 1} labels, got {len(self.labels)}")
        return self


class EdaConfig(_Model):
    bins: dict[str, BinSpec] = Field(default_factory=dict)
    top_k_features: int = Field(default=10, ge=1)
    importance: Literal["random_forest", "mutual_info"] = "random_forest"
    random_state: int = 42


class ModelConfig(_Model):
    algorithm: Literal["logistic_regression", "random_forest"] = "logistic_regression"
    test_size: float = Field(default=0.2, gt=0, lt=1)
    random_state: int = 42


class ScheduleConfig(_Model):
    interval_seconds: int = Field(default=120, ge=1)
    flow_name: str = "churn-pipeline"
    deployment_name: str = "churn-pipeline-every-2-min"
    tags: list[str] = Field(default_factory=list)


class PathsConfig(_Model):
    raw_dir: str = "data/raw"
    artifacts_dir: str = "artifacts"


class PipelineConfig(_Model):
    dataset: DatasetConfig
    batch: BatchConfig = BatchConfig()
    preprocess: PreprocessConfig = PreprocessConfig()
    eda: EdaConfig = EdaConfig()
    model: ModelConfig = ModelConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    paths: PathsConfig = PathsConfig()
    # Not in the YAML: where relative paths are resolved from. Tests point it at a temp folder.
    root: Path = PROJECT_ROOT

    @model_validator(mode="after")
    def _bins_are_numeric_columns(self) -> "PipelineConfig":
        for column in self.eda.bins:
            if column not in self.dataset.numeric:
                raise ValueError(f"eda.bins.{column}: '{column}' is not a numeric column of the dataset")
        return self

    @property
    def raw_dir(self) -> Path:
        return self.root / self.paths.raw_dir

    @property
    def artifacts_dir(self) -> Path:
        return self.root / self.paths.artifacts_dir

    @property
    def raw_path(self) -> Path:
        return self.raw_dir / self.dataset.filename


def _format(error: ValidationError) -> str:
    lines = []
    for item in error.errors():
        where = ".".join(str(part) for part in item["loc"]) or "(root)"
        lines.append(f"{where}: {item['msg']}")
    return "; ".join(lines)


def parse_config(data: dict, root: Path | None = None) -> PipelineConfig:
    """Validate an already-loaded mapping. Used by `load_config` and by tests."""
    if not isinstance(data, dict):
        raise ConfigError("config must be a mapping of sections")
    payload = dict(data)
    if root is not None:
        payload["root"] = root
    try:
        return PipelineConfig.model_validate(payload)
    except ValidationError as error:
        raise ConfigError(_format(error)) from error


def load_config(path: Path | str | None = None, root: Path | None = None) -> PipelineConfig:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigError(f"cannot read config file {config_path}: {error}") from error
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ConfigError(f"{config_path} is not valid YAML: {error}") from error
    return parse_config(data, root=root)
