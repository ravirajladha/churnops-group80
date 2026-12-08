"""Pipeline configuration: one YAML file, validated into typed objects.

Nothing else in the package hard-codes a column name, a bin edge or the schedule.
"""

# ---------------------------------------------------------------
# IN PLAIN WORDS
# What this file does: reads configs/pipeline.yaml (the settings file) and turns it into
#   Python objects with checked types, so a typo in the YAML fails loudly at start-up.
#   Think of it as a typed "config schema" like a TypeScript interface plus a validator.
# Where it fits: the very first thing every command does; every other module reads its
#   column names, schedule, folders and model choice from the PipelineConfig built here.
# Words to know:
#   YAML = a human-friendly settings format (like JSON without braces and quotes)
#   pydantic = a library that checks data against declared field types (like zod / Joi)
#   BaseModel = pydantic's base class; each class field becomes a validated setting
#   Field(...) = adds rules to a setting, e.g. ge=1 means "must be >= 1"
#   Literal["a", "b"] = the value must be exactly one of these strings (an enum)
#   validator = an extra rule that runs after the basic type checks
#   @property = a method you read like a field (cfg.raw_path, no brackets)
#   numeric / categorical = number columns (tenure) vs label columns (Contract type)
#   target = the column the model learns to predict (Churn: Yes / No)
# ---------------------------------------------------------------

# Lets type hints mention classes defined later in the file (a common safe default).
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

# src/churnops/config.py -> project root is two levels above the package folder
# __file__ = this file's path; .parents[2] walks up folders: churnops -> src -> project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Path objects join with "/" (like path.join in Node), so this is <root>/configs/pipeline.yaml.
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "pipeline.yaml"


# Our own error type for "the config is broken", so callers can catch exactly this case.
class ConfigError(ValueError):
    """The config file is missing, unreadable or fails validation."""


# Shared base for every config section below (the leading _ means "internal, not for outside use").
class _Model(BaseModel):
    # extra="forbid": an unknown key in the YAML is an error (catches typos).
    # frozen=True: once loaded, settings cannot be changed by accident (read-only object).
    model_config = ConfigDict(extra="forbid", frozen=True)


# The "dataset:" section: where to download the CSV and what each column is used for.
class DatasetConfig(_Model):
    name: str
    url: str
    filename: str
    # "str | None = None" = optional text; if left out of the YAML it is None (like null).
    sha256: str | None = None
    id_column: str | None = None
    target: str
    positive_label: str
    # At least one numeric column is required (min_length=1).
    numeric: list[str] = Field(min_length=1)
    # default_factory=list gives each object its own fresh empty list (never a shared one).
    categorical: list[str] = Field(default_factory=list)
    min_rows: int = Field(default=1, ge=1)

    # Extra rule: the same column must not be listed in two roles (e.g. numeric AND target).
    # mode="after" = run this once the normal type checks have passed.
    @model_validator(mode="after")
    def _roles_do_not_overlap(self) -> "DatasetConfig":
        # Remembers which role each column was first given: {"tenure": "numeric", ...}.
        roles: dict[str, str] = {}
        # List comprehension = a one-line loop that builds a list of (role, column) pairs.
        named = [("numeric", c) for c in self.numeric] + [("categorical", c) for c in self.categorical]
        named.append(("target", self.target))
        if self.id_column:
            named.append(("id_column", self.id_column))
        for role, column in named:
            if column in roles:
                raise ValueError(f"column '{column}' is listed as both {roles[column]} and {role}")
            roles[column] = role
        return self

    # The input columns the model learns from: numeric ones then categorical ones.
    @property
    def feature_columns(self) -> list[str]:
        # [*a, *b] = spread both lists into one new list (same as [...a, ...b] in JavaScript).
        return [*self.numeric, *self.categorical]

    # Every column the data file must contain: id (if any), the features and the target.
    @property
    def required_columns(self) -> list[str]:
        columns = [*self.feature_columns, self.target]
        if self.id_column:
            # insert(0, x) puts the id column at the front of the list.
            columns.insert(0, self.id_column)
        return columns


# The "batch:" section: use all rows each run ("full"), or a slice that grows run by run.
class BatchConfig(_Model):
    mode: Literal["full", "growing"] = "full"
    base_rows: int = Field(default=1000, ge=1)
    step_rows: int = Field(default=250, ge=1)


# The "preprocess:" section: how the cleaning step fills gaps, scales numbers, tames outliers.
class PreprocessConfig(_Model):
    # impute = fill a missing value with the column's median (middle value) or mean (average).
    impute: Literal["median", "mean"] = "median"
    # normalise = rescale numbers: minmax -> 0..1, zscore -> centred on 0 with spread 1.
    normalise: Literal["minmax", "zscore"] = "minmax"
    # iqr_clip = pull extreme values (outliers) back to a sensible range; "none" leaves them.
    outliers: Literal["iqr_clip", "none"] = "iqr_clip"
    # gt=0 = must be greater than 0; 1.5 is the textbook width of the outlier fence.
    iqr_factor: float = Field(default=1.5, gt=0)


# One binning rule: cut a number column into labelled ranges (e.g. tenure 0-12 = "new").
class BinSpec(_Model):
    edges: list[float] = Field(min_length=2)
    labels: list[str]

    # Extra rule: edges must go strictly up, and there is exactly one label per range.
    @model_validator(mode="after")
    def _labels_match_edges(self) -> "BinSpec":
        # set() removes repeats, sorted() orders them; equal only if already strictly increasing.
        if list(self.edges) != sorted(set(self.edges)):
            raise ValueError("bin edges must be strictly increasing")
        # N edges make N-1 ranges, so we need N-1 labels.
        if len(self.labels) != len(self.edges) - 1:
            raise ValueError(f"{len(self.edges)} edges need {len(self.edges) - 1} labels, got {len(self.labels)}")
        return self


# The "eda:" section (EDA = exploratory data analysis: summary stats and charts).
class EdaConfig(_Model):
    # dict[str, BinSpec] = a map from column name to its binning rule.
    bins: dict[str, BinSpec] = Field(default_factory=dict)
    top_k_features: int = Field(default=10, ge=1)
    importance: Literal["random_forest", "mutual_info"] = "random_forest"
    # random_state = a fixed seed so "random" results are the same on every run.
    random_state: int = 42


# The "model:" section: which algorithm to train and how much data to hold back for testing.
class ModelConfig(_Model):
    algorithm: Literal["logistic_regression", "random_forest"] = "logistic_regression"
    # test_size 0.2 = keep 20% of rows aside to grade the model (must be between 0 and 1).
    test_size: float = Field(default=0.2, gt=0, lt=1)
    random_state: int = 42


# The "schedule:" section: how often Prefect Cloud runs the pipeline and what it is called.
class ScheduleConfig(_Model):
    interval_seconds: int = Field(default=120, ge=1)
    flow_name: str = "churn-pipeline"
    deployment_name: str = "churn-pipeline-every-2-min"
    tags: list[str] = Field(default_factory=list)


# The "paths:" section: folders for the downloaded data and for each run's outputs.
class PathsConfig(_Model):
    raw_dir: str = "data/raw"
    artifacts_dir: str = "artifacts"


# The whole YAML file as one object; each field is one section, with defaults when omitted.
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

    # Cross-section rule: you can only bin a column that the dataset lists as numeric.
    @model_validator(mode="after")
    def _bins_are_numeric_columns(self) -> "PipelineConfig":
        # Looping over a dict gives its keys, here the column names.
        for column in self.eda.bins:
            if column not in self.dataset.numeric:
                raise ValueError(f"eda.bins.{column}: '{column}' is not a numeric column of the dataset")
        return self

    # Full folder path for downloaded data (root + "data/raw").
    @property
    def raw_dir(self) -> Path:
        return self.root / self.paths.raw_dir

    # Full folder path where every run saves its outputs.
    @property
    def artifacts_dir(self) -> Path:
        return self.root / self.paths.artifacts_dir

    # Full path of the CSV file itself.
    @property
    def raw_path(self) -> Path:
        return self.raw_dir / self.dataset.filename


# Turns pydantic's list of errors into one readable line, e.g. "dataset.url: Field required".
def _format(error: ValidationError) -> str:
    lines = []
    for item in error.errors():
        # item["loc"] is the path to the bad setting, e.g. ("dataset", "url") -> "dataset.url".
        where = ".".join(str(part) for part in item["loc"]) or "(root)"
        lines.append(f"{where}: {item['msg']}")
    return "; ".join(lines)


# Checks an already-read dict of settings and returns a PipelineConfig (or a clear ConfigError).
def parse_config(data: dict, root: Path | None = None) -> PipelineConfig:
    """Validate an already-loaded mapping. Used by `load_config` and by tests."""
    # isinstance(x, dict) = "is x a dictionary?" (like typeof x === "object" in JavaScript).
    if not isinstance(data, dict):
        raise ConfigError("config must be a mapping of sections")
    # dict(data) makes a copy, so we never modify the caller's dictionary.
    payload = dict(data)
    if root is not None:
        payload["root"] = root
    # try / except = try / catch; validation problems are re-thrown as our own ConfigError.
    try:
        return PipelineConfig.model_validate(payload)
    except ValidationError as error:
        # "raise ... from error" keeps the original error attached, for debugging.
        raise ConfigError(_format(error)) from error


# Reads the YAML file from disk (default configs/pipeline.yaml) and validates it.
def load_config(path: Path | str | None = None, root: Path | None = None) -> PipelineConfig:
    # "a if cond else b" = the ternary operator (cond ? a : b).
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as error:
        # OSError = any file-system problem: missing file, no permission, etc.
        raise ConfigError(f"cannot read config file {config_path}: {error}") from error
    try:
        # safe_load parses YAML text into plain dicts/lists and never runs code hidden in it.
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ConfigError(f"{config_path} is not valid YAML: {error}") from error
    return parse_config(data, root=root)
