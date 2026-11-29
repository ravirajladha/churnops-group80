"""Data ingestion (assignment step 1.2): download once, verify, load, pick this run's batch.

Pure functions, no Prefect. The download function is injectable so tests never touch the network.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from churnops.config import PipelineConfig

Fetch = Callable[[str], bytes]


class DatasetError(RuntimeError):
    """The dataset cannot be downloaded, fails its checksum, or cannot be parsed."""


@dataclass(frozen=True)
class IngestResult:
    rows: int  # rows in this run's batch
    total_rows: int  # rows in the whole file
    columns: int
    source: str
    sha256: str
    batch_mode: str
    run_index: int

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def http_fetch(url: str) -> bytes:
    import httpx

    try:
        response = httpx.get(url, timeout=60, follow_redirects=True)
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise DatasetError(f"download failed for {url}: {error}") from error
    return response.content


def ensure_dataset(cfg: PipelineConfig, fetch: Fetch | None = None) -> Path:
    """Return the local dataset path, downloading it only when it is missing or its hash is wrong.

    The file is written to a temporary name and moved into place only after the checksum passes,
    so a failed or corrupt download never leaves a partial file behind.
    """
    path = cfg.raw_path
    expected = cfg.dataset.sha256
    if path.is_file() and (expected is None or sha256_of(path) == expected):
        return path

    payload = (fetch or http_fetch)(cfg.dataset.url)
    actual = hashlib.sha256(payload).hexdigest()
    if expected is not None and actual != expected:
        raise DatasetError(f"sha256 mismatch for {cfg.dataset.url}: expected {expected}, got {actual}")

    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".download-")
    try:
        with os.fdopen(handle, "wb") as temp:
            temp.write(payload)
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return path


def load_raw(path: Path, cfg: PipelineConfig) -> pd.DataFrame:
    """Read the CSV as-is, with two fixes so later stages see honest types.

    * Numeric columns: blank strings (" ") become NaN, so they count as missing values.
      Any other non-numeric text is a data error and is reported with the column name.
    * Categorical columns are read as text (so `SeniorCitizen` 0/1 is a category, not a number).
    Columns missing from the file are left for the quality checks to report.
    """
    try:
        df = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise DatasetError(f"cannot read {path}: {error}") from error

    for column in cfg.dataset.numeric:
        if column not in df.columns or pd.api.types.is_numeric_dtype(df[column]):
            continue
        text = df[column].astype("str").str.strip()
        blank = df[column].isna() | (text == "")
        numbers = pd.to_numeric(text.where(~blank), errors="coerce")
        bad = numbers.isna() & ~blank
        if bad.any():
            examples = ", ".join(repr(v) for v in df.loc[bad, column].head(3))
            raise DatasetError(f"column '{column}' should be numeric but has {int(bad.sum())} text values, e.g. {examples}")
        df[column] = numbers.astype("float64")

    for column in cfg.dataset.categorical:
        if column in df.columns:
            df[column] = df[column].astype("str").where(df[column].notna())
    return df


def select_batch(df: pd.DataFrame, cfg: PipelineConfig, run_index: int) -> pd.DataFrame:
    """`full`: every row. `growing`: the first base_rows + run_index * step_rows rows."""
    if cfg.batch.mode == "full":
        return df.copy()
    rows = min(len(df), cfg.batch.base_rows + max(run_index, 0) * cfg.batch.step_rows)
    return df.iloc[:rows].copy()


def ingest(cfg: PipelineConfig, run_index: int, fetch: Fetch | None = None) -> tuple[pd.DataFrame, IngestResult]:
    path = ensure_dataset(cfg, fetch=fetch)
    full = load_raw(path, cfg)
    batch = select_batch(full, cfg, run_index)
    result = IngestResult(
        rows=len(batch),
        total_rows=len(full),
        columns=full.shape[1],
        source=cfg.dataset.url,
        sha256=sha256_of(path),
        batch_mode=cfg.batch.mode,
        run_index=run_index,
    )
    return batch, result
