"""Data ingestion (assignment step 1.2): download once, verify, load, pick this run's batch.

Pure functions, no Prefect. The download function is injectable so tests never touch the network.
"""

# ---------------------------------------------------------------
# IN PLAIN WORDS
# What this file does: makes sure the telecom-churn CSV is on disk (downloads it once and
#   checks its fingerprint), reads it into a table with the right column types, and picks
#   the rows this run will use.
# Where it fits: step 1 of the pipeline. The Prefect flow (flow.py), the local runner
#   (pipeline.py) and `churnops fetch-data` call it; quality.py checks its output next.
# Words to know:
#   ingest = bring raw data into the system
#   CSV = a plain-text table, one row per line, values separated by commas
#   DataFrame = pandas' in-memory table (rows and named columns), like a spreadsheet
#   Series = one column of a DataFrame
#   sha256 / hash / checksum = a fingerprint of a file's bytes; any change gives a new one
#   NaN = "not a number", how pandas marks a missing value
#   batch = the slice of rows one run works on
#   injectable = passed in as an argument, so tests can swap in a fake (dependency injection)
# ---------------------------------------------------------------

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from churnops.config import PipelineConfig

# Type alias: "a function that takes a URL string and returns the downloaded bytes".
Fetch = Callable[[str], bytes]


# Our error for "the data file is broken or cannot be fetched".
class DatasetError(RuntimeError):
    """The dataset cannot be downloaded, fails its checksum, or cannot be parsed."""


# A small summary of what was ingested, saved in the run folder.
# @dataclass(frozen=True) = a simple record whose fields cannot change after creation.
@dataclass(frozen=True)
class IngestResult:
    rows: int  # rows in this run's batch
    total_rows: int  # rows in the whole file
    columns: int
    source: str
    sha256: str
    batch_mode: str
    run_index: int

    # Turns the record into a plain dict, ready to save as JSON.
    def to_dict(self) -> dict:
        return asdict(self)


# Computes a file's sha256 fingerprint, reading it in 1 MB pieces so big files fit in memory.
def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    # "with ... as handle" opens the file and closes it automatically afterwards; "rb" = read bytes.
    with Path(path).open("rb") as handle:
        # iter(fn, b"") calls fn again and again until it returns b"" (end of file).
        # 1 << 20 = 2 to the power 20 = 1,048,576 bytes (1 MB).
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    # hexdigest() = the fingerprint as 64 hex characters.
    return digest.hexdigest()


# The real downloader: fetches a URL over HTTP and returns the raw bytes.
def http_fetch(url: str) -> bytes:
    # httpx = an HTTP client library (like axios / fetch); imported here so tests need no network.
    import httpx

    try:
        response = httpx.get(url, timeout=60, follow_redirects=True)
        # Turns a 4xx/5xx status into an error instead of silently returning an error page.
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise DatasetError(f"download failed for {url}: {error}") from error
    return response.content


# Makes sure a correct copy of the CSV is on disk and returns its path (download only if needed).
def ensure_dataset(cfg: PipelineConfig, fetch: Fetch | None = None) -> Path:
    """Return the local dataset path, downloading it only when it is missing or its hash is wrong.

    The file is written to a temporary name and moved into place only after the checksum passes,
    so a failed or corrupt download never leaves a partial file behind.
    """
    path = cfg.raw_path
    expected = cfg.dataset.sha256
    # File already there and its fingerprint matches (or none is configured): nothing to do.
    if path.is_file() and (expected is None or sha256_of(path) == expected):
        return path

    # Use the given fetch function (tests pass a fake) or the real HTTP one.
    payload = (fetch or http_fetch)(cfg.dataset.url)
    actual = hashlib.sha256(payload).hexdigest()
    # Different fingerprint = the file changed or got corrupted on the way; refuse it.
    if expected is not None and actual != expected:
        raise DatasetError(f"sha256 mismatch for {cfg.dataset.url}: expected {expected}, got {actual}")

    path.parent.mkdir(parents=True, exist_ok=True)
    # Make a temporary file in the same folder; mkstemp returns an open OS handle and its name.
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".download-")
    try:
        # fdopen wraps the OS handle as a normal file object; "wb" = write bytes.
        with os.fdopen(handle, "wb") as temp:
            temp.write(payload)
        # os.replace renames in one step, so the real path is either old or complete, never half.
        os.replace(temp_name, path)
    # BaseException also catches Ctrl+C; clean up the temp file, then re-raise the same error.
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return path


# Reads the CSV into a DataFrame and fixes column types (numbers as numbers, labels as text).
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
        # Skip a column that is missing or that pandas already read as numbers.
        if column not in df.columns or pd.api.types.is_numeric_dtype(df[column]):
            continue
        # Treat every value as text and trim spaces, so " " becomes "".
        text = df[column].astype("str").str.strip()
        # A True/False mask per row: is this cell empty? ("|" = element-wise OR)
        blank = df[column].isna() | (text == "")
        # where(~blank) blanks out empty cells (~ = NOT); errors="coerce" turns bad text into NaN.
        numbers = pd.to_numeric(text.where(~blank), errors="coerce")
        # Rows that were not blank but still failed to convert = real text in a number column.
        bad = numbers.isna() & ~blank
        if bad.any():
            # df.loc[bad, column] = only the bad rows of that column; head(3) = the first three.
            examples = ", ".join(repr(v) for v in df.loc[bad, column].head(3))
            raise DatasetError(f"column '{column}' should be numeric but has {int(bad.sum())} text values, e.g. {examples}")
        # Replace the column with the cleaned decimal numbers.
        df[column] = numbers.astype("float64")

    for column in cfg.dataset.categorical:
        if column in df.columns:
            # Store as text, but keep truly missing cells missing (where(notna) leaves them NaN).
            df[column] = df[column].astype("str").where(df[column].notna())
    return df


# Picks the rows for this run: all of them, or a slice that grows by step_rows every run.
def select_batch(df: pd.DataFrame, cfg: PipelineConfig, run_index: int) -> pd.DataFrame:
    """`full`: every row. `growing`: the first base_rows + run_index * step_rows rows."""
    if cfg.batch.mode == "full":
        # copy() so later steps can edit the batch without changing the original table.
        return df.copy()
    # min(len(df), ...) stops at the end of the file; max(run_index, 0) guards against negatives.
    rows = min(len(df), cfg.batch.base_rows + max(run_index, 0) * cfg.batch.step_rows)
    # iloc[:rows] = the first `rows` rows by position (like array.slice(0, rows)).
    return df.iloc[:rows].copy()


# The whole ingest step: ensure file -> load -> choose batch; returns the batch and a summary.
def ingest(cfg: PipelineConfig, run_index: int, fetch: Fetch | None = None) -> tuple[pd.DataFrame, IngestResult]:
    path = ensure_dataset(cfg, fetch=fetch)
    full = load_raw(path, cfg)
    batch = select_batch(full, cfg, run_index)
    result = IngestResult(
        rows=len(batch),
        total_rows=len(full),
        # shape = (number of rows, number of columns); [1] picks the column count.
        columns=full.shape[1],
        source=cfg.dataset.url,
        sha256=sha256_of(path),
        batch_mode=cfg.batch.mode,
        run_index=run_index,
    )
    # Returning two values at once (a tuple); the caller unpacks: df, result = ingest(...).
    return batch, result
