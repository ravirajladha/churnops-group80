"""Every pipeline run writes into its own folder: artifacts/runs/<run_id>/.

A run folder with a manifest.json is a finished run. That is what later runs count and compare against.
"""

# ---------------------------------------------------------------
# IN PLAIN WORDS
# What this file does: gives each pipeline run a unique id and its own output folder, and
#   saves that run's files there (JSON results, chart images, the trained model).
#   At the end it writes manifest.json, a receipt listing what the run produced.
# Where it fits: used by every pipeline step to save outputs; `churnops doctor` and the
#   growing-batch logic count finished runs (folders that have a manifest).
# Words to know:
#   artifact = any file a run produces (report, chart, model)
#   run id = a unique name like 20261208T101500Z-a3f9 (UTC time + 4 random hex characters)
#   manifest = a summary file listing the run's id, start/finish time and files
#   dataclass = a class that is mostly a record of fields; Python writes __init__ for you
#   numpy = the number-array library under pandas; its number types are not JSON-friendly
#   NaN = "not a number", how pandas/numpy mark a missing or undefined number
#   joblib = a library that saves a Python object (our trained model) to a file
# ---------------------------------------------------------------

from __future__ import annotations

import json
import math
import secrets
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Name of the "this run finished" receipt file inside each run folder.
MANIFEST = "manifest.json"


# Makes a new run id: the current UTC time plus a short random suffix so two ids never clash.
def new_run_id(now: datetime | None = None) -> str:
    # "now or datetime.now(...)" = use the given time, else the current time (like now ?? Date.now()).
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    # {moment:%Y%m%dT%H%M%SZ} formats the date as 20261208T101500Z; token_hex(2) = 4 random hex chars.
    return f"{moment:%Y%m%dT%H%M%SZ}-{secrets.token_hex(2)}"


# Turns any value we might save (numpy numbers, dates, paths, records) into plain JSON-safe types.
def to_jsonable(value: Any) -> Any:
    """Convert numpy/pandas/dataclass values into plain JSON types. NaN and infinity become None."""
    # Already JSON-safe: return as is.
    if value is None or isinstance(value, (str, bool)):
        return value
    # numpy's own True/False type -> normal bool.
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        # JSON has no NaN or infinity, so those become None (null in the file).
        return number if math.isfinite(number) else None
    # Dates become text like "2026-12-08T10:15:00+00:00".
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    # as_posix() writes the path with forward slashes, even on Windows.
    if isinstance(value, Path):
        return value.as_posix()
    # Objects that know how to describe themselves (pandas Series, our result records) -> dict.
    if hasattr(value, "to_dict") and callable(value.to_dict) and not isinstance(value, type):
        return to_jsonable(value.to_dict())
    # A dataclass record -> dict of its fields (asdict), then convert those too.
    if is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(asdict(value))
    # Dict comprehension: rebuild the dict with text keys and converted values (recursion).
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    # Any list-like thing becomes a JSON list.
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [to_jsonable(item) for item in value]
    # pandas NA / NaT and anything else that is "missing"
    try:
        # Imported here (not at the top) so this module loads fast when pandas is not needed.
        import pandas as pd

        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        # pd.isna can complain about odd types; then we just fall through.
        pass
    # Last resort: store the value's text form.
    return str(value)


# One run's "workspace": its id, its folder, and the list of files it has saved so far.
# @dataclass = Python writes the constructor for you: RunContext(run_id=..., root=...).
@dataclass
class RunContext:
    run_id: str
    root: Path  # the artifacts directory
    # field(default_factory=list) = each run starts with its own new empty list.
    files: list[str] = field(default_factory=list)
    # lambda = a tiny inline function (like () => ...); stamps the start time when created.
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    # This run's folder, artifacts/runs/<run_id>; created on first use.
    @property
    def dir(self) -> Path:
        path = self.root / "runs" / self.run_id
        # parents=True makes missing parent folders too; exist_ok=True means "fine if it exists".
        path.mkdir(parents=True, exist_ok=True)
        return path

    # Remembers a saved file's name (once) so it appears in the manifest.
    def _record(self, path: Path) -> Path:
        name = path.name
        if name not in self.files:
            self.files.append(name)
        return path

    # Saves any value as a pretty-printed .json file in the run folder.
    def save_json(self, name: str, obj: Any) -> Path:
        # Adds ".json" to the name only if it is not already there.
        path = self.dir / (name if name.endswith(".json") else f"{name}.json")
        # allow_nan=False makes json.dumps fail rather than write invalid JSON (NaN).
        path.write_text(json.dumps(to_jsonable(obj), indent=2, allow_nan=False), encoding="utf-8")
        return self._record(path)

    # Saves a matplotlib chart as a .png image, then closes it to free memory.
    def save_figure(self, name: str, fig: Any) -> Path:
        import matplotlib.pyplot as plt

        path = self.dir / (name if name.endswith(".png") else f"{name}.png")
        # dpi = image sharpness; bbox_inches="tight" trims empty margins.
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return self._record(path)

    # Saves a Python object (the trained model) to a .joblib file so it can be loaded later.
    def save_joblib(self, name: str, obj: Any) -> Path:
        import joblib

        path = self.dir / (name if name.endswith(".joblib") else f"{name}.joblib")
        joblib.dump(obj, path)
        return self._record(path)

    # Writes manifest.json last; its presence marks the run as finished.
    def write_manifest(self, extra: dict[str, Any] | None = None) -> Path:
        manifest = {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "files": sorted(self.files),
            # ** spreads another dict's keys into this one (like {...extra} in JavaScript).
            **(extra or {}),
        }
        path = self.dir / MANIFEST
        path.write_text(json.dumps(to_jsonable(manifest), indent=2, allow_nan=False), encoding="utf-8")
        return path


# Lists the folders of runs that finished (have a manifest); run ids start with the time,
# so sorting by name puts them oldest first.
def finished_runs(artifacts_dir: Path) -> list[Path]:
    """Run folders that completed (have a manifest), oldest first."""
    runs_dir = Path(artifacts_dir) / "runs"
    if not runs_dir.is_dir():
        return []
    # iterdir() lists what is inside a folder; keep only folders that contain manifest.json.
    return sorted(p for p in runs_dir.iterdir() if p.is_dir() and (p / MANIFEST).is_file())


# How many runs have finished so far (used for the growing batch and by `churnops doctor`).
def count_runs(artifacts_dir: Path) -> int:
    return len(finished_runs(artifacts_dir))
