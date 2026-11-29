"""Every pipeline run writes into its own folder: artifacts/runs/<run_id>/.

A run folder with a manifest.json is a finished run. That is what later runs count and compare against.
"""

from __future__ import annotations

import json
import math
import secrets
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

MANIFEST = "manifest.json"


def new_run_id(now: datetime | None = None) -> str:
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return f"{moment:%Y%m%dT%H%M%SZ}-{secrets.token_hex(2)}"


def to_jsonable(value: Any) -> Any:
    """Convert numpy/pandas/dataclass values into plain JSON types. NaN and infinity become None."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    if hasattr(value, "to_dict") and callable(value.to_dict) and not isinstance(value, type):
        return to_jsonable(value.to_dict())
    if is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [to_jsonable(item) for item in value]
    # pandas NA / NaT and anything else that is "missing"
    try:
        import pandas as pd

        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


@dataclass
class RunContext:
    run_id: str
    root: Path  # the artifacts directory
    files: list[str] = field(default_factory=list)
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def dir(self) -> Path:
        path = self.root / "runs" / self.run_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _record(self, path: Path) -> Path:
        name = path.name
        if name not in self.files:
            self.files.append(name)
        return path

    def save_json(self, name: str, obj: Any) -> Path:
        path = self.dir / (name if name.endswith(".json") else f"{name}.json")
        path.write_text(json.dumps(to_jsonable(obj), indent=2, allow_nan=False), encoding="utf-8")
        return self._record(path)

    def save_figure(self, name: str, fig: Any) -> Path:
        import matplotlib.pyplot as plt

        path = self.dir / (name if name.endswith(".png") else f"{name}.png")
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return self._record(path)

    def save_joblib(self, name: str, obj: Any) -> Path:
        import joblib

        path = self.dir / (name if name.endswith(".joblib") else f"{name}.joblib")
        joblib.dump(obj, path)
        return self._record(path)

    def write_manifest(self, extra: dict[str, Any] | None = None) -> Path:
        manifest = {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "files": sorted(self.files),
            **(extra or {}),
        }
        path = self.dir / MANIFEST
        path.write_text(json.dumps(to_jsonable(manifest), indent=2, allow_nan=False), encoding="utf-8")
        return path


def finished_runs(artifacts_dir: Path) -> list[Path]:
    """Run folders that completed (have a manifest), oldest first."""
    runs_dir = Path(artifacts_dir) / "runs"
    if not runs_dir.is_dir():
        return []
    return sorted(p for p in runs_dir.iterdir() if p.is_dir() and (p / MANIFEST).is_file())


def count_runs(artifacts_dir: Path) -> int:
    return len(finished_runs(artifacts_dir))
