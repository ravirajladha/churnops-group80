import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from churnops.runs import RunContext, count_runs, finished_runs, new_run_id, to_jsonable


def test_run_id_is_utc_sortable_and_unique():
    moment = datetime(2026, 11, 26, 18, 5, 9, tzinfo=timezone.utc)
    first, second = new_run_id(moment), new_run_id(moment)
    assert re.fullmatch(r"20261126T180509Z-[0-9a-f]{4}", first)
    assert first != second


@dataclass(frozen=True)
class Sample:
    mean: float
    count: int


def test_to_jsonable_strips_numpy_types_and_nan():
    value = {
        "nan": float("nan"),
        "inf": np.inf,
        "np_int": np.int64(7),
        "np_float": np.float64(1.5),
        "np_bool": np.bool_(True),
        "array": np.array([1.0, np.nan]),
        "na": pd.NA,
        "dataclass": Sample(mean=np.float64(2.0), count=np.int64(3)),
        3: "non-string key",
    }
    result = to_jsonable(value)
    assert result == {
        "nan": None,
        "inf": None,
        "np_int": 7,
        "np_float": 1.5,
        "np_bool": True,
        "array": [1.0, None],
        "na": None,
        "dataclass": {"mean": 2.0, "count": 3},
        "3": "non-string key",
    }
    json.dumps(result, allow_nan=False)  # must not raise


def test_save_json_writes_strict_json(tmp_path):
    ctx = RunContext("r1", tmp_path)
    path = ctx.save_json("metrics", {"mean": np.float64("nan"), "rows": np.int64(10)})
    assert path == tmp_path / "runs" / "r1" / "metrics.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"mean": None, "rows": 10}


def test_save_figure_writes_a_png_and_closes_it(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([1, 2, 3])
    path = RunContext("r1", tmp_path).save_figure("line", fig)
    assert path.name == "line.png"
    assert path.read_bytes().startswith(b"\x89PNG")
    assert not plt.fignum_exists(fig.number)


def test_manifest_lists_every_saved_file(tmp_path):
    ctx = RunContext("r1", tmp_path)
    ctx.save_json("b", {})
    ctx.save_json("a", {})
    ctx.save_json("a", {"again": True})  # saved twice, listed once
    manifest = json.loads(ctx.write_manifest({"rows": 5}).read_text(encoding="utf-8"))
    assert manifest["run_id"] == "r1"
    assert manifest["files"] == ["a.json", "b.json"]
    assert manifest["rows"] == 5
    assert manifest["started_at"] <= manifest["finished_at"]


def test_only_runs_with_a_manifest_are_counted(tmp_path):
    assert count_runs(tmp_path) == 0  # no runs folder yet

    done = RunContext("20260101T000000Z-aaaa", tmp_path)
    done.save_json("x", {})
    done.write_manifest()

    crashed = RunContext("20260101T000200Z-bbbb", tmp_path)
    crashed.save_json("x", {})  # no manifest: the run did not finish

    assert count_runs(tmp_path) == 1
    assert [p.name for p in finished_runs(tmp_path)] == ["20260101T000000Z-aaaa"]


def test_save_joblib_round_trips_and_is_listed(tmp_path):
    import joblib

    run = RunContext(run_id="r1", root=tmp_path)
    path = run.save_joblib("model", {"weights": [1, 2, 3]})
    assert path.name == "model.joblib"
    assert joblib.load(path) == {"weights": [1, 2, 3]}
    assert "model.joblib" in run.files
