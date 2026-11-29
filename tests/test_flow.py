"""Flow tests run against a throw-away local Prefect server, never Prefect Cloud."""

import pandas as pd
import pytest
from conftest import make_config_dict, make_tiny_df

from churnops import flow as flow_module
from churnops.config import parse_config
from churnops.runs import count_runs


@pytest.fixture(scope="module", autouse=True)
def _prefect_harness():
    from prefect.testing.utilities import prefect_test_harness

    with prefect_test_harness(server_startup_timeout=120):
        yield


@pytest.fixture
def flow_cfg(monkeypatch, tmp_path):
    data = make_config_dict()
    data["batch"] = {"mode": "growing", "base_rows": 100, "step_rows": 50}
    cfg = parse_config(data, root=tmp_path)
    cfg.raw_dir.mkdir(parents=True)
    make_tiny_df(rows=300).to_csv(cfg.raw_path, index=False)
    monkeypatch.setattr(flow_module, "load_config", lambda *a, **k: cfg)
    return cfg


def test_flow_writes_a_complete_run(flow_cfg):
    manifest = flow_module.churn_pipeline()
    files = set(manifest["files"])
    assert {"ingest.json", "quality.json", "preprocess.json", "eda.json", "model.json"} <= files
    assert any(name.endswith(".png") for name in files)
    assert manifest["rows_in"] == 100
    assert count_runs(flow_cfg.artifacts_dir) == 1


def test_second_run_in_growing_mode_sees_more_rows(flow_cfg):
    first = flow_module.churn_pipeline()
    second = flow_module.churn_pipeline()
    assert second["rows_in"] > first["rows_in"]
    assert second["run_index"] == first["run_index"] + 1


def test_broken_data_contract_fails_the_flow_run(flow_cfg):
    pd.read_csv(flow_cfg.raw_path).drop(columns=["bill"]).to_csv(flow_cfg.raw_path, index=False)
    state = flow_module.churn_pipeline(return_state=True)
    assert state.is_failed()
    assert count_runs(flow_cfg.artifacts_dir) == 0  # no manifest: the run did not finish


def test_serve_uses_the_configured_interval_and_names(monkeypatch, cfg):
    seen = {}

    class FakeFlow:
        def serve(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(flow_module.churn_pipeline, "with_options", lambda **kw: seen.update(flow_name=kw["name"]) or FakeFlow())
    flow_module.serve_pipeline(cfg)
    assert seen["interval"] == 120
    assert seen["name"] == cfg.schedule.deployment_name
    assert seen["flow_name"] == cfg.schedule.flow_name
