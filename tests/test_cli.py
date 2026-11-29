import pytest
from typer.testing import CliRunner

from churnops import cli, settings as settings_module

runner = CliRunner()
KEY = "pnu_THIS_IS_A_FAKE_KEY_0123456789"


@pytest.fixture(autouse=True)
def _ignore_real_env_file(monkeypatch):
    """The developer's real .env must not be read by CLI tests."""
    monkeypatch.setitem(settings_module.Settings.model_config, "env_file", None)


def test_doctor_reports_missing_secrets_without_failing():
    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == 0, result.output
    assert "config: ok" in result.output
    assert "every 120s" in result.output
    assert "PREFECT_API_KEY: missing" in result.output


def test_doctor_says_set_but_never_prints_the_key(monkeypatch):
    monkeypatch.setenv("PREFECT_API_KEY", KEY)
    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == 0, result.output
    assert "PREFECT_API_KEY: set" in result.output
    assert KEY not in result.output


def test_api_report_prints_details_and_writes_html(monkeypatch, tmp_path):
    from test_api_report import FakeClient, run

    monkeypatch.setattr(cli, "_report_client", lambda: FakeClient([run(i) for i in range(5)]))
    page = tmp_path / "details.html"
    result = runner.invoke(cli.app, ["api-report", "--html", str(page)])
    assert result.exit_code == 0, result.output
    assert "churn-pipeline-every-2-min" in result.output and "Success rate: 100%" in result.output
    assert page.is_file()


@pytest.mark.parametrize("status", [401, 403])
def test_api_report_rejected_key_is_one_line_exit_1(monkeypatch, status):
    from churnops.api.client import ApiError

    class Rejecting:
        calls = []

        def workspace_health(self):
            raise ApiError(status, "GET", "/health", "Invalid authentication credentials")

    monkeypatch.setattr(cli, "_report_client", lambda: Rejecting())
    result = runner.invoke(cli.app, ["api-report"])
    assert result.exit_code == 1
    assert f"Prefect Cloud rejected the API key ({status})" in result.output
    assert "Traceback" not in result.output


@pytest.fixture
def local_cfg(monkeypatch, tmp_path):
    """Point the CLI at a temp project with the tiny dataset already downloaded."""
    from conftest import make_config_dict, make_tiny_df

    from churnops.config import parse_config

    cfg = parse_config(make_config_dict(), root=tmp_path)
    cfg.raw_dir.mkdir(parents=True)
    make_tiny_df(rows=300).to_csv(cfg.raw_path, index=False)
    monkeypatch.setattr(cli, "load_config", lambda *a, **k: cfg)
    return cfg


def test_fetch_data_prints_rows_columns_and_hash(local_cfg):
    result = runner.invoke(cli.app, ["fetch-data"])
    assert result.exit_code == 0, result.output
    assert "rows: 300  columns: 7" in result.output
    assert "sha256: " in result.output


def test_run_once_writes_a_run_folder(local_cfg):
    import json

    from churnops.runs import count_runs, finished_runs

    result = runner.invoke(cli.app, ["run-once", "--local"])
    assert result.exit_code == 0, result.output
    assert "preprocess: 300 -> 300 rows" in result.output
    assert "'total': 2" in result.output  # the two planted missing values were imputed
    assert count_runs(local_cfg.artifacts_dir) == 1
    run_dir = finished_runs(local_cfg.artifacts_dir)[0]
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert {"ingest.json", "quality.json", "preprocess.json", "eda.json"} <= set(manifest["files"])
    assert "correlation_heatmap.png" in manifest["files"] and "feature_importance.png" in manifest["files"]
    assert "top features: plan_" in result.output
    assert {"model.json", "model.joblib"} <= set(manifest["files"])
    assert manifest["model_trained"] is True
    assert "model: logistic_regression" in result.output and "ROC-AUC" in result.output
    prep = json.loads((run_dir / "preprocess.json").read_text())
    assert prep["missing_after"]["total"]["count"] == 0


def test_run_once_stops_on_a_broken_data_contract(local_cfg):
    import pandas as pd

    pd.read_csv(local_cfg.raw_path).drop(columns=["bill"]).to_csv(local_cfg.raw_path, index=False)
    result = runner.invoke(cli.app, ["run-once", "--local"])
    assert result.exit_code == 1
    assert "run: FAILED" in result.output and "bill" in result.output
    assert "Traceback" not in result.output


def test_fetch_data_reports_a_bad_file_in_one_line(local_cfg):
    local_cfg.raw_path.write_text("id,months,bill,total,plan,paperless,left\nc1,x,1,1,a,b,No\n", encoding="utf-8")
    result = runner.invoke(cli.app, ["fetch-data"])
    assert result.exit_code == 1
    assert "dataset: FAILED" in result.output
    assert "Traceback" not in result.output
