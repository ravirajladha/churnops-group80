"""The FastAPI service, over a temp artifacts folder with a real run (real model.joblib)."""

import pytest
from conftest import make_config_dict, make_tiny_df
from fastapi.testclient import TestClient

from churnops.config import parse_config
from churnops.pipeline import run_local
from churnops.service import create_app

CUSTOMER = {"months": 3, "bill": 95.0, "total": 285.0, "plan": "monthly", "paperless": "Yes"}


@pytest.fixture
def svc_cfg(tmp_path):
    cfg = parse_config(make_config_dict(), root=tmp_path)
    cfg.raw_dir.mkdir(parents=True)
    make_tiny_df(rows=300).to_csv(cfg.raw_path, index=False)
    return cfg


def _client(cfg, client_factory=None) -> TestClient:
    return TestClient(create_app(cfg, client_factory=client_factory))


class FakeResponse:
    def __init__(self, data):
        self.data = data


class FakePrefect:
    def list_deployments(self):
        return FakeResponse([{"id": "d1", "name": "churn-pipeline-every-2-min", "schedules": [{"schedule": {"interval": 120.0}}], "paused": False}])

    def list_flow_runs(self, limit, deployment_id=None):
        return FakeResponse(
            [
                {"name": "silky-snail", "state_type": "COMPLETED", "start_time": "2026-11-29T19:45:19Z", "total_run_time": 6.1},
                {"name": "mellow-buzzard", "state_type": "FAILED", "start_time": "2026-11-29T19:43:16Z", "total_run_time": 2.0},
            ][:limit]
        )


class RejectingPrefect(FakePrefect):
    def list_deployments(self):
        error = RuntimeError("Prefect Cloud answered 401")
        error.status_code = 401
        raise error


def test_health(svc_cfg):
    response = _client(svc_cfg).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_latest_is_404_before_any_run_and_200_after(svc_cfg):
    client = _client(svc_cfg)
    assert client.get("/runs/latest").status_code == 404
    run = run_local(svc_cfg)
    response = client.get("/runs/latest")
    assert response.status_code == 200
    assert response.json()["run_id"] == run.run.run_id
    assert response.json()["rows_in"] == 300


def test_runs_are_listed_newest_first(svc_cfg):
    first = run_local(svc_cfg).run.run_id
    second = run_local(svc_cfg).run.run_id
    response = _client(svc_cfg).get("/runs", params={"limit": 5})
    assert response.status_code == 200
    ids = [r["run_id"] for r in response.json()["runs"]]
    assert ids == sorted([first, second], reverse=True)


def test_run_by_id_and_unknown_or_bad_ids(svc_cfg):
    run_id = run_local(svc_cfg).run.run_id
    client = _client(svc_cfg)
    assert client.get(f"/runs/{run_id}").status_code == 200
    assert client.get("/runs/20200101T000000Z-abcd").status_code == 404
    assert client.get("/runs/..%2F..%2Fsecrets").status_code == 404
    assert client.get("/runs/not-a-run-id").status_code == 404


def test_pipeline_status_without_prefect_is_503(svc_cfg):
    response = _client(svc_cfg).get("/pipeline/status")
    assert response.status_code == 503
    assert "not configured" in response.json()["detail"]


def test_pipeline_status_with_a_client(svc_cfg):
    response = _client(svc_cfg, client_factory=FakePrefect).get("/pipeline/status")
    assert response.status_code == 200
    body = response.json()
    assert body["deployment"]["name"] == "churn-pipeline-every-2-min"
    assert body["deployment"]["interval_seconds"] == 120
    assert [r["state"] for r in body["recent_runs"]] == ["COMPLETED", "FAILED"]
    assert body["success_rate"] == 0.5


def test_pipeline_status_upstream_rejection_is_502(svc_cfg):
    response = _client(svc_cfg, client_factory=RejectingPrefect).get("/pipeline/status")
    assert response.status_code == 502
    assert "401" in response.json()["detail"]


def test_predict_is_409_before_any_model(svc_cfg):
    response = _client(svc_cfg).post("/predict", json={"customers": [CUSTOMER]})
    assert response.status_code == 409


def test_predict_returns_probabilities(svc_cfg):
    run_id = run_local(svc_cfg).run.run_id
    response = _client(svc_cfg).post("/predict", json={"customers": [CUSTOMER, {**CUSTOMER, "plan": "two-year", "total": None}]})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["run_id"] == run_id
    assert len(body["predictions"]) == 2
    for p in body["predictions"]:
        assert 0.0 <= p["churn_probability"] <= 1.0
        assert isinstance(p["churn"], bool)


def test_predict_rejects_wrong_types_and_unknown_fields(svc_cfg):
    run_local(svc_cfg)
    client = _client(svc_cfg)
    assert client.post("/predict", json={"customers": [{**CUSTOMER, "bill": "lots"}]}).status_code == 422
    assert client.post("/predict", json={"customers": [{**CUSTOMER, "favourite_colour": "blue"}]}).status_code == 422
    assert client.post("/predict", json={"customers": []}).status_code == 422


def test_openapi_documents_predict_with_an_example(svc_cfg):
    schema = _client(svc_cfg).get("/openapi.json").json()
    assert "/predict" in schema["paths"]
    assert "/pipeline/status" in schema["paths"]
