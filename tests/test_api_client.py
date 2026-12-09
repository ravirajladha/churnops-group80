"""The Prefect Cloud client against a fake transport: no network, no real key."""

import json

import httpx
import pytest

from churnops.api.client import ApiError, ApiResponse, PrefectCloudClient

BASE = "https://api.prefect.cloud/api/accounts/acc/workspaces/ws"
KEY = "pnu_FAKE_KEY_FOR_TESTS_0123456789"


def make_client(handler) -> tuple[PrefectCloudClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    client = PrefectCloudClient(BASE, KEY, transport=httpx.MockTransport(record))
    return client, seen


def ok(payload):
    return lambda request: httpx.Response(200, json=payload)


@pytest.mark.parametrize(
    ("call", "method", "path"),
    [
        (lambda c: c.workspace_health(), "GET", "/health"),
        (lambda c: c.list_flows(), "POST", "/flows/filter"),
        (lambda c: c.get_flow("f1"), "GET", "/flows/f1"),
        (lambda c: c.list_deployments(), "POST", "/deployments/filter"),
        (lambda c: c.get_deployment("d1"), "GET", "/deployments/d1"),
        (lambda c: c.list_flow_runs(5), "POST", "/flow_runs/filter"),
        (lambda c: c.get_flow_run("r1"), "GET", "/flow_runs/r1"),
        (lambda c: c.list_task_runs("r1"), "POST", "/task_runs/filter"),
        (lambda c: c.list_logs("r1", 10), "POST", "/logs/filter"),
        (lambda c: c.list_artifacts("r1"), "POST", "/artifacts/filter"),
    ],
)
def test_each_method_sends_documented_method_path_and_bearer_key(call, method, path):
    client, seen = make_client(ok([]))
    response = call(client)
    request = seen[0]
    assert request.method == method
    assert request.url.path == "/api/accounts/acc/workspaces/ws" + path
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert isinstance(response, ApiResponse)
    assert response.status_code == 200
    assert response.method == method and response.path == path
    assert response.elapsed_ms >= 0


def test_filter_bodies_carry_the_documented_filters():
    client, seen = make_client(ok([]))
    client.list_flow_runs(7, deployment_id="d9")
    client.list_logs("r1", 25)
    client.list_artifacts("r1")
    runs, logs, artifacts = (json.loads(r.content) for r in seen)
    assert runs["limit"] == 7 and runs["sort"] == "START_TIME_DESC"
    assert runs["deployments"] == {"id": {"any_": ["d9"]}}
    assert "SCHEDULED" not in runs["flow_runs"]["state"]["type"]["any_"]
    assert runs["flow_runs"]["start_time"] == {"is_null_": False}
    assert logs == {"logs": {"flow_run_id": {"any_": ["r1"]}}, "limit": 25, "sort": "TIMESTAMP_ASC"}
    assert artifacts["artifacts"] == {"flow_run_id": {"any_": ["r1"]}}


def test_200_gives_parsed_data():
    client, _ = make_client(ok([{"id": "f1", "name": "churn-pipeline"}]))
    assert client.list_flows().data == [{"id": "f1", "name": "churn-pipeline"}]


@pytest.mark.parametrize("status", [401, 403, 404, 422, 429, 500])
def test_non_2xx_raises_api_error_with_status(status):
    client, _ = make_client(lambda r: httpx.Response(status, json={"detail": "nope"}))
    with pytest.raises(ApiError) as caught:
        client.get_flow("f1")
    assert caught.value.status_code == status
    assert caught.value.method == "GET" and caught.value.path == "/flows/f1"
    assert "nope" in caught.value.detail


def test_network_failure_becomes_api_error_with_status_zero():
    def boom(request):
        raise httpx.ConnectError("no route", request=request)

    client, _ = make_client(boom)
    with pytest.raises(ApiError) as caught:
        client.workspace_health()
    assert caught.value.status_code == 0


def test_key_never_appears_in_repr_or_errors():
    client, _ = make_client(lambda r: httpx.Response(401, json={"detail": f"bad key {KEY}"}))
    assert KEY not in repr(client)
    with pytest.raises(ApiError) as caught:
        client.list_flows()
    assert KEY not in str(caught.value)
    assert KEY not in repr(caught.value)


def test_calls_are_recorded_for_the_evidence_table():
    client, _ = make_client(ok([]))
    client.list_flows()
    client.list_deployments()
    assert [(c.method, c.path, c.status_code) for c in client.calls] == [
        ("POST", "/flows/filter", 200),
        ("POST", "/deployments/filter", 200),
    ]


def test_from_settings_builds_base_url(monkeypatch):
    from churnops.settings import Settings

    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("PREFECT_API_KEY", KEY)
    monkeypatch.setenv("PREFECT_ACCOUNT_ID", "acc")
    monkeypatch.setenv("PREFECT_WORKSPACE_ID", "ws")
    client = PrefectCloudClient.from_settings(Settings())
    assert client.base_url == BASE
