"""A small typed client over the Prefect Cloud REST API (assignment step 3.1).

Every path and body here was checked against the live workspace first; see docs/API.md.
Every call is recorded (method, path, status, time) so the details page can show the evidence 3.3 asks for.
The API key goes only into the Authorization header: never into repr(), errors or logs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import httpx

# Finished or running states; scheduled (future) runs are not history.
HISTORY_STATES = ["COMPLETED", "FAILED", "CRASHED", "RUNNING", "CANCELLED"]


@dataclass(frozen=True)
class ApiResponse:
    status_code: int
    elapsed_ms: float
    method: str
    path: str  # relative to the workspace base URL, e.g. /flows/filter
    url: str
    data: Any = field(repr=False)


class ApiError(RuntimeError):
    """A non-2xx response (or a network failure, status_code 0). Carries no secret."""

    def __init__(self, status_code: int, method: str, path: str, detail: str, elapsed_ms: float = 0.0):
        self.status_code = status_code
        self.method = method
        self.path = path
        self.detail = detail
        self.elapsed_ms = elapsed_ms
        super().__init__(f"{method} {path} -> {status_code}: {detail}")


class PrefectCloudClient:
    def __init__(self, base_url: str, api_key: str, timeout: float = 30, transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self._key = api_key
        self._http = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
            timeout=timeout,
            transport=transport,
        )
        self.calls: list[ApiResponse | ApiError] = []

    @classmethod
    def from_settings(cls, settings, timeout: float = 30) -> "PrefectCloudClient":
        return cls(settings.api_base_url, settings.api_key, timeout=timeout)

    def __repr__(self) -> str:
        return f"PrefectCloudClient(base_url={self.base_url!r}, api_key='***')"

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "PrefectCloudClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------ transport

    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "***") if self._key else text

    def _call(self, method: str, path: str, body: dict | None = None) -> ApiResponse:
        started = time.perf_counter()
        try:
            response = self._http.request(method, path, json=body)
        except httpx.HTTPError as error:
            failure = ApiError(0, method, path, self._scrub(f"network error: {error}"), (time.perf_counter() - started) * 1000)
            self.calls.append(failure)
            raise failure from None
        elapsed = (time.perf_counter() - started) * 1000
        try:
            data = response.json()
        except ValueError:
            data = response.text
        if not response.is_success:
            detail = data.get("detail") or data.get("exception_message") if isinstance(data, dict) else data
            failure = ApiError(response.status_code, method, path, self._scrub(str(detail)[:300]), elapsed)
            self.calls.append(failure)
            raise failure
        result = ApiResponse(response.status_code, elapsed, method, path, str(response.url), data)
        self.calls.append(result)
        return result

    # ------------------------------------------------------------ endpoints (docs/API.md)

    def workspace_health(self) -> ApiResponse:
        return self._call("GET", "/health")

    def list_flows(self, limit: int = 50) -> ApiResponse:
        return self._call("POST", "/flows/filter", {"limit": limit})

    def get_flow(self, flow_id: str) -> ApiResponse:
        return self._call("GET", f"/flows/{flow_id}")

    def list_deployments(self, limit: int = 50) -> ApiResponse:
        return self._call("POST", "/deployments/filter", {"limit": limit})

    def get_deployment(self, deployment_id: str) -> ApiResponse:
        return self._call("GET", f"/deployments/{deployment_id}")

    def list_flow_runs(self, limit: int = 10, deployment_id: str | None = None) -> ApiResponse:
        body: dict[str, Any] = {
            "limit": limit,
            "sort": "EXPECTED_START_TIME_DESC",
            "flow_runs": {"state": {"type": {"any_": HISTORY_STATES}}},
        }
        if deployment_id:
            body["deployments"] = {"id": {"any_": [deployment_id]}}
        return self._call("POST", "/flow_runs/filter", body)

    def get_flow_run(self, flow_run_id: str) -> ApiResponse:
        return self._call("GET", f"/flow_runs/{flow_run_id}")

    def list_task_runs(self, flow_run_id: str, limit: int = 50) -> ApiResponse:
        return self._call("POST", "/task_runs/filter", {"flow_runs": {"id": {"any_": [flow_run_id]}}, "limit": limit})

    def list_logs(self, flow_run_id: str, limit: int = 50) -> ApiResponse:
        return self._call(
            "POST",
            "/logs/filter",
            {"logs": {"flow_run_id": {"any_": [flow_run_id]}}, "limit": limit, "sort": "TIMESTAMP_ASC"},
        )

    def list_artifacts(self, flow_run_id: str, limit: int = 20) -> ApiResponse:
        return self._call("POST", "/artifacts/filter", {"artifacts": {"flow_run_id": {"any_": [flow_run_id]}}, "limit": limit})
