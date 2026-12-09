"""A small typed client over the Prefect Cloud REST API (assignment step 3.1).

Every path and body here was checked against the live workspace first; see docs/API.md.
Every call is recorded (method, path, status, time) so the details page can show the evidence 3.3 asks for.
The API key goes only into the Authorization header: never into repr(), errors or logs.
"""

# ---------------------------------------------------------------
# IN PLAIN WORDS
# What this file does: a tiny HTTP client (like an axios wrapper) for Prefect Cloud's REST API.
#   One method per endpoint we use (flows, deployments, flow runs, task runs, logs, artifacts).
#   It remembers every call's method, path, status code and time, and never leaks the API key.
# Where it fits: assignment step 3.1 (API access). Used by api/report.py (`churnops api-report`,
#   step 3.2) and by service.py's GET /pipeline/status. Postman (3.3) sends the same requests.
# Words to know:
#   httpx = a Python HTTP library (like fetch/axios); httpx.Client reuses one connection setup
#   base URL = the common start of every URL: .../accounts/<id>/workspaces/<id>
#   Bearer token = the header `Authorization: Bearer <API key>`; it proves who we are (wrong key = 401)
#   POST /filter = Prefect's "search" style: a list is read with POST /<things>/filter plus a
#     JSON body of filters, limit and sort (so "reading" uses POST, not GET)
#   status codes: 2xx = success, 401 = bad/missing key, 404 = unknown id, 422 = bad request body
#   transport = the low-level sender; tests pass a fake one so no real network call happens
# ---------------------------------------------------------------

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import httpx

# Finished or running states; scheduled (future) runs are not history.
HISTORY_STATES = ["COMPLETED", "FAILED", "CRASHED", "RUNNING", "CANCELLED"]


# One successful API call: the status code, how long it took, what was called, and the JSON data.
# frozen=True = read-only after creation. field(repr=False) keeps the (big) data out of printouts.
@dataclass(frozen=True)
class ApiResponse:
    status_code: int
    elapsed_ms: float
    method: str
    path: str  # relative to the workspace base URL, e.g. /flows/filter
    url: str
    data: Any = field(repr=False)


# The error we raise when a call fails (non-2xx status, or no answer at all = status 0).
# Callers can read .status_code to decide what to do (e.g. service.py turns it into a 502).
class ApiError(RuntimeError):
    """A non-2xx response (or a network failure, status_code 0). Carries no secret."""

    # __init__ = the constructor; it stores the details, then builds the readable message.
    def __init__(self, status_code: int, method: str, path: str, detail: str, elapsed_ms: float = 0.0):
        self.status_code = status_code
        self.method = method
        self.path = path
        self.detail = detail
        self.elapsed_ms = elapsed_ms
        # super().__init__ = call the parent class constructor with the message, e.g. "GET /x -> 404: ...".
        super().__init__(f"{method} {path} -> {status_code}: {detail}")


# The client itself: one object, one HTTP connection setup, one method per Prefect endpoint.
class PrefectCloudClient:
    # Set up the HTTP client once: base URL + the Bearer token header sent on every request.
    def __init__(self, base_url: str, api_key: str, timeout: float = 30, transport: httpx.BaseTransport | None = None):
        # rstrip("/") drops a trailing slash so paths like "/flows" join cleanly.
        self.base_url = base_url.rstrip("/")
        # Leading "_" = private by convention; kept only so _scrub can hide it in error text.
        self._key = api_key
        self._http = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
            timeout=timeout,
            transport=transport,
        )
        # The call log: every response or error, in order (the "evidence" table in the report).
        self.calls: list[ApiResponse | ApiError] = []

    # Alternative constructor: build the client from the settings loaded from .env.
    # @classmethod = called on the class itself: PrefectCloudClient.from_settings(settings).
    @classmethod
    def from_settings(cls, settings, timeout: float = 30) -> "PrefectCloudClient":
        return cls(settings.api_base_url, settings.api_key, timeout=timeout)

    # How the object prints (like toString); the key is shown as *** so it never leaks.
    def __repr__(self) -> str:
        return f"PrefectCloudClient(base_url={self.base_url!r}, api_key='***')"

    # Close the underlying HTTP connections when done.
    def close(self) -> None:
        self._http.close()

    # __enter__/__exit__ let you write `with PrefectCloudClient(...) as client:`;
    # the client is closed automatically at the end of the block (like try/finally).
    def __enter__(self) -> "PrefectCloudClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------ transport

    # Replace the API key with *** in any text, just in case it ever appears in an error message.
    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "***") if self._key else text

    # The one place that actually sends a request. Every endpoint method below goes through here.
    # It times the call, decodes the JSON, records the call, and raises ApiError on failure.
    def _call(self, method: str, path: str, body: dict | None = None) -> ApiResponse:
        # perf_counter = a precise stopwatch; we subtract two readings to get the elapsed time.
        started = time.perf_counter()
        try:
            # Send it: e.g. POST <base URL>/flows/filter with the dict sent as a JSON body.
            response = self._http.request(method, path, json=body)
        except httpx.HTTPError as error:
            # No answer at all (DNS, timeout, no internet): record it as status 0 and raise.
            failure = ApiError(0, method, path, self._scrub(f"network error: {error}"), (time.perf_counter() - started) * 1000)
            self.calls.append(failure)
            raise failure from None
        elapsed = (time.perf_counter() - started) * 1000
        # Try to read the body as JSON; if it is not JSON, keep the plain text instead.
        try:
            data = response.json()
        except ValueError:
            data = response.text
        # is_success = status code in the 2xx range. Anything else (401, 404, 422...) is an error.
        if not response.is_success:
            # Prefect puts the reason in "detail" (or "exception_message" for 422); keep 300 chars max.
            detail = data.get("detail") or data.get("exception_message") if isinstance(data, dict) else data
            failure = ApiError(response.status_code, method, path, self._scrub(str(detail)[:300]), elapsed)
            self.calls.append(failure)
            raise failure
        result = ApiResponse(response.status_code, elapsed, method, path, str(response.url), data)
        self.calls.append(result)
        return result

    # ------------------------------------------------------------ endpoints (docs/API.md)
    # Each method below is one REST endpoint: a single item is GET /<things>/{id},
    # a list is POST /<things>/filter with a JSON body. `.data` on the result holds the JSON.

    # GET /health: is the workspace reachable? Answers `true`.
    def workspace_health(self) -> ApiResponse:
        return self._call("GET", "/health")

    # POST /flows/filter: list the flows (our flow is "churn-pipeline").
    def list_flows(self, limit: int = 50) -> ApiResponse:
        return self._call("POST", "/flows/filter", {"limit": limit})

    # GET /flows/{id}: one flow by id (404 if the id is unknown).
    def get_flow(self, flow_id: str) -> ApiResponse:
        return self._call("GET", f"/flows/{flow_id}")

    # POST /deployments/filter: list deployments, including their schedule (interval 120 s).
    def list_deployments(self, limit: int = 50) -> ApiResponse:
        return self._call("POST", "/deployments/filter", {"limit": limit})

    # GET /deployments/{id}: one deployment by id.
    def get_deployment(self, deployment_id: str) -> ApiResponse:
        return self._call("GET", f"/deployments/{deployment_id}")

    # POST /flow_runs/filter: the most recent flow runs, newest first, only real history
    # (not future scheduled ones), optionally only those of one deployment.
    def list_flow_runs(self, limit: int = 10, deployment_id: str | None = None) -> ApiResponse:
        # The JSON body: "any_" means "state type is any of these values".
        # start_time not null = the run really started; a schedule slot cancelled before it
        # ran has no start time and would otherwise sort above the real runs.
        body: dict[str, Any] = {
            "limit": limit,
            "sort": "START_TIME_DESC",
            "flow_runs": {"state": {"type": {"any_": HISTORY_STATES}}, "start_time": {"is_null_": False}},
        }
        if deployment_id:
            body["deployments"] = {"id": {"any_": [deployment_id]}}
        return self._call("POST", "/flow_runs/filter", body)

    # GET /flow_runs/{id}: one flow run by id.
    def get_flow_run(self, flow_run_id: str) -> ApiResponse:
        return self._call("GET", f"/flow_runs/{flow_run_id}")

    # POST /task_runs/filter: the task runs (our 7 steps) inside one flow run.
    def list_task_runs(self, flow_run_id: str, limit: int = 50) -> ApiResponse:
        return self._call("POST", "/task_runs/filter", {"flow_runs": {"id": {"any_": [flow_run_id]}}, "limit": limit})

    # POST /logs/filter: the log lines of one flow run, oldest first.
    def list_logs(self, flow_run_id: str, limit: int = 50) -> ApiResponse:
        return self._call(
            "POST",
            "/logs/filter",
            {"logs": {"flow_run_id": {"any_": [flow_run_id]}}, "limit": limit, "sort": "TIMESTAMP_ASC"},
        )

    # POST /artifacts/filter: the artifacts (summary and tables) one flow run published.
    def list_artifacts(self, flow_run_id: str, limit: int = 20) -> ApiResponse:
        return self._call("POST", "/artifacts/filter", {"artifacts": {"flow_run_id": {"any_": [flow_run_id]}}, "limit": limit})
