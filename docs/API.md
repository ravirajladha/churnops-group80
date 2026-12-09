# Prefect Cloud REST API: the calls we use (assignment 3.1)

Every call was made against our live workspace on 30-Nov-2026 before any client code was written
(read-only; times are from Bengaluru). Reference: `https://app.prefect.cloud/api/docs`.

**Base URL:** `https://api.prefect.cloud/api/accounts/{PREFECT_ACCOUNT_ID}/workspaces/{PREFECT_WORKSPACE_ID}`
**Auth:** header `Authorization: Bearer <PREFECT_API_KEY>` on every call.
**Style:** a single object is a `GET /<things>/{id}`; a list is a `POST /<things>/filter` with a JSON body
(filters, `limit`, `sort`). That is why "read" calls use POST.

| Client method | Method + path | Body | Seen status | Returns |
| --- | --- | --- | --- | --- |
| `workspace_health()` | `GET /health` | none | 200 | `true` |
| `list_flows()` | `POST /flows/filter` | `{"limit": 50}` | 200 | list of flows: `id`, `name`, `tags`, `created` |
| `get_flow(id)` | `GET /flows/{id}` | none | 200, 404 unknown id | one flow |
| `list_deployments()` | `POST /deployments/filter` | `{"limit": 50}` | 200 | list: `id`, `name`, `flow_id`, `status` (READY), `schedules[].schedule.interval` (120.0), `tags`, `description` |
| `get_deployment(id)` | `GET /deployments/{id}` | none | 200 | one deployment |
| `list_flow_runs(limit, deployment_id)` | `POST /flow_runs/filter` | `{"limit": n, "sort": "START_TIME_DESC", "flow_runs": {"state": {"type": {"any_": ["COMPLETED","FAILED","CRASHED","RUNNING","CANCELLED"]}}, "start_time": {"is_null_": false}}, "deployments": {"id": {"any_": [id]}}}` | 200 | list: `name`, `state_type`, `state_name`, `start_time`, `end_time`, `total_run_time` (seconds) |
| `get_flow_run(id)` | `GET /flow_runs/{id}` | none | 200 | one flow run |
| `list_task_runs(flow_run_id)` | `POST /task_runs/filter` | `{"flow_runs": {"id": {"any_": [id]}}, "limit": 50}` | 200 | 7 task runs per flow run |
| `list_logs(flow_run_id, limit)` | `POST /logs/filter` | `{"logs": {"flow_run_id": {"any_": [id]}}, "limit": n, "sort": "TIMESTAMP_ASC"}` | 200 | list: `level` (20 = INFO, 30 = WARNING, 40 = ERROR), `message`, `timestamp` (24 lines per run) |
| `list_artifacts(flow_run_id)` | `POST /artifacts/filter` | `{"artifacts": {"flow_run_id": {"any_": [id]}}, "limit": 20}` | 200 | list: `key`, `type` (markdown / table), `data`, `description` (4 per run) |

## Error responses seen

| Case | Status | Body |
| --- | --- | --- |
| Unknown flow id: `GET /flows/00000000-0000-0000-0000-000000000000` | 404 | `{"detail": ...}` |
| Bad body: `{"limit": "many"}` on `/flow_runs/filter` | 422 | `exception_message`, `exception_detail`, `request_body` |
| Wrong API key | 401 | `{"detail": ...}` |
| No `Authorization` header | 401 | `{"detail": ...}` |

Typical latency from Bengaluru: 330 to 480 ms per call.

## Why not the Prefect Python SDK?

The marks are for using the REST APIs and showing the HTTP status codes. A small `httpx` client shows the
method, path, status and time of every call, and the same requests go straight into Postman (3.3).
