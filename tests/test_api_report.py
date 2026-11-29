"""The details report over a fake client that returns payloads shaped like the live API (docs/API.md)."""

import re

from churnops.api.client import ApiResponse
from churnops.api.report import collect_details, render_console, render_html

FLOW = {"id": "f1", "name": "churn-pipeline", "tags": [], "created": "2026-11-29T19:00:00Z"}
DEPLOYMENT = {
    "id": "d1",
    "name": "churn-pipeline-every-2-min",
    "flow_id": "f1",
    "status": "READY",
    "tags": ["assignment-1", "churn", "group-80"],
    "description": "Telecom churn pipeline",
    "schedules": [{"schedule": {"interval": 120.0}, "active": True}],
}


def run(i, state="COMPLETED", seconds=6.5):
    return {
        "id": f"r{i}",
        "name": f"run-{i}",
        "state_type": state,
        "state_name": state.title(),
        "start_time": f"2026-11-29T19:{40 + i:02d}:00Z",
        "total_run_time": seconds,
    }


class FakeClient:
    def __init__(self, runs):
        self._runs = runs
        self.calls = []

    def _ok(self, method, path, data):
        response = ApiResponse(200, 12.5, method, path, "https://x" + path, data)
        self.calls.append(response)
        return response

    def workspace_health(self):
        return self._ok("GET", "/health", True)

    def list_flows(self, limit=50):
        return self._ok("POST", "/flows/filter", [FLOW])

    def list_deployments(self, limit=50):
        return self._ok("POST", "/deployments/filter", [DEPLOYMENT])

    def list_flow_runs(self, limit=10, deployment_id=None):
        return self._ok("POST", "/flow_runs/filter", self._runs[:limit])

    def list_task_runs(self, flow_run_id, limit=50):
        names = ["ingest", "quality", "preprocess", "eda", "charts", "train", "publish"]
        return self._ok("POST", "/task_runs/filter", [{"name": f"{n}-abc", "state_type": "COMPLETED", "total_run_time": 0.5} for n in names])

    def list_logs(self, flow_run_id, limit=50):
        return self._ok("POST", "/logs/filter", [
            {"level": 20, "message": "ingest: 1750 of 7043 rows", "timestamp": "2026-11-29T19:47:12Z"},
            {"level": 30, "message": "check duplicate_ids [uniqueness]: FAILED - 2 repeated", "timestamp": "2026-11-29T19:47:13Z"},
        ])

    def list_artifacts(self, flow_run_id, limit=20):
        return self._ok("POST", "/artifacts/filter", [
            {"key": "churn-run-summary", "type": "markdown", "description": "Headline numbers"},
            {"key": "churn-top-features", "type": "table", "description": "Feature importance"},
        ])


def details_with(runs):
    return collect_details(FakeClient(runs))


def test_collects_the_six_details():
    runs = [run(i) for i in range(6)] + [run(9, "FAILED", 1.0)]
    d = details_with(runs)
    assert d.flow_name == "churn-pipeline"
    assert d.deployment_name == "churn-pipeline-every-2-min"
    assert d.interval_seconds == 120
    assert d.deployment_status == "READY"
    assert len(d.runs) == 7 and d.runs[0].state == "COMPLETED" and d.runs[0].duration_s == 6.5
    assert d.success_rate == 6 / 7
    assert [t.name for t in d.latest_tasks][:2] == ["ingest", "quality"]
    assert d.latest_logs[1].level == "WARNING"
    assert {a.key for a in d.latest_artifacts} == {"churn-run-summary", "churn-top-features"}
    assert len(d.calls) >= 7 and all(c.status_code == 200 for c in d.calls)


def test_console_shows_each_detail_and_call_table():
    text = render_console(details_with([run(i) for i in range(5)]))
    for expected in ["churn-pipeline-every-2-min", "every 120 s", "100%", "churn-run-summary", "ingest: 1750", "POST /flow_runs/filter", "200"]:
        assert expected in text, expected


def test_html_is_self_contained_and_has_every_detail(tmp_path):
    path = render_html(details_with([run(i) for i in range(5)]), tmp_path / "details.html")
    html = path.read_text(encoding="utf-8")
    for expected in ["churn-pipeline", "churn-pipeline-every-2-min", "120", "Completed", "churn-top-features", "ingest: 1750", "/logs/filter", "200"]:
        assert expected in html, expected
    assert not re.search(r"""(src|href)=["']https?://""", html), "no external resources"


def test_zero_runs_renders_no_runs_yet(tmp_path):
    d = details_with([])
    assert d.runs == [] and d.success_rate is None
    assert "no runs yet" in render_console(d)
    assert "no runs yet" in render_html(d, tmp_path / "d.html").read_text(encoding="utf-8")


def test_html_escapes_log_text(tmp_path):
    client = FakeClient([run(1)])
    original = client.list_logs
    client.list_logs = lambda *a, **k: (original(*a, **k), client._ok("POST", "/logs/filter", [{"level": 20, "message": "<script>x</script>", "timestamp": "t"}]))[1]
    html = render_html(collect_details(client), tmp_path / "d.html").read_text(encoding="utf-8")
    assert "<script>x</script>" not in html
