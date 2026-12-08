"""Display the application's details read through the Prefect Cloud REST API (assignment step 3.2).

Six details, more than the four the assignment asks for:
  1. the flow            2. the deployment and its schedule     3. recent flow runs (state, duration)
  4. success rate        5. the latest run's tasks and logs     6. the latest run's artifacts
plus, for 3.3, a table of every API call made: method, path, HTTP status, time.
"""

# ---------------------------------------------------------------
# IN PLAIN WORDS
# What this file does: asks Prefect Cloud's REST API about our pipeline (via api/client.py),
#   gathers the answers into one AppDetails object, then shows it either as text in the
#   terminal or as a small self-contained HTML page (handy for report screenshots).
# Where it fits: assignment step 3.2 (display application details through the API), plus the
#   call table for 3.3. Run by `churnops api-report [--html PATH]` in cli.py.
# Words to know:
#   flow = our pipeline job ("churn-pipeline"); deployment = that flow + its 2-minute schedule
#   flow run / task run = one execution of the flow / of one step inside it
#   artifact = a small report (markdown or table) a run attaches to the dashboard
#   state = a run's status word: COMPLETED, FAILED, CRASHED, RUNNING, CANCELLED
#   log level = a number Prefect stores for how serious a log line is (20 = INFO, 30 = WARNING...)
#   html.escape = turns < > & into safe text so data cannot break or inject into the page
# ---------------------------------------------------------------

from __future__ import annotations

import html
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

# Prefect sends log levels as numbers; this maps them to readable names.
LEVELS = {10: "DEBUG", 20: "INFO", 30: "WARNING", 40: "ERROR", 50: "CRITICAL"}
FLOW_NAME = "churn-pipeline"


# ---- Small read-only records (frozen dataclasses), one per kind of thing we show.

# One flow run: its name, state, start time and duration in seconds.
@dataclass(frozen=True)
class RunInfo:
    name: str
    state: str
    start_time: str | None
    duration_s: float | None


# One task run (one pipeline step) inside the latest flow run.
@dataclass(frozen=True)
class TaskInfo:
    name: str
    state: str
    duration_s: float | None


# One log line from the latest flow run.
@dataclass(frozen=True)
class LogLine:
    level: str
    message: str
    timestamp: str


# One artifact the latest run published (key, markdown/table, description).
@dataclass(frozen=True)
class ArtifactInfo:
    key: str
    type: str
    description: str


# One REST call we made: method, path, HTTP status and time (the 3.3 evidence table).
@dataclass(frozen=True)
class CallInfo:
    method: str
    path: str
    status_code: int
    elapsed_ms: float


# Everything the report shows, in one object. Starts empty; collect_details fills it in.
# field(default_factory=list) = give each new object its own fresh empty list.
@dataclass
class AppDetails:
    workspace_healthy: bool | None = None
    flow_name: str | None = None
    flow_id: str | None = None
    deployment_name: str | None = None
    deployment_status: str | None = None
    interval_seconds: int | None = None
    deployment_tags: list[str] = field(default_factory=list)
    runs: list[RunInfo] = field(default_factory=list)
    latest_tasks: list[TaskInfo] = field(default_factory=list)
    latest_logs: list[LogLine] = field(default_factory=list)
    latest_artifacts: list[ArtifactInfo] = field(default_factory=list)
    calls: list[CallInfo] = field(default_factory=list)
    # Stamp the time (UTC) when the object is created, so the report says when data was read.
    collected_at: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))

    # @property = read it like a field (d.success_rate) though it is computed each time.
    # Success rate = completed runs / finished runs; running ones are left out.
    @property
    def success_rate(self) -> float | None:
        finished = [r for r in self.runs if r.state in {"COMPLETED", "FAILED", "CRASHED"}]
        if not finished:
            return None
        return sum(r.state == "COMPLETED" for r in finished) / len(finished)

    # Average run time in seconds, ignoring runs with no duration yet.
    @property
    def mean_duration_s(self) -> float | None:
        values = [r.duration_s for r in self.runs if r.duration_s]
        return sum(values) / len(values) if values else None


# Turns "ingest-a1b" into "ingest" so the report shows plain step names.
def _task_name(raw: str) -> str:
    # Prefect names task runs "<task>-<3 hex>"
    return raw.rsplit("-", 1)[0] if "-" in raw else raw


# The main job: calls the REST API in order (health, flows, deployments, runs, then the latest
# run's tasks, logs and artifacts) and fills an AppDetails. `client` is a PrefectCloudClient.
def collect_details(client, runs: int = 10, log_lines: int = 50) -> AppDetails:
    d = AppDetails()
    # GET /health. `.data` is the decoded JSON body of the answer.
    d.workspace_healthy = bool(client.workspace_health().data)

    # POST /flows/filter. `or []` = use an empty list if the answer was empty/None.
    flows = client.list_flows().data or []
    # Find our flow by name; if absent, take the first flow; if no flows at all, None.
    flow = next((f for f in flows if f.get("name") == FLOW_NAME), flows[0] if flows else None)
    if flow:
        d.flow_name, d.flow_id = flow["name"], flow["id"]

    # POST /deployments/filter, then pick the deployment that belongs to our flow.
    deployments = client.list_deployments().data or []
    deployment = next((x for x in deployments if x.get("flow_id") == d.flow_id), deployments[0] if deployments else None)
    if deployment:
        d.deployment_name = deployment.get("name")
        d.deployment_status = deployment.get("status")
        d.deployment_tags = list(deployment.get("tags") or [])
        # The schedule interval (120 s) is nested deep in the JSON; dig it out safely with .get().
        intervals = [(s.get("schedule") or {}).get("interval") for s in deployment.get("schedules") or []]
        intervals = [i for i in intervals if i]
        d.interval_seconds = int(intervals[0]) if intervals else None

    # POST /flow_runs/filter: recent runs of our deployment, newest first.
    raw_runs = client.list_flow_runs(runs, deployment_id=deployment.get("id") if deployment else None).data or []
    d.runs = [RunInfo(r.get("name", "?"), r.get("state_type", "?"), r.get("start_time"), r.get("total_run_time")) for r in raw_runs]

    # For the newest run only, also fetch its task runs, logs and artifacts (3 more calls).
    if raw_runs:
        latest = raw_runs[0]["id"]
        d.latest_tasks = [
            TaskInfo(_task_name(t.get("name", "?")), t.get("state_type", "?"), t.get("total_run_time"))
            for t in client.list_task_runs(latest).data or []
        ]
        d.latest_logs = [
            LogLine(LEVELS.get(line.get("level"), str(line.get("level"))), line.get("message", ""), line.get("timestamp", ""))
            for line in client.list_logs(latest, log_lines).data or []
        ]
        d.latest_artifacts = [
            ArtifactInfo(a.get("key") or "(no key)", a.get("type", "?"), a.get("description") or "")
            for a in client.list_artifacts(latest).data or []
        ]

    # Copy the client's call log (method, path, status, ms) for the evidence table.
    d.calls = [CallInfo(c.method, c.path, c.status_code, round(c.elapsed_ms, 1)) for c in client.calls]
    return d


# ---------------------------------------------------------------- console


# Success rate as text, e.g. "100%", or "n/a" when there are no finished runs.
def _fmt_rate(d: AppDetails) -> str:
    return "n/a (no runs yet)" if d.success_rate is None else f"{d.success_rate:.0%}"


# Builds the plain-text version for the terminal: the 6 numbered details plus the call table.
# Format codes like {x:10s} pad text to 10 characters so the columns line up.
def render_console(d: AppDetails) -> str:
    out = [f"ChurnOps application details (Prefect Cloud REST API, {d.collected_at})", ""]
    out.append(f"1. Flow:        {d.flow_name or 'not found'}  (id {d.flow_id or '-'})")
    schedule = f"every {d.interval_seconds} s" if d.interval_seconds else "no schedule"
    out.append(f"2. Deployment:  {d.deployment_name or 'not found'}  [{d.deployment_status or '-'}]  {schedule}  tags: {', '.join(d.deployment_tags) or '-'}")
    if not d.runs:
        out.append("3. Recent runs: no runs yet")
    else:
        out.append(f"3. Recent runs: {len(d.runs)}")
        for r in d.runs:
            took = f"{r.duration_s:.1f} s" if r.duration_s is not None else "-"
            out.append(f"     {(r.start_time or '-')[:19]:19s}  {r.state:10s}  {took:>8s}  {r.name}")
    mean = f", mean duration {d.mean_duration_s:.1f} s" if d.mean_duration_s else ""
    out.append(f"4. Success rate: {_fmt_rate(d)}{mean}")
    out.append(f"5. Latest run: {len(d.latest_tasks)} tasks ({', '.join(f'{t.name} {t.state}' for t in d.latest_tasks) or '-'})")
    for line in d.latest_logs:
        out.append(f"     {line.level:7s} {line.message[:110]}")
    out.append(f"6. Latest run artifacts: {', '.join(f'{a.key} ({a.type})' for a in d.latest_artifacts) or 'none'}")
    out += ["", "API calls made:"]
    for c in d.calls:
        out.append(f"     {c.method:4s} {c.path:22s} {c.status_code}  {c.elapsed_ms:7.1f} ms")
    return "\n".join(out)


# ---------------------------------------------------------------- html

# The page's stylesheet, kept inline so the HTML file works on its own (no external files).
_CSS = """
body{font:15px/1.5 'Segoe UI',system-ui,sans-serif;margin:0;background:#f6f7fb;color:#1d2433}
header{background:#1d2a4d;color:#fff;padding:20px 28px}header h1{margin:0;font-size:22px}header p{margin:4px 0 0;opacity:.85}
main{max-width:1000px;margin:0 auto;padding:20px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
.card{background:#fff;border:1px solid #e2e6ef;border-radius:10px;padding:14px 16px;margin:12px 0}
.k{color:#5b6478;font-size:13px}.v{font-size:22px;font-weight:700}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #e2e6ef}
th{background:#f0f2f7}code{background:#eef1f6;padding:1px 5px;border-radius:4px}
.ok{color:#1f9d63;font-weight:600}.bad{color:#d14343;font-weight:600}.warn{color:#c27c0e;font-weight:600}
"""


# Short helper: escape any value for safe HTML (None becomes an empty string).
def _e(value) -> str:
    return html.escape("" if value is None else str(value))


# Picks a CSS class (colour) for a state: green ok, red bad, amber for anything else.
def _state_cls(state: str) -> str:
    return "ok" if state == "COMPLETED" else "bad" if state in {"FAILED", "CRASHED"} else "warn"


# Builds the HTML page: first each table's rows as strings, then one big f-string for the page,
# then writes it to `out` and returns the path. Every value goes through _e() before it goes in.
def render_html(d: AppDetails, out: Path) -> Path:
    # "".join(...) glues one <tr> row per item; `or "<tr>..."` shows a placeholder row if empty.
    runs_rows = "".join(
        f"<tr><td>{_e((r.start_time or '-')[:19].replace('T', ' '))}</td><td>{_e(r.name)}</td>"
        f"<td class='{_state_cls(r.state)}'>{_e(r.state.title())}</td>"
        f"<td>{'-' if r.duration_s is None else f'{r.duration_s:.1f} s'}</td></tr>"
        for r in d.runs
    ) or "<tr><td colspan='4'>no runs yet</td></tr>"
    task_rows = "".join(
        f"<tr><td>{_e(t.name)}</td><td class='{_state_cls(t.state)}'>{_e(t.state.title())}</td>"
        f"<td>{'-' if t.duration_s is None else f'{t.duration_s:.2f} s'}</td></tr>"
        for t in d.latest_tasks
    ) or "<tr><td colspan='3'>no runs yet</td></tr>"
    log_rows = "".join(
        f"<tr><td>{_e(line.timestamp[11:19])}</td><td class='{'warn' if line.level == 'WARNING' else 'bad' if line.level in ('ERROR', 'CRITICAL') else ''}'>{_e(line.level)}</td><td>{_e(line.message)}</td></tr>"
        for line in d.latest_logs
    ) or "<tr><td colspan='3'>no runs yet</td></tr>"
    artifact_rows = "".join(
        f"<tr><td><code>{_e(a.key)}</code></td><td>{_e(a.type)}</td><td>{_e(a.description)}</td></tr>" for a in d.latest_artifacts
    ) or "<tr><td colspan='3'>none</td></tr>"
    call_rows = "".join(
        f"<tr><td>{_e(c.method)}</td><td><code>{_e(c.path)}</code></td>"
        f"<td class='{'ok' if 200 <= c.status_code < 300 else 'bad'}'>{c.status_code}</td><td>{c.elapsed_ms:.0f} ms</td></tr>"
        for c in d.calls
    )
    schedule = f"every {d.interval_seconds} s" if d.interval_seconds else "no schedule"
    mean = f"{d.mean_duration_s:.1f} s" if d.mean_duration_s else "-"
    # The whole page as one f-string; {...} parts are filled in from the values above.
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>ChurnOps application details</title><style>{_CSS}</style></head><body>
<header><h1>ChurnOps: application details from the Prefect Cloud REST API</h1>
<p>Group 80 · collected {_e(d.collected_at)} · workspace health: {'OK' if d.workspace_healthy else 'unknown'}</p></header><main>
<div class="grid">
<div class="card"><div class="k">1. Flow</div><div class="v">{_e(d.flow_name or 'not found')}</div><div class="k">id {_e(d.flow_id or '-')}</div></div>
<div class="card"><div class="k">2. Deployment and schedule</div><div class="v">{_e(schedule)}</div><div class="k">{_e(d.deployment_name or 'not found')} · {_e(d.deployment_status or '-')} · tags {_e(', '.join(d.deployment_tags) or '-')}</div></div>
<div class="card"><div class="k">4. Success rate (last {len(d.runs)} runs)</div><div class="v">{_e(_fmt_rate(d))}</div><div class="k">mean duration {_e(mean)}</div></div>
</div>
<div class="card"><h3>3. Recent flow runs</h3><table><tr><th>Started (UTC)</th><th>Run</th><th>State</th><th>Duration</th></tr>{runs_rows}</table></div>
<div class="card"><h3>5. Latest run: tasks</h3><table><tr><th>Task</th><th>State</th><th>Duration</th></tr>{task_rows}</table>
<h3>5. Latest run: logs</h3><table><tr><th>Time</th><th>Level</th><th>Message</th></tr>{log_rows}</table></div>
<div class="card"><h3>6. Latest run: artifacts</h3><table><tr><th>Key</th><th>Type</th><th>Description</th></tr>{artifact_rows}</table></div>
<div class="card"><h3>API calls made for this page (evidence for 3.3)</h3><table><tr><th>Method</th><th>Path</th><th>Status</th><th>Time</th></tr>{call_rows}</table>
<p class="k">Base URL: https://api.prefect.cloud/api/accounts/&lt;account&gt;/workspaces/&lt;workspace&gt; · Authorization: Bearer &lt;API key, not shown&gt;</p></div>
</main></body></html>"""
    # Make sure the target folder exists, then write the file as UTF-8.
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out
