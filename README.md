# ChurnOps

Assignment I for AIMLCZG549 (API-driven Cloud Native Solutions), **Group 80**: a telecom-churn data
pipeline that cleans the data, explores it and trains a churn model every 2 minutes on Prefect Cloud,
our own FastAPI service for predictions and pipeline status, and a client that reads the pipeline's
details back through the Prefect Cloud REST API.

Group members and their contributions are listed in the submitted report.

| Read this | For |
| --- | --- |
| `docs/JOURNEY.html` | Interactive guide to the whole assignment (open in a browser) |
| `docs/TEAM-START.html` | Team members: set up on your laptop and record your part of the video |
| `docs/SPEC.md` | The design: decisions, architecture, module contracts |
| `docs/RUNBOOK.md` | Running and monitoring the schedule on Prefect Cloud |
| `docs/API.md` | The Prefect Cloud REST calls we use, checked live |

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --only-binary=:all: -e ".[dev]"
.venv\Scripts\python.exe -m pytest
.venv\Scripts\churnops.exe doctor
```

Then connect your own free Prefect Cloud workspace (every member can, so anyone can run the full demo):
sign up at https://app.prefect.cloud, create an API key, copy `.env.example` to `.env` and fill in the
key and the two ids from the address bar, run `.venv\Scripts\prefect.exe cloud login -k <key>`, and
check `churnops doctor` shows all three as `set`. Details: `docs/RUNBOOK.md`; step by step with expected
output: `docs/TEAM-START.html`.

`--only-binary=:all:` matters on a Windows-on-ARM laptop: without it pip tries to compile
`cryptography` from source and fails. On Linux/macOS use `.venv/bin/...` and plain `pip install -e ".[dev]"`.

## Commands

| Command | What it does | Assignment step |
| --- | --- | --- |
| `churnops doctor` | Checks versions, config, dataset file and whether secrets are set (never prints them) | setup |
| `churnops fetch-data` | Downloads and verifies the dataset | 1.2 |
| `churnops run-once` | Runs the whole pipeline once as a Prefect flow run (`--local` skips Prefect) | 1.3, 1.4 |
| `churnops serve` | Serves the flow; Prefect Cloud triggers it every 2 minutes | 1.5 |
| `churnops api-report [--html PATH]` | Reads flow, deployment, runs, logs, artifacts through the Prefect REST API | 3.1, 3.2 |
| `churnops api-serve [--port 8000]` | Starts our FastAPI service; Swagger UI at `http://127.0.0.1:8000/docs` | own REST API |

Postman: import `postman/churnops.postman_collection.json` and a copy of
`postman/churnops.postman_environment.example.json` with your values (3.3).

## Layout

```
configs/pipeline.yaml   dataset contract, batch, schedule, model (the only place column names live)
src/churnops/           the package: ingest, quality, preprocess, eda, charts, train, flow, api/, service, cli
tests/                  unit and integration tests; no network, no cloud
docs/                   guide, spec, runbook, API notes, business note
postman/                API collection and environment template
.github/workflows/      CI: tests on every push and pull request
data/, artifacts/       downloaded data and per-run outputs (git-ignored)
```

## Secrets

Copy `.env.example` to `.env` and fill it in. `.env` is git-ignored. Keep the API key out of
screenshots and the demo video. CI needs no secrets: the tests never call Prefect Cloud.

