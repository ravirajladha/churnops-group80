# Runbook: running ChurnOps on Prefect Cloud

All commands run in the project folder (`assignments/assignment-1`) on Windows.

## One-time setup

Every group member can do this with their own free account, so anyone can run the full demo.

0. Sign up at https://app.prefect.cloud (free tier). Note the two ids in the address bar:
   `app.prefect.cloud/account/<ACCOUNT_ID>/workspace/<WORKSPACE_ID>`. Create a key: profile menu →
   API keys → Create (starts with `pnu_`, shown once).
1. `.env` holds `PREFECT_API_KEY`, `PREFECT_ACCOUNT_ID`, `PREFECT_WORKSPACE_ID`, `PREFECT_API_URL`
   (copy `.env.example`; never commit or screenshot it).
2. Log the Prefect CLI in once: `.venv\Scripts\prefect.exe cloud login -k <key> --workspace "<account>/default"`.
3. Check: `.venv\Scripts\churnops.exe doctor` shows every variable as `set`.

## Start the schedule

```
.venv\Scripts\churnops.exe serve
```

- Registers (or updates) the deployment `churn-pipeline/churn-pipeline-every-2-min` with a 120-second
  interval schedule, then keeps running and executes each scheduled run on this machine.
- Prefect Cloud only orchestrates: it decides *when*, records state, logs and artifacts. The work runs
  wherever `serve` runs, so **the laptop must stay on and awake** while you want runs.
- One manual run that also shows on the dashboard: `.venv\Scripts\churnops.exe run-once`.
  Without Prefect at all: `run-once --local`.

## Stop

Press `Ctrl+C` in the `serve` window. Scheduled runs that come due while nothing is serving stay
`Scheduled` and then show as `Late`; that is expected, not a failure.

## What a healthy dashboard looks like

| Where (app.prefect.cloud) | What you should see |
| --- | --- |
| Deployments | `churn-pipeline-every-2-min`, schedule "Every 2 minutes", status Ready while `serve` runs |
| Runs | A new flow run every 2 minutes, all `Completed` (green) |
| A flow run → Task runs | 7 tasks: ingest, quality, preprocess, eda, charts, train, publish, all `Completed` |
| A flow run → Logs | One summary line per task: rows, quality checks, imputed values, top features, model metrics |
| A flow run → Artifacts / Artifacts page | `churn-run-summary` (markdown), `churn-quality-checks`, `churn-top-features`, `churn-model-metrics` (tables). Each key keeps its history across runs |

Growing batch: run *n* reads `1000 + 250 × n` rows, so the row count in the logs rises every run until
all 7,043 rows are used (about 50 minutes after the first run).

## Reading a failed run

1. Open the red flow run, then the task that failed (its name tells you the step).
2. Read its log. Typical causes:
   - **ingest** failed 3 times: the download failed or the file's sha256 does not match. Check the
     network, or the `dataset.sha256` in `configs/pipeline.yaml`.
   - **quality** failed with `DataContractError`: a configured column is missing from the file. Not
     retried, because retrying cannot fix it. Fix the data or `configs/pipeline.yaml`.
   - Failed quality *checks* (warnings) do not fail the run; they appear in the log and the
     `churn-quality-checks` table.
3. Reproduce locally with `churnops run-once --local`, which prints the same lines.

## Pause the schedule (maintenance)

- Dashboard: Deployments → `churn-pipeline-every-2-min` → toggle the schedule off (or Pause).
- Or simply stop `serve` (`Ctrl+C`).

## Housekeeping

- Run folders accumulate in `artifacts/runs/` (git-ignored). Delete old ones freely; the growing batch
  restarts from 1,000 rows when the folder is empty.
- The Prefect Cloud free tier keeps run history for a limited time; take report screenshots soon
  after a good stretch of runs.
