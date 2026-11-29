# ChurnOps: architecture spec

Assignment I, AIMLCZG549 API-driven Cloud Native Solutions. Group assignment, 15 marks, 3 weeks.
The assignment text is in `../Assignment 1.pdf` (one folder up, git-ignored). This file is the design.
`PLAN.md` next to it is the task list. Read both before touching code.

## 1. What we are building

A cloud-orchestrated data pipeline for **telecom customer churn** that cleans the data, explores it and
trains a churn model, plus two API layers: our own **FastAPI service** (predictions, pipeline status,
run history, shown in Swagger and Postman) and a **client over the Prefect Cloud REST API** that reads
the pipeline's operational details back out of the cloud platform.

The design follows the assignment PDF **and** the professor's guidance in class (session 5, 28-Nov-2026,
notes in `../../session-notes/CS05 - DataOps, Prefect, GitHub Actions.md`): ingest a Kaggle-style CSV,
pre-process (duplicates, missing values, outliers, scaling, encoding, with before/after row counts),
EDA, train a model, artifacts + logs in an output folder, a REST API layer (GET/POST, Swagger /
Postman), Prefect dashboard. Code goes on GitHub. Every member uploads the same submission.

| Assignment step | Requirement | Where it lives |
| --- | --- | --- |
| 1.1 Business understanding | A data science business problem | `docs/BUSINESS.md` |
| 1.2 Data ingestion | Public dataset with enough records | `churnops/ingest.py`, `configs/pipeline.yaml` |
| 1.3 Pre-processing | Summary stats, dtypes, missing check, numeric imputation, normalisation (+ duplicates and outliers, from class) | `churnops/preprocess.py` |
| 1.4 EDA | Correlations, numeric/categorical association, binning, encoding, feature importance, univariate + bivariate charts | `churnops/eda.py`, `churnops/charts.py` |
| (class) Model | Train a model (linear/logistic regression or random forest) | `churnops/train.py` |
| 1.5 DataOps | Automate 1.3 + 1.4, run every 2 minutes, log everything, show on a cloud dashboard | `churnops/flow.py` on Prefect Cloud |
| 3.1 Retrieve details | Built-in APIs for flow, deployment, etc. | `churnops/api/client.py` |
| 3.2 Display details | At least four application details | `churnops/api/report.py` |
| 3.3 Test + document | API client, status codes, screenshots | `postman/`, `docs/report/` |
| (class) REST API layer | Own GET/POST endpoints (prediction, pipeline status, history), Swagger / Postman | `churnops/service.py` |
| (class) Code + CI | Source on GitHub; GitHub Actions runs the tests | `.github/workflows/ci.yaml` |
| Submission a | Report with screenshots and per-member contribution | `docs/report/` |
| Submission b | Demo video | `docs/report/VIDEO_SCRIPT.md` |

## 2. Decisions (and what would change them)

| # | Decision | Why | Revisit if |
| --- | --- | --- | --- |
| D1 | Orchestrator = **Prefect 3 + Prefect Cloud** (free Hobby tier) | The assignment's words "flow", "deployment", "built-in APIs", "cloud dashboard" are Prefect's own terms. Verified: `prefect==3.9.5` installs and runs on this machine. | The professor names a different tool. Only `flow.py` and `api/` change; the core modules do not import Prefect. |
| D2 | Dataset = **Telco Customer Churn** (7,043 rows, 21 columns, 11 blank `TotalCharges`) | Numeric + categorical columns, real missing values to impute, a clear target for feature importance. Downloadable without an account. | The group picks another dataset. Then only `configs/pipeline.yaml` and `docs/BUSINESS.md` change (see D4). |
| D3 | The flow runs with `flow.serve()` on our own machine; Prefect Cloud does scheduling, logs and the dashboard | No Docker, no cloud VM, no work pool to pay for. One command starts it. | We want it running unattended: move the same command to a small VM or a Prefect managed work pool (Phase 6). |
| D4 | **Config-driven, dataset-agnostic core.** Column roles (id, target, numeric, categorical), bins and thresholds are in `configs/pipeline.yaml`, never hard-coded | Swapping the dataset is a config edit. Tests can use a tiny synthetic frame. | Never. |
| D5 | **Pure core, thin orchestration.** `ingest`, `quality`, `preprocess`, `eda`, `charts` are plain functions: DataFrame in, result object out, no Prefect import, no global state | Unit-testable in milliseconds; portable to Airflow or a notebook; the orchestration layer stays about 100 lines. | Never. |
| D6 | **Every run is a folder**: `artifacts/runs/<run_id>/` with `metrics.json`, `preprocess.json`, `eda.json`, charts as PNG, and `manifest.json` listing them | Reproducible evidence for the report; later runs can be compared for drift. | Never. |
| D7 | **Growing-batch simulation.** Run *n* ingests the first `min(rows, base + n * step)` rows, so a pipeline that fires every 2 minutes shows data arriving and metrics moving | Running the same static file 100 times gives a dull dashboard and nothing to monitor. `batch.mode: full` turns it off. | The grader wants the full dataset every run: set `batch.mode: full`. |
| D8 | Results are published to the dashboard as **Prefect artifacts** (markdown summary, tables, chart images) as well as log lines | "Display on a cloud dashboard" is then more than a wall of text. | Artifact API changes; logging alone still satisfies 1.5. |
| D9 | API layer = our own small **typed client over the Prefect Cloud REST API** with `httpx`, not the Prefect Python SDK | The marks are for using the REST APIs and showing HTTP status codes; the same calls go straight into Postman. | Never. |
| D11 | Pre-processing also **drops duplicate rows** (exact duplicates and repeated ids) and **caps outliers** (IQR clip, factor 1.5), and records rows in and rows out | The professor listed duplicates and outliers explicitly and wants the cleaning numbers in the report. Capping keeps rows instead of silently shrinking a growing batch. | `preprocess.outliers: none` turns capping off. |
| D12 | **Model = logistic regression** (class-weighted), trained per run on the encoded, normalised frame; random forest scores are already in EDA. Hold-out 20 %, stratified; metrics: accuracy, precision, recall, F1, ROC-AUC. Saved as `model.joblib` in the run folder | Simple, explainable, quick enough for a 2-minute schedule. Recall on churners matters more than accuracy (73 % of customers stay). | The grader wants a different algorithm: `model.algorithm: random_forest`. |
| D13 | **Own REST service = FastAPI** (`churnops api-serve`), reading run folders and the Prefect client. Swagger at `/docs` | The professor's reference report shows Swagger and POST + GET evidence. Reading the run folder keeps it independent of Prefect. | Never. |
| D14 | **CI = GitHub Actions** running `pytest` on push and pull request, in the group's GitHub repo | The course's CI/CD story is GitHub, then Actions, then Prefect Cloud. Tests need no secrets, so CI needs none. | Group wants the flow triggered from CI too: add a `prefect deployment run` step with `secrets.PREFECT_API_KEY`. |
| D10 | Secrets only in `.env` (git-ignored), read by `pydantic-settings`. `.env.example` lists the names | API keys must never reach git, the report or the video. | Never. |

## 3. Architecture

```
            configs/pipeline.yaml
                    |
                    v
 data/raw/*.csv -> ingest -> quality -> preprocess -> eda -> charts -> train
 (public CSV)        |          |           |          |        |        |
                     +----------+-----------+----------+--------+--------+
                                    |
                 artifacts/runs/<run_id>/  (json + png + manifest)
                                    |
     churnops/flow.py  (Prefect tasks wrap the functions above)
                                    |  flow.serve(interval=120)
                                    v
            Prefect Cloud: schedule, flow runs, logs, artifacts
                                    |
                     Prefect Cloud REST API (Bearer key)
                                    |
        churnops/api/client.py -> report.py -> console table + HTML page
                                    |
        churnops/service.py (FastAPI): /health, /runs, /runs/latest,
           /pipeline/status (via client), POST /predict (latest model)
                                    |
                     Swagger /docs + Postman collection
```

Layers, from inside out. A layer may import only from layers above it in this list:

1. `config.py`, `settings.py`, `runs.py`: configuration, secrets, run folder.
2. `ingest.py`, `quality.py`, `preprocess.py`, `eda.py`, `charts.py`, `train.py`: pure data functions.
3. `flow.py`: Prefect tasks and the flow. The only pipeline file that imports `prefect`.
4. `api/client.py`, `api/report.py`: REST client and display. Imports `httpx`, never `prefect`.
   `service.py`: FastAPI app over run folders + the client. Never imports `prefect`.
5. `cli.py`: the single entry point for humans.

## 4. Module contracts

Types are in `churnops/config.py` and `churnops/runs.py` unless noted. All result objects are
frozen dataclasses with a `to_dict()` that returns JSON-safe values (no numpy types, no NaN: use `None`).

### `config.py`
- `load_config(path: Path | None = None) -> PipelineConfig`. Default path is `configs/pipeline.yaml`
  at the project root. Raises `ConfigError` with the offending key on a bad file.
- `PipelineConfig` (pydantic): `dataset: DatasetConfig`, `batch: BatchConfig`,
  `preprocess: PreprocessConfig`, `eda: EdaConfig`, `schedule: ScheduleConfig`, `paths: PathsConfig`.
- `DatasetConfig`: `name`, `url`, `filename`, `sha256 | None`, `id_column | None`, `target`,
  `positive_label`, `numeric: list[str]`, `categorical: list[str]`, `min_rows: int`.
- `BatchConfig`: `mode: Literal["full", "growing"]`, `base_rows`, `step_rows`.
- `PreprocessConfig`: `impute: Literal["median", "mean"]`, `normalise: Literal["minmax", "zscore"]`,
  `outliers: Literal["iqr_clip", "none"] = "iqr_clip"`, `iqr_factor: float = 1.5`.
- `ModelConfig` (`model:` section, added in Phase 2): `algorithm: Literal["logistic_regression", "random_forest"]`,
  `test_size: float = 0.2`, `random_state: int`.
- `EdaConfig`: `bins: dict[str, BinSpec]` (`edges`, `labels`), `top_k_features: int`,
  `importance: Literal["random_forest", "mutual_info"]`, `random_state: int`.
- `ScheduleConfig`: `interval_seconds: int = 120`, `deployment_name`, `flow_name`, `tags`.
- `PathsConfig`: `raw_dir`, `artifacts_dir` (relative to project root).

### `settings.py`
- `Settings` (pydantic-settings, reads `.env`): `prefect_api_key: SecretStr | None`,
  `prefect_account_id: str | None`, `prefect_workspace_id: str | None`.
- `Settings.api_base_url -> str`:
  `https://api.prefect.cloud/api/accounts/{account_id}/workspaces/{workspace_id}`.
  Raises `SettingsError` naming the missing variable.

### `runs.py`
- `new_run_id(now: datetime | None = None) -> str`: UTC, `YYYYMMDDTHHMMSSZ-<4 hex>`.
- `RunContext(run_id, root: Path)`: `dir`, `save_json(name, obj) -> Path`,
  `save_figure(name, fig) -> Path` (closes the figure), `write_manifest() -> Path`.
- `count_runs(artifacts_dir) -> int`: number of finished runs, used by the growing batch.

### `ingest.py`
- `ensure_dataset(cfg) -> Path`: download once to `raw_dir`, verify `sha256` when set.
- `load_raw(path, cfg) -> pd.DataFrame`: reads as-is; blank strings in numeric columns become NaN.
- `select_batch(df, cfg, run_index: int) -> pd.DataFrame`.
- `IngestResult`: `rows`, `columns`, `source`, `sha256`, `batch_mode`, `run_index`.

### `quality.py` (monitoring)
- `check_quality(df, cfg) -> QualityReport`: schema (all configured columns present), row count
  against `min_rows` (skipped in growing mode until reached), duplicate ids, missing % per column,
  target class balance. `QualityReport.passed: bool`, `checks: list[Check]` (`name`, `passed`, `detail`).
- A missing configured column is a hard failure (`DataContractError`); everything else is a
  recorded warning so the run still completes and shows on the dashboard.

### `preprocess.py` (1.3)
- `summary_statistics(df, cfg) -> dict`, `data_types(df) -> dict[str, str]`,
  `missing_values(df) -> dict[str, MissingInfo]`,
  `impute_numeric(df, cfg) -> tuple[pd.DataFrame, dict[str, float]]` (returns fill values used),
  `normalise(df, cfg) -> tuple[pd.DataFrame, dict[str, ScaleParams]]`,
  `drop_duplicates(df, cfg) -> tuple[pd.DataFrame, DuplicateInfo]` (exact duplicate rows, then repeated ids),
  `cap_outliers(df, cfg) -> tuple[pd.DataFrame, dict[str, OutlierInfo]]` (IQR clip: `lower`, `upper`, `capped`).
- `run_preprocess(df, cfg) -> tuple[pd.DataFrame, pd.DataFrame, PreprocessResult]`: returns the
  **clean** frame (deduplicated, imputed, capped; original units, for EDA and charts), the
  **scaled** frame (clean + normalised, for the model) and the result. Order: duplicates, impute,
  outliers, normalise. `PreprocessResult` carries `rows_in`, `rows_out`, duplicates, summary stats,
  dtypes, missing before and after, fill values, outliers, scale params. Never mutates its input.

### `eda.py` (1.4)
- `numeric_correlations(df, cfg) -> pd.DataFrame` (Pearson),
  `categorical_associations(df, cfg) -> dict[str, float]` (Cramér's V against the target),
  `numeric_target_association(df, cfg) -> dict[str, float]` (point-biserial),
  `bin_features(df, cfg) -> pd.DataFrame`, `encode_features(df, cfg) -> pd.DataFrame`
  (one-hot for multi-class, 0/1 for binary, target mapped with `positive_label`),
  `feature_importance(encoded, cfg) -> list[FeatureScore]`.
- `run_eda(df, cfg) -> EdaResult`.

### `charts.py` (1.4)
- `univariate_charts(df, cfg) -> dict[str, Figure]`, `bivariate_charts(df, cfg) -> dict[str, Figure]`,
  `correlation_heatmap(corr) -> Figure`, `importance_chart(scores) -> Figure`.
- Uses the `Agg` backend; never calls `plt.show()`.

### `train.py` (class: model)
- `train_model(clean, cfg, preprocess_result) -> tuple[ModelBundle | None, TrainResult]`: encodes,
  scales with the run's scale params, stratified split, fit, metrics (`accuracy`, `precision`,
  `recall`, `f1`, `roc_auc`, confusion matrix). With one target class or fewer than 10 rows of the
  minority class it returns `(None, TrainResult(skipped=True, reason=...))`.
- `ModelBundle`: model + fill values, caps, scale params and encoded column order, saved as
  `model.joblib`. `predict(bundle, records: list[dict]) -> list[Prediction]` applies that saved
  preprocessing to raw customer records, so `/predict` takes raw fields.

### `flow.py` (1.5)
- Tasks `ingest_task`, `quality_task`, `preprocess_task`, `eda_task`, `charts_task`, `train_task`, `publish_task`.
- `@flow(name=cfg.schedule.flow_name) churn_pipeline(config_path: str | None = None) -> dict`.
- Every task logs its headline numbers with `get_run_logger()`. `publish_task` creates the artifacts.
- `serve_pipeline(cfg)`: `churn_pipeline.serve(name=..., interval=cfg.schedule.interval_seconds, tags=...)`.

### `api/client.py` (3.1)
- `PrefectCloudClient(base_url, api_key, timeout=30)`: `list_flows()`, `get_flow(id)`,
  `list_deployments()`, `get_deployment(id)`, `list_flow_runs(limit, deployment_id=None)`,
  `get_flow_run(id)`, `list_logs(flow_run_id, limit)`, `list_artifacts(flow_run_id)`,
  `workspace_health()`.
- Every method returns `ApiResponse(status_code, elapsed_ms, method, url, data)`; a non-2xx raises
  `ApiError` carrying the same fields. Exact paths are confirmed against
  `https://app.prefect.cloud/api/docs` in Phase 4 before they are written into code.

### `api/report.py` (3.2)
- `collect_details(client) -> AppDetails`: flow, deployment + schedule, last N runs with state and
  duration, success rate, latest run's logs, latest run's artifacts. More than the required four.
- `render_console(details) -> str`, `render_html(details, out: Path) -> Path`.

### `service.py` (class: REST API layer)
- `create_app(cfg, client_factory=None) -> FastAPI`. Endpoints, all JSON, all with pydantic response models:
  `GET /health`, `GET /runs?limit=` (history from run folders), `GET /runs/latest` (manifest + headline
  metrics), `GET /runs/{run_id}` (404 if unknown), `GET /pipeline/status` (deployment + last runs via
  the Prefect client; 503 when no API key), `POST /predict` (body: list of raw customer records; 422 on
  a bad field, 409 when no model has been trained yet).

### `cli.py`
`churnops fetch-data | run-once | serve | api-report [--html PATH] | api-serve [--port 8000] | doctor`

## 5. Non-negotiables

- Python 3.12. Install with `pip install --only-binary=:all: -e ".[dev]"`. This laptop is Windows on
  ARM: without `--only-binary` pip tries to compile `cryptography` and fails.
- pandas 3: text columns have dtype `str`, not `object`. Select them with
  `df.select_dtypes(include="str")` or by the configured column lists, never `== object`.
- No secret in git, logs, screenshots or the video. `doctor` prints key *presence*, never the key.
- Core modules (layer 2) never import `prefect`. `api/` never imports `prefect`.
- Core functions never mutate the DataFrame they are given.
- `data/` and `artifacts/` are git-ignored. Evidence chosen for the report is copied into `docs/report/`.
- Tests never touch the network or Prefect Cloud. Flow tests use `prefect_test_harness`; API tests use
  `httpx.MockTransport`.

## 6. Roadmap

| Phase | Outcome | Assignment steps |
| --- | --- | --- |
| 0 Foundation | Project skeleton, config, settings, run folders, CLI shell, tests green | none (enabler) |
| 1 Data in | Dataset download, batch selection, quality checks, pre-processing | 1.1, 1.2, 1.3 |
| 2 Insight | EDA numbers, charts, churn model | 1.4 + class |
| 3 DataOps | Prefect flow, 2-minute schedule, logs and artifacts on Prefect Cloud | 1.5 |
| 4 API access | Prefect REST client, details report, own FastAPI service, Postman collection | 3.1, 3.2, 3.3 + class |
| 5 Submission | GitHub repo + Actions CI, report in the professor's layout, screenshots, contributions, video script | a, b + class |
| 6 Beyond (optional) | Drift between runs, container, unattended runs | none; groundwork for Assignment II |

Phases 1 to 5 are the graded scope. Phase 6 is only started when 1 to 5 are submitted or clearly safe.

## 7. What is deliberately not here yet

- No database: run folders and Prefect Cloud are the stores.
- No Docker before Phase 6: Docker is not installed on this machine and `serve()` does not need it.
- No model tuning: one baseline model with honest metrics is enough; the marks are for the pipeline.
- The details page (3.2) stays a static HTML file; FastAPI is for our own endpoints.
