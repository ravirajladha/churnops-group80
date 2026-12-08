"""Our own REST API (FastAPI): run history, pipeline status and churn predictions.

    GET  /health            is the service up?
    GET  /runs?limit=        finished pipeline runs, newest first (from artifacts/runs/)
    GET  /runs/latest        the newest finished run
    GET  /runs/{run_id}      one run's manifest
    GET  /pipeline/status    deployment + recent flow runs, read from Prefect Cloud's REST API
    POST /predict            churn probability for raw customer records (latest trained model)

Swagger UI at /docs. This module never imports Prefect: run data comes from the run folders,
Prefect data through the injected REST client (`client_factory`).
"""

# ---------------------------------------------------------------
# IN PLAIN WORDS
# What this file does: builds our own small web API (like an Express app) with 6 endpoints:
#   health check, list/read past pipeline runs, live pipeline status from Prefect Cloud,
#   and a /predict endpoint that scores customers with the latest trained churn model.
# Where it fits: our own FastAPI service (extra, beyond the assignment). `churnops api-serve`
#   starts it; you call it from a browser, Swagger UI (/docs), Postman or curl.
# Words to know:
#   FastAPI = a Python web framework; you write functions, it turns them into HTTP endpoints
#   FastAPI route = `@app.get("/path")` above a function = "call this function for GET /path"
#   Pydantic model = a class that describes a JSON shape; FastAPI validates requests and
#     responses against it (like a TypeScript interface that is checked at runtime)
#   response_model = the Pydantic model the endpoint's JSON answer must match (also shown in /docs)
#   Query(...) = declares a ?query=parameter with a default and min/max limits
#   HTTPException = raise this to stop and answer with an HTTP error code + message
#   status codes used here: 404 = not found, 409 = conflict (no model trained yet),
#     422 = request body failed validation (FastAPI sends this automatically),
#     502 = Prefect Cloud gave a bad answer, 503 = Prefect Cloud is not configured
#   client_factory = a function that makes the Prefect REST client (api/client.py); passed in so
#     tests can hand in a fake one (dependency injection)
# ---------------------------------------------------------------

# No "from __future__ import annotations": FastAPI must see the real request model built in create_app.

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, create_model

from churnops.config import PipelineConfig
from churnops.runs import MANIFEST, finished_runs

# A regex for valid run ids like "20261130T101500Z-a1b2" (date T time Z - 4 hex characters).
RUN_ID = re.compile(r"^\d{8}T\d{6}Z-[0-9a-f]{4}$")

# A realistic Telco customer for the Swagger example (new, month-to-month, fibre, electronic check).
TELCO_EXAMPLE: dict[str, Any] = {
    "tenure": 2,
    "MonthlyCharges": 70.7,
    "TotalCharges": 151.65,
    "gender": "Female",
    "SeniorCitizen": "0",
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
}


# ---- Response shapes (Pydantic models). Each class = the JSON one endpoint sends back.
# `str | None = None` means "a string, or missing/null; null if not given".

# One row in the GET /runs list: a short summary of one finished pipeline run.
class RunSummary(BaseModel):
    run_id: str
    started_at: str | None = None
    finished_at: str | None = None
    rows_in: int | None = None
    rows_out: int | None = None
    quality_passed: bool | None = None
    model_metrics: dict[str, Any] | None = None


# The whole GET /runs answer: how many runs, plus the list.
class RunList(BaseModel):
    count: int
    runs: list[RunSummary]


# The GET /health answer: is the service up, and is there a trained model to predict with?
class Health(BaseModel):
    status: str
    dataset: str
    finished_runs: int
    model_available: bool


# The deployment part of GET /pipeline/status (name, schedule interval, paused or not).
class DeploymentInfo(BaseModel):
    id: str | None = None
    name: str | None = None
    interval_seconds: float | None = None
    paused: bool | None = None


# One recent flow run in GET /pipeline/status (its state, e.g. COMPLETED, and how long it took).
class FlowRunInfo(BaseModel):
    name: str | None = None
    state: str | None = None
    start_time: str | None = None
    duration_seconds: float | None = None


# The whole GET /pipeline/status answer.
class PipelineStatus(BaseModel):
    deployment: DeploymentInfo | None
    recent_runs: list[FlowRunInfo]
    success_rate: float | None


# One customer's prediction. Field(ge=0, le=1) = must be between 0 and 1 (it is a probability).
class PredictionOut(BaseModel):
    churn_probability: float = Field(ge=0, le=1)
    churn: bool


# The whole POST /predict answer: which run's model was used, and one prediction per customer.
class PredictResponse(BaseModel):
    run_id: str
    model: str | None = None
    predictions: list[PredictionOut]


# Builds the "Customer" request model on the fly from the column names in configs/pipeline.yaml,
# so the API's input fields always match the columns the model was trained on.
def _customer_model(cfg: PipelineConfig) -> type[BaseModel]:
    """Request schema built from the config: numeric columns are numbers, the rest text.

    Every field is optional (a missing value is filled exactly like in training); unknown fields
    are rejected so a typo in a column name is a 422, not a silent wrong prediction.
    """
    # Each entry is column name -> (allowed type, default value).
    fields: dict[str, Any] = {}
    for column in cfg.dataset.numeric:
        fields[column] = (float | None, None)
    for column in cfg.dataset.categorical:
        fields[column] = (str | int | None, None)
    # Use the sample customer as the Swagger example only if it covers every field.
    example = {c: TELCO_EXAMPLE[c] for c in fields if c in TELCO_EXAMPLE}
    extra = {"examples": [example]} if len(example) == len(fields) else None
    # create_model = make a Pydantic class at runtime; extra="forbid" rejects unknown fields (422).
    return create_model(
        "Customer",
        __config__=ConfigDict(extra="forbid", json_schema_extra=extra),
        **fields,
    )


# Reads one run's manifest.json from disk and returns it as a dict.
def _read_manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / MANIFEST).read_text(encoding="utf-8"))


# Picks just the RunSummary fields out of a full manifest (missing ones become None).
def _summary(manifest: dict) -> RunSummary:
    return RunSummary(**{k: manifest.get(k) for k in RunSummary.model_fields})


# The app factory: builds and returns the FastAPI app with all routes attached.
# A factory (instead of a global app) lets tests build an app with a test config and a fake client.
def create_app(cfg: PipelineConfig, client_factory: Callable[[], Any] | None = None) -> FastAPI:
    # These three values are the title, version and description shown at the top of Swagger UI (/docs).
    app = FastAPI(
        title="ChurnOps API",
        version="1.0",
        description="Telecom churn pipeline: run history, pipeline status from Prefect Cloud, and churn predictions.",
    )
    Customer = _customer_model(cfg)
    # The POST /predict body: {"customers": [ ... ]} with 1 to 1000 customers.
    PredictRequest = create_model(
        "PredictRequest",
        customers=(list[Customer], Field(min_length=1, max_length=1000)),
    )
    # Keeps the loaded model in memory so we do not read model.joblib from disk on every request.
    model_cache: dict[str, Any] = {}

    # Finished run folders, newest first (finished_runs gives them oldest first, so we reverse).
    def runs_newest_first() -> list[Path]:
        return list(reversed(finished_runs(cfg.artifacts_dir)))

    # Finds the newest run that saved a model.joblib and returns (run_id, model), or None if none.
    def latest_model() -> tuple[str, Any] | None:
        for run_dir in runs_newest_first():
            path = run_dir / "model.joblib"
            if path.is_file():
                # Load from disk only when this run's model is not already cached.
                if run_dir.name not in model_cache:
                    import joblib

                    model_cache.clear()  # keep only the newest model in memory
                    model_cache[run_dir.name] = joblib.load(path)
                return run_dir.name, model_cache[run_dir.name]
        return None

    # GET /health: a quick "is it alive?" check, plus how many runs exist and whether a model exists.
    # tags=[...] only groups the endpoint under a heading in Swagger UI.
    @app.get("/health", response_model=Health, tags=["service"])
    def health() -> Health:
        runs = runs_newest_first()
        return Health(
            status="ok",
            dataset=cfg.dataset.name,
            finished_runs=len(runs),
            model_available=any((r / "model.joblib").is_file() for r in runs),
        )

    # GET /runs?limit=10: summaries of the newest finished runs. limit must be 1-200, else 422.
    @app.get("/runs", response_model=RunList, tags=["runs"])
    def list_runs(limit: int = Query(10, ge=1, le=200)) -> RunList:
        runs = [_summary(_read_manifest(r)) for r in runs_newest_first()[:limit]]
        return RunList(count=len(runs), runs=runs)

    # GET /runs/latest: the full manifest of the newest run, or 404 if nothing has run yet.
    # Declared before /runs/{run_id} so "latest" is not mistaken for a run id.
    @app.get("/runs/latest", response_model=dict, tags=["runs"])
    def latest_run() -> dict:
        runs = runs_newest_first()
        if not runs:
            raise HTTPException(status_code=404, detail="no finished runs yet")
        return _read_manifest(runs[0])

    # GET /runs/{run_id}: one run's manifest. {run_id} in the path becomes the function argument.
    @app.get("/runs/{run_id}", response_model=dict, tags=["runs"])
    def get_run(run_id: str) -> dict:
        # Check the id's format first, so a value like "../secret" can never reach the file system.
        if not RUN_ID.match(run_id):
            raise HTTPException(status_code=404, detail=f"run '{run_id}' not found")
        run_dir = cfg.artifacts_dir / "runs" / run_id
        if not (run_dir / MANIFEST).is_file():
            raise HTTPException(status_code=404, detail=f"run '{run_id}' not found")
        return _read_manifest(run_dir)

    # GET /pipeline/status: asks Prefect Cloud's REST API (live) for our deployment and recent runs.
    @app.get("/pipeline/status", response_model=PipelineStatus, tags=["pipeline"])
    def pipeline_status(limit: int = Query(10, ge=1, le=50)) -> PipelineStatus:
        # No client means the Prefect key/ids are not set in .env: answer 503 (service unavailable).
        client = client_factory() if client_factory else None
        if client is None:
            raise HTTPException(status_code=503, detail="Prefect Cloud is not configured (PREFECT_API_KEY / account / workspace missing)")
        try:
            # Two REST calls: POST /deployments/filter, then POST /flow_runs/filter.
            deployments = client.list_deployments().data or []
            # Prefer our deployment by name; if not found, fall back to whatever deployments exist.
            wanted = [d for d in deployments if d.get("name") == cfg.schedule.deployment_name] or deployments
            deployment = wanted[0] if wanted else None
            runs = client.list_flow_runs(limit, deployment_id=deployment.get("id") if deployment else None).data or []
        except Exception as error:  # the client never puts the key in its errors
            # Error mapping: any Prefect failure becomes 502 Bad Gateway ("the server behind me failed").
            # getattr(..., None) reads error.status_code if it exists, else None (network errors).
            code = getattr(error, "status_code", None)
            reason = f"Prefect Cloud answered {code}" if code else f"Prefect Cloud unreachable ({type(error).__name__})"
            # `from None` hides the original traceback chain from the error.
            raise HTTPException(status_code=502, detail=reason) from None

        info = None
        if deployment:
            # Dig the schedule interval (120 seconds) out of Prefect's nested JSON.
            schedules = deployment.get("schedules") or []
            interval = next((s.get("schedule", {}).get("interval") for s in schedules if s.get("schedule", {}).get("interval")), None)
            info = DeploymentInfo(id=deployment.get("id"), name=deployment.get("name"), interval_seconds=interval, paused=deployment.get("paused"))
        # Rename Prefect's fields into our simpler response shape.
        recent = [
            FlowRunInfo(name=r.get("name"), state=r.get("state_type"), start_time=r.get("start_time"), duration_seconds=r.get("total_run_time"))
            for r in runs
        ]
        # Success rate = completed / finished runs (still-running ones are not counted).
        # sum() over True/False counts the Trues (True counts as 1).
        finished = [r for r in recent if r.state in {"COMPLETED", "FAILED", "CRASHED"}]
        rate = sum(r.state == "COMPLETED" for r in finished) / len(finished) if finished else None
        return PipelineStatus(deployment=info, recent_runs=recent, success_rate=rate)

    # POST /predict: JSON body of customers in, churn probability per customer out.
    # FastAPI validates the body against PredictRequest first; a bad body never reaches this code (422).
    @app.post("/predict", response_model=PredictResponse, tags=["model"])
    def predict_churn(request: PredictRequest) -> PredictResponse:  # type: ignore[valid-type]
        from churnops.train import predict

        found = latest_model()
        # 409 Conflict: the request is fine, but the server is not ready (no model trained yet).
        if found is None:
            raise HTTPException(status_code=409, detail="no trained model yet: run the pipeline first (churnops run-once)")
        run_id, bundle = found
        # model_dump() turns each Pydantic object back into a plain dict for the model.
        records = [c.model_dump() for c in request.customers]
        predictions = predict(bundle, records)
        return PredictResponse(
            run_id=run_id,
            model=getattr(bundle, "algorithm", None),
            predictions=[PredictionOut(churn_probability=p.churn_probability, churn=p.churn) for p in predictions],
        )

    return app
