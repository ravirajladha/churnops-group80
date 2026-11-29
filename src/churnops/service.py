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


class RunSummary(BaseModel):
    run_id: str
    started_at: str | None = None
    finished_at: str | None = None
    rows_in: int | None = None
    rows_out: int | None = None
    quality_passed: bool | None = None
    model_metrics: dict[str, Any] | None = None


class RunList(BaseModel):
    count: int
    runs: list[RunSummary]


class Health(BaseModel):
    status: str
    dataset: str
    finished_runs: int
    model_available: bool


class DeploymentInfo(BaseModel):
    id: str | None = None
    name: str | None = None
    interval_seconds: float | None = None
    paused: bool | None = None


class FlowRunInfo(BaseModel):
    name: str | None = None
    state: str | None = None
    start_time: str | None = None
    duration_seconds: float | None = None


class PipelineStatus(BaseModel):
    deployment: DeploymentInfo | None
    recent_runs: list[FlowRunInfo]
    success_rate: float | None


class PredictionOut(BaseModel):
    churn_probability: float = Field(ge=0, le=1)
    churn: bool


class PredictResponse(BaseModel):
    run_id: str
    model: str | None = None
    predictions: list[PredictionOut]


def _customer_model(cfg: PipelineConfig) -> type[BaseModel]:
    """Request schema built from the config: numeric columns are numbers, the rest text.

    Every field is optional (a missing value is filled exactly like in training); unknown fields
    are rejected so a typo in a column name is a 422, not a silent wrong prediction.
    """
    fields: dict[str, Any] = {}
    for column in cfg.dataset.numeric:
        fields[column] = (float | None, None)
    for column in cfg.dataset.categorical:
        fields[column] = (str | int | None, None)
    example = {c: TELCO_EXAMPLE[c] for c in fields if c in TELCO_EXAMPLE}
    extra = {"examples": [example]} if len(example) == len(fields) else None
    return create_model(
        "Customer",
        __config__=ConfigDict(extra="forbid", json_schema_extra=extra),
        **fields,
    )


def _read_manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / MANIFEST).read_text(encoding="utf-8"))


def _summary(manifest: dict) -> RunSummary:
    return RunSummary(**{k: manifest.get(k) for k in RunSummary.model_fields})


def create_app(cfg: PipelineConfig, client_factory: Callable[[], Any] | None = None) -> FastAPI:
    app = FastAPI(
        title="ChurnOps API",
        version="1.0",
        description="Telecom churn pipeline: run history, pipeline status from Prefect Cloud, and churn predictions.",
    )
    Customer = _customer_model(cfg)
    PredictRequest = create_model(
        "PredictRequest",
        customers=(list[Customer], Field(min_length=1, max_length=1000)),
    )
    model_cache: dict[str, Any] = {}

    def runs_newest_first() -> list[Path]:
        return list(reversed(finished_runs(cfg.artifacts_dir)))

    def latest_model() -> tuple[str, Any] | None:
        for run_dir in runs_newest_first():
            path = run_dir / "model.joblib"
            if path.is_file():
                if run_dir.name not in model_cache:
                    import joblib

                    model_cache.clear()  # keep only the newest model in memory
                    model_cache[run_dir.name] = joblib.load(path)
                return run_dir.name, model_cache[run_dir.name]
        return None

    @app.get("/health", response_model=Health, tags=["service"])
    def health() -> Health:
        runs = runs_newest_first()
        return Health(
            status="ok",
            dataset=cfg.dataset.name,
            finished_runs=len(runs),
            model_available=any((r / "model.joblib").is_file() for r in runs),
        )

    @app.get("/runs", response_model=RunList, tags=["runs"])
    def list_runs(limit: int = Query(10, ge=1, le=200)) -> RunList:
        runs = [_summary(_read_manifest(r)) for r in runs_newest_first()[:limit]]
        return RunList(count=len(runs), runs=runs)

    @app.get("/runs/latest", response_model=dict, tags=["runs"])
    def latest_run() -> dict:
        runs = runs_newest_first()
        if not runs:
            raise HTTPException(status_code=404, detail="no finished runs yet")
        return _read_manifest(runs[0])

    @app.get("/runs/{run_id}", response_model=dict, tags=["runs"])
    def get_run(run_id: str) -> dict:
        if not RUN_ID.match(run_id):
            raise HTTPException(status_code=404, detail=f"run '{run_id}' not found")
        run_dir = cfg.artifacts_dir / "runs" / run_id
        if not (run_dir / MANIFEST).is_file():
            raise HTTPException(status_code=404, detail=f"run '{run_id}' not found")
        return _read_manifest(run_dir)

    @app.get("/pipeline/status", response_model=PipelineStatus, tags=["pipeline"])
    def pipeline_status(limit: int = Query(10, ge=1, le=50)) -> PipelineStatus:
        client = client_factory() if client_factory else None
        if client is None:
            raise HTTPException(status_code=503, detail="Prefect Cloud is not configured (PREFECT_API_KEY / account / workspace missing)")
        try:
            deployments = client.list_deployments().data or []
            wanted = [d for d in deployments if d.get("name") == cfg.schedule.deployment_name] or deployments
            deployment = wanted[0] if wanted else None
            runs = client.list_flow_runs(limit, deployment_id=deployment.get("id") if deployment else None).data or []
        except Exception as error:  # the client never puts the key in its errors
            code = getattr(error, "status_code", None)
            reason = f"Prefect Cloud answered {code}" if code else f"Prefect Cloud unreachable ({type(error).__name__})"
            raise HTTPException(status_code=502, detail=reason) from None

        info = None
        if deployment:
            schedules = deployment.get("schedules") or []
            interval = next((s.get("schedule", {}).get("interval") for s in schedules if s.get("schedule", {}).get("interval")), None)
            info = DeploymentInfo(id=deployment.get("id"), name=deployment.get("name"), interval_seconds=interval, paused=deployment.get("paused"))
        recent = [
            FlowRunInfo(name=r.get("name"), state=r.get("state_type"), start_time=r.get("start_time"), duration_seconds=r.get("total_run_time"))
            for r in runs
        ]
        finished = [r for r in recent if r.state in {"COMPLETED", "FAILED", "CRASHED"}]
        rate = sum(r.state == "COMPLETED" for r in finished) / len(finished) if finished else None
        return PipelineStatus(deployment=info, recent_runs=recent, success_rate=rate)

    @app.post("/predict", response_model=PredictResponse, tags=["model"])
    def predict_churn(request: PredictRequest) -> PredictResponse:  # type: ignore[valid-type]
        from churnops.train import predict

        found = latest_model()
        if found is None:
            raise HTTPException(status_code=409, detail="no trained model yet: run the pipeline first (churnops run-once)")
        run_id, bundle = found
        records = [c.model_dump() for c in request.customers]
        predictions = predict(bundle, records)
        return PredictResponse(
            run_id=run_id,
            model=getattr(bundle, "algorithm", None),
            predictions=[PredictionOut(churn_probability=p.churn_probability, churn=p.churn) for p in predictions],
        )

    return app
