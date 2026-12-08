"""DataOps (assignment step 1.5): the pipeline as a Prefect flow, served on a 2-minute schedule.

This is the only pipeline file that imports Prefect. Each task calls one plain function from the
core modules and logs the same summary line `run-once` prints, so the Prefect Cloud dashboard shows
per-task state, logs and the run's headline numbers.

    flow       = churn_pipeline()                  (one run of everything)
    tasks      = ingest, quality, preprocess, eda, charts, train, publish
    deployment = churn_pipeline.serve(interval=120) (Prefect Cloud triggers it every 2 minutes)
"""

# ---------------------------------------------------------------
# IN PLAIN WORDS
# What this file does: wraps each pipeline step (ingest, quality, clean, EDA, charts, train,
#   publish) in a Prefect "task", chains them into one "flow", and serves that flow so it
#   runs every 2 minutes. Think: Prefect Cloud = alarm clock + logbook; our laptop does the work.
# Where it fits: assignment step 1.5 (DataOps). Called by `churnops run-once` (one run) and
#   `churnops serve` (the 2-minute schedule), both in cli.py.
# Words to know:
#   flow = the whole job, one function that calls the steps in order (like a main() / a request handler)
#   task = one step inside a flow; Prefect records its state (Completed/Failed), logs and timing
#   flow run / task run = one execution of a flow / task (like one request hitting an endpoint)
#   decorator (@task, @flow) = a label above a function that wraps it with extra behaviour
#   retry = Prefect calls the task again if it raises an error (retries=2 means up to 3 tries)
#   cache policy = rule for reusing an old task result instead of re-running; we switch it off
#   get_run_logger = Prefect's logger; its lines show in the run's "Logs" tab on the dashboard
#   artifact = a small report (markdown or table) attached to a run, shown on the dashboard
#   serve / deployment = register the flow with Prefect Cloud plus a schedule, then wait and
#     run each scheduled run on this machine (like a cron job whose timetable lives in the cloud)
# ---------------------------------------------------------------

from __future__ import annotations

import json

# Prefect building blocks: @flow / @task decorators, the run logger, and dashboard artifacts.
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact, create_table_artifact
from prefect.cache_policies import NO_CACHE

# Our own plain-Python modules: the summary lines, the config, and the per-run output folder.
from churnops import pipeline
from churnops.config import PipelineConfig, load_config
from churnops.runs import RunContext, count_runs, new_run_id

# DataFrames are passed between tasks in memory; caching would try to hash them, so it is off.
# STEP is a shared settings dict; `**STEP` below spreads it into each @task(...) as cache_policy=NO_CACHE.
STEP = {"cache_policy": NO_CACHE}


# Step 1: load the CSV (this run's batch of rows) and save a small JSON record of what was read.
# retries=2, retry_delay_seconds=5: if it fails, Prefect waits 5 s and tries again, up to 3 tries total.
@task(name="ingest", retries=2, retry_delay_seconds=5, **STEP)
def ingest_task(cfg: PipelineConfig, run_index: int, run: RunContext):
    """Retried: a download can fail for a moment (network blip). A bad file fails all 3 attempts."""
    # Imported inside the function so the heavy module loads only when the task actually runs.
    from churnops.ingest import ingest

    # `df, result = ...` unpacks two return values: the table (DataFrame) and a summary object.
    df, result = ingest(cfg, run_index=run_index)
    run.save_json("ingest", result)
    # This line appears in the run's Logs tab on Prefect Cloud.
    get_run_logger().info(pipeline.ingest_line(result))
    return df


# Step 2: run the data quality checks (missing columns, nulls, ranges...) and log each result.
# No retries here: a broken data contract will not fix itself by trying again.
@task(name="quality", **STEP)
def quality_task(df, cfg: PipelineConfig, run: RunContext):
    """Not retried: a missing column (DataContractError) is permanent; retrying cannot fix it."""
    from churnops.quality import check_quality

    logger = get_run_logger()
    report = check_quality(df, cfg)
    run.save_json("quality", report)
    for check in report.checks:
        # Picks logger.info for a pass and logger.warning for a fail, then calls it with the message.
        (logger.info if check.passed else logger.warning)(f"check {check.name} [{check.gate}]: {'ok' if check.passed else 'FAILED'} - {check.detail}")
    logger.info(pipeline.quality_line(report))
    return report


# Step 3: clean the data (drop duplicates, fill missing values, cap outliers).
@task(name="preprocess", **STEP)
def preprocess_task(df, cfg: PipelineConfig, run: RunContext):
    from churnops.preprocess import run_preprocess

    # `_scaled` starts with "_" = "we get this value back but do not use it here".
    clean, _scaled, result = run_preprocess(df, cfg)
    run.save_json("preprocess", result)
    logger = get_run_logger()
    logger.info(pipeline.preprocess_line(result))
    # Logs the value used to fill each column's blanks, e.g. "TotalCharges=1397.475".
    logger.info("fill values: " + ", ".join(f"{c}={v:.3f}" for c, v in result.fill_values.items()))
    # Returning two values; the flow receives them as `clean, prep`.
    return clean, result


# Step 4: exploratory data analysis (EDA) = basic stats such as churn rate and top features.
@task(name="eda", **STEP)
def eda_task(clean, cfg: PipelineConfig, run: RunContext):
    from churnops.eda import run_eda

    result = run_eda(clean, cfg)
    run.save_json("eda", result)
    get_run_logger().info(pipeline.eda_line(result))
    return result


# Step 5: draw the charts and save each one as an image file in this run's folder.
@task(name="charts", **STEP)
def charts_task(clean, cfg: PipelineConfig, eda, run: RunContext) -> list[str]:
    from churnops.charts import all_charts

    names = []
    # all_charts returns a dict {chart name: figure}; .items() walks it as (key, value) pairs.
    for name, figure in all_charts(clean, cfg, eda).items():
        names.append(run.save_figure(name, figure).name)
    get_run_logger().info(f"charts: {len(names)} written: {', '.join(names)}")
    return names


# Step 6: train the churn model, save its scores, and save the model file itself if one was trained.
@task(name="train", **STEP)
def train_task(clean, cfg: PipelineConfig, prep, run: RunContext):
    from churnops.charts import confusion_matrix_chart
    from churnops.train import train_model

    bundle, result = train_model(clean, cfg, prep)
    run.save_json("model", result)
    run.save_figure("confusion_matrix", confusion_matrix_chart(result.confusion_matrix))
    # bundle is None when training was skipped (e.g. only one class in the data).
    if bundle is not None:
        # joblib = Python's way to save a trained model to a file (model.joblib) for /predict later.
        run.save_joblib("model", bundle)
    get_run_logger().info(pipeline.model_line(result))
    return result


# Helper (not a task): builds the markdown text for the "churn-run-summary" dashboard artifact.
# It is just string building: a title plus a small markdown table, one row per step.
def _summary_markdown(run: RunContext, extra: dict, quality, prep, eda, trained) -> str:
    rows = [
        f"# Churn pipeline run `{run.run_id}`",
        "",
        "| Step | Result |",
        "| --- | --- |",
        f"| Ingest | {extra['rows_in']} rows (run index {extra['run_index']}) |",
        f"| Quality | {'passed' if quality.passed else 'FAILED: ' + ', '.join(c.name for c in quality.failed)} |",
        f"| Pre-process | {prep.rows_in} -> {prep.rows_out} rows, "
        f"{sum(m.count for c, m in prep.missing_before.items() if c in prep.fill_values)} values imputed, "
        f"{sum(o.capped for o in prep.outliers.values())} outliers capped |",
        f"| EDA | churn rate {eda.target_rate:.1%}; top features: {', '.join(extra['top_features']) or 'n/a'} |",
    ]
    if trained.skipped:
        rows.append(f"| Model | skipped: {trained.reason} |")
    else:
        m = trained.metrics
        rows.append(
            f"| Model | {trained.algorithm}: accuracy {m['accuracy']:.3f}, recall {m['recall']:.3f}, "
            f"precision {m['precision']:.3f}, ROC-AUC {m['roc_auc'] if m['roc_auc'] is None else round(m['roc_auc'], 3)} |"
        )
    rows += ["", f"Files in `artifacts/runs/{run.run_id}/`: {', '.join(sorted(run.files))}"]
    # Join the list of lines into one string separated by newlines.
    return "\n".join(rows)


# Step 7: write manifest.json (marks the run as finished) and push 4 artifacts to the dashboard.
@task(name="publish", **STEP)
def publish_task(run: RunContext, run_index: int, quality, prep, eda, trained) -> dict:
    """Write the manifest (marks the run finished) and publish artifacts to the dashboard."""
    extra = pipeline.manifest_extra(run_index, quality, prep, eda, trained)
    manifest_path = run.write_manifest(extra)

    # Artifacts: each `key` keeps its history across runs on the Prefect Cloud Artifacts page.
    create_markdown_artifact(
        key="churn-run-summary",
        markdown=_summary_markdown(run, extra, quality, prep, eda, trained),
        description="Headline numbers of this pipeline run",
    )
    # A table artifact takes a list of dicts: each dict is one row, its keys are the columns.
    create_table_artifact(
        key="churn-quality-checks",
        table=[c.to_dict() for c in quality.checks],
        description="Data quality gates for this run",
    )
    # enumerate() gives (position, item); `i + 1` turns 0-based positions into ranks 1, 2, 3...
    create_table_artifact(
        key="churn-top-features",
        table=[{"rank": i + 1, "feature": s.name, "importance": round(s.score, 4)} for i, s in enumerate(eda.feature_importance)],
        description="Feature importance (random forest)",
    )
    # Only publish model scores when a model was actually trained.
    if not trained.skipped:
        create_table_artifact(
            key="churn-model-metrics",
            table=[{"metric": k, "value": None if v is None else round(v, 4)} for k, v in trained.metrics.items() if not isinstance(v, list)],
            description=f"{trained.algorithm} on a {trained.rows_test}-row hold-out set",
        )
    get_run_logger().info(f"published: manifest + 4 artifacts; run folder {run.dir}")
    # Read the manifest file back and return it as a dict: this becomes the flow's result.
    return json.loads(manifest_path.read_text(encoding="utf-8"))


# The flow: one full pipeline run. Calling each task function here makes Prefect record it as a
# task run. log_prints=True also sends any print() output to the dashboard logs.
@flow(name="churn-pipeline", log_prints=True)
def churn_pipeline(config_path: str | None = None) -> dict:
    """One full run: ingest -> quality -> preprocess -> eda -> charts -> train -> publish."""
    cfg = load_config(config_path)
    # run_index = how many runs already finished; it decides how many rows this run reads.
    run_index = count_runs(cfg.artifacts_dir)
    # RunContext = this run's output folder (artifacts/runs/<run_id>/) and helpers to save files.
    run = RunContext(run_id=new_run_id(), root=cfg.artifacts_dir)
    get_run_logger().info(f"run {run.run_id}: index {run_index}, batch mode {cfg.batch.mode}")

    # The steps in order; each one's output is passed as input to the next (a simple chain).
    df = ingest_task(cfg, run_index, run)
    quality = quality_task(df, cfg, run)
    clean, prep = preprocess_task(df, cfg, run)
    eda = eda_task(clean, cfg, run)
    charts_task(clean, cfg, eda, run)
    trained = train_task(clean, cfg, prep, run)
    return publish_task(run, run_index, quality, prep, eda, trained)


# `churnops serve` calls this: creates the 2-minute deployment on Prefect Cloud and then waits,
# running each scheduled run here on this laptop. The laptop must stay on for runs to happen.
def serve_pipeline(cfg: PipelineConfig) -> None:
    """Register the deployment with Prefect Cloud and keep running it every interval_seconds.

    Blocks until stopped (Ctrl+C). The work runs on this machine; Prefect Cloud does the schedule,
    the run history, the logs and the dashboard.
    """
    # with_options(name=...) = a copy of the flow with the name from the config.
    # .serve(...) = register deployment + schedule (interval in seconds, 120 = 2 min), then block.
    churn_pipeline.with_options(name=cfg.schedule.flow_name).serve(
        name=cfg.schedule.deployment_name,
        interval=cfg.schedule.interval_seconds,
        tags=list(cfg.schedule.tags),
        # limit=1 = at most one run at a time on this laptop. Without it, a backlog of late runs
        # (laptop was off) all start together and each one is a separate Python process.
        limit=1,
        description="Telecom churn pipeline: quality gates, pre-processing, EDA, charts and a churn model, every 2 minutes.",
    )
