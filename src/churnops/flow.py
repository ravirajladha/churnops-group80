"""DataOps (assignment step 1.5): the pipeline as a Prefect flow, served on a 2-minute schedule.

This is the only pipeline file that imports Prefect. Each task calls one plain function from the
core modules and logs the same summary line `run-once` prints, so the Prefect Cloud dashboard shows
per-task state, logs and the run's headline numbers.

    flow       = churn_pipeline()                  (one run of everything)
    tasks      = ingest, quality, preprocess, eda, charts, train, publish
    deployment = churn_pipeline.serve(interval=120) (Prefect Cloud triggers it every 2 minutes)
"""

from __future__ import annotations

import json

from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact, create_table_artifact
from prefect.cache_policies import NO_CACHE

from churnops import pipeline
from churnops.config import PipelineConfig, load_config
from churnops.runs import RunContext, count_runs, new_run_id

# DataFrames are passed between tasks in memory; caching would try to hash them, so it is off.
STEP = {"cache_policy": NO_CACHE}


@task(name="ingest", retries=2, retry_delay_seconds=5, **STEP)
def ingest_task(cfg: PipelineConfig, run_index: int, run: RunContext):
    """Retried: a download can fail for a moment (network blip). A bad file fails all 3 attempts."""
    from churnops.ingest import ingest

    df, result = ingest(cfg, run_index=run_index)
    run.save_json("ingest", result)
    get_run_logger().info(pipeline.ingest_line(result))
    return df


@task(name="quality", **STEP)
def quality_task(df, cfg: PipelineConfig, run: RunContext):
    """Not retried: a missing column (DataContractError) is permanent; retrying cannot fix it."""
    from churnops.quality import check_quality

    logger = get_run_logger()
    report = check_quality(df, cfg)
    run.save_json("quality", report)
    for check in report.checks:
        (logger.info if check.passed else logger.warning)(f"check {check.name} [{check.gate}]: {'ok' if check.passed else 'FAILED'} - {check.detail}")
    logger.info(pipeline.quality_line(report))
    return report


@task(name="preprocess", **STEP)
def preprocess_task(df, cfg: PipelineConfig, run: RunContext):
    from churnops.preprocess import run_preprocess

    clean, _scaled, result = run_preprocess(df, cfg)
    run.save_json("preprocess", result)
    logger = get_run_logger()
    logger.info(pipeline.preprocess_line(result))
    logger.info("fill values: " + ", ".join(f"{c}={v:.3f}" for c, v in result.fill_values.items()))
    return clean, result


@task(name="eda", **STEP)
def eda_task(clean, cfg: PipelineConfig, run: RunContext):
    from churnops.eda import run_eda

    result = run_eda(clean, cfg)
    run.save_json("eda", result)
    get_run_logger().info(pipeline.eda_line(result))
    return result


@task(name="charts", **STEP)
def charts_task(clean, cfg: PipelineConfig, eda, run: RunContext) -> list[str]:
    from churnops.charts import all_charts

    names = []
    for name, figure in all_charts(clean, cfg, eda).items():
        names.append(run.save_figure(name, figure).name)
    get_run_logger().info(f"charts: {len(names)} written: {', '.join(names)}")
    return names


@task(name="train", **STEP)
def train_task(clean, cfg: PipelineConfig, prep, run: RunContext):
    from churnops.train import train_model

    bundle, result = train_model(clean, cfg, prep)
    run.save_json("model", result)
    if bundle is not None:
        run.save_joblib("model", bundle)
    get_run_logger().info(pipeline.model_line(result))
    return result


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
    return "\n".join(rows)


@task(name="publish", **STEP)
def publish_task(run: RunContext, run_index: int, quality, prep, eda, trained) -> dict:
    """Write the manifest (marks the run finished) and publish artifacts to the dashboard."""
    extra = pipeline.manifest_extra(run_index, quality, prep, eda, trained)
    manifest_path = run.write_manifest(extra)

    create_markdown_artifact(
        key="churn-run-summary",
        markdown=_summary_markdown(run, extra, quality, prep, eda, trained),
        description="Headline numbers of this pipeline run",
    )
    create_table_artifact(
        key="churn-quality-checks",
        table=[c.to_dict() for c in quality.checks],
        description="Data quality gates for this run",
    )
    create_table_artifact(
        key="churn-top-features",
        table=[{"rank": i + 1, "feature": s.name, "importance": round(s.score, 4)} for i, s in enumerate(eda.feature_importance)],
        description="Feature importance (random forest)",
    )
    if not trained.skipped:
        create_table_artifact(
            key="churn-model-metrics",
            table=[{"metric": k, "value": None if v is None else round(v, 4)} for k, v in trained.metrics.items() if not isinstance(v, list)],
            description=f"{trained.algorithm} on a {trained.rows_test}-row hold-out set",
        )
    get_run_logger().info(f"published: manifest + 4 artifacts; run folder {run.dir}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@flow(name="churn-pipeline", log_prints=True)
def churn_pipeline(config_path: str | None = None) -> dict:
    """One full run: ingest -> quality -> preprocess -> eda -> charts -> train -> publish."""
    cfg = load_config(config_path)
    run_index = count_runs(cfg.artifacts_dir)
    run = RunContext(run_id=new_run_id(), root=cfg.artifacts_dir)
    get_run_logger().info(f"run {run.run_id}: index {run_index}, batch mode {cfg.batch.mode}")

    df = ingest_task(cfg, run_index, run)
    quality = quality_task(df, cfg, run)
    clean, prep = preprocess_task(df, cfg, run)
    eda = eda_task(clean, cfg, run)
    charts_task(clean, cfg, eda, run)
    trained = train_task(clean, cfg, prep, run)
    return publish_task(run, run_index, quality, prep, eda, trained)


def serve_pipeline(cfg: PipelineConfig) -> None:
    """Register the deployment with Prefect Cloud and keep running it every interval_seconds.

    Blocks until stopped (Ctrl+C). The work runs on this machine; Prefect Cloud does the schedule,
    the run history, the logs and the dashboard.
    """
    churn_pipeline.with_options(name=cfg.schedule.flow_name).serve(
        name=cfg.schedule.deployment_name,
        interval=cfg.schedule.interval_seconds,
        tags=list(cfg.schedule.tags),
        description="Telecom churn pipeline: quality gates, pre-processing, EDA, charts and a churn model, every 2 minutes.",
    )
