"""One pipeline run without any orchestrator, plus the one-line summaries every step reports.

`run-once --local` uses `run_local`. The Prefect flow (`flow.py`) calls the same core functions as
separate tasks and logs the same summary lines, so the terminal and the dashboard say the same thing.
No Prefect import here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from churnops.config import PipelineConfig
from churnops.eda import EdaResult
from churnops.ingest import IngestResult
from churnops.preprocess import PreprocessResult
from churnops.quality import QualityReport
from churnops.runs import RunContext, count_runs, new_run_id
from churnops.train import TrainResult

# ---------------------------------------------------------------- summary lines


def ingest_line(r: IngestResult) -> str:
    return f"ingest: {r.rows} of {r.total_rows} rows, {r.columns} columns (batch {r.batch_mode}, run index {r.run_index})"


def quality_line(q: QualityReport) -> str:
    if q.passed:
        return f"quality: passed ({len(q.checks)} checks)"
    return f"quality: {len(q.failed)} failed: " + "; ".join(f"{c.name} ({c.detail})" for c in q.failed)


def preprocess_line(p: PreprocessResult) -> str:
    filled = {c: m.count for c, m in p.missing_before.items() if m.count and c in p.fill_values}
    capped = sum(o.capped for o in p.outliers.values())
    return (
        f"preprocess: {p.rows_in} -> {p.rows_out} rows "
        f"({p.duplicates.exact_rows} duplicate rows, {p.duplicates.repeated_ids} repeated ids removed); "
        f"imputed {filled or 'nothing'}; {capped} outliers capped"
    )


def eda_line(e: EdaResult) -> str:
    top = ", ".join(f"{s.name} {s.score:.3f}" for s in e.feature_importance[:5]) or "n/a (one target class)"
    return f"eda: churn rate {e.target_rate:.1%}; top features: {top}"


def model_line(t: TrainResult) -> str:
    if t.skipped:
        return f"model: skipped ({t.reason})"
    m = t.metrics
    auc = f"{m['roc_auc']:.3f}" if m["roc_auc"] is not None else "n/a"
    return (
        f"model: {t.algorithm} on {t.rows_train} rows, tested on {t.rows_test}: "
        f"accuracy {m['accuracy']:.3f}, recall {m['recall']:.3f}, precision {m['precision']:.3f}, ROC-AUC {auc}"
    )


def manifest_extra(run_index: int, quality: QualityReport, prep: PreprocessResult, eda: EdaResult, trained: TrainResult) -> dict:
    return {
        "run_index": run_index,
        "rows_in": prep.rows_in,
        "rows_out": prep.rows_out,
        "quality_passed": quality.passed,
        "churn_rate": eda.target_rate,
        "top_features": [s.name for s in eda.feature_importance[:5]],
        "model_trained": not trained.skipped,
        "model_metrics": trained.metrics,
    }


# ---------------------------------------------------------------- the plain run


@dataclass(frozen=True)
class LocalRun:
    run: RunContext
    lines: list[str]
    manifest: dict


def run_local(cfg: PipelineConfig, say: Callable[[str], None] = lambda line: None) -> LocalRun:
    """Every step in order, in this process. Raises DatasetError / DataContractError on a broken input."""
    from churnops.charts import all_charts
    from churnops.eda import run_eda
    from churnops.ingest import ingest
    from churnops.preprocess import run_preprocess
    from churnops.quality import check_quality
    from churnops.train import train_model

    lines: list[str] = []

    def report(line: str) -> None:
        lines.append(line)
        say(line)

    run_index = count_runs(cfg.artifacts_dir)
    df, ingest_result = ingest(cfg, run_index=run_index)
    report(ingest_line(ingest_result))
    quality = check_quality(df, cfg)
    report(quality_line(quality))
    clean, _scaled, prep = run_preprocess(df, cfg)
    report(preprocess_line(prep))
    eda = run_eda(clean, cfg)
    report(eda_line(eda))
    bundle, trained = train_model(clean, cfg, prep)
    report(model_line(trained))

    run = RunContext(run_id=new_run_id(), root=cfg.artifacts_dir)
    run.save_json("ingest", ingest_result)
    run.save_json("quality", quality)
    run.save_json("preprocess", prep)
    run.save_json("eda", eda)
    for name, figure in all_charts(clean, cfg, eda).items():
        run.save_figure(name, figure)
    run.save_json("model", trained)
    if bundle is not None:
        run.save_joblib("model", bundle)
    extra = manifest_extra(run_index, quality, prep, eda, trained)
    run.write_manifest(extra)
    return LocalRun(run=run, lines=lines, manifest=extra)
