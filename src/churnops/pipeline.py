"""One pipeline run without any orchestrator, plus the one-line summaries every step reports.

`run-once --local` uses `run_local`. The Prefect flow (`flow.py`) calls the same core functions as
separate tasks and logs the same summary lines, so the terminal and the dashboard say the same thing.
No Prefect import here.
"""

# ---------------------------------------------------------------
# IN PLAIN WORDS
# What this file does: (1) small helpers that turn each step's result into one readable log line,
#   and (2) `run_local`, which runs every step one after another with no Prefect at all.
# Where it fits: assignment steps 1.3-1.4 (the pipeline itself). `churnops run-once --local` calls
#   run_local; flow.py (step 1.5 DataOps) reuses the *_line helpers so both print the same text.
# Words to know:
#   orchestrator = a tool (here Prefect) that schedules runs and records their state and logs
#   manifest = manifest.json, a run's "receipt": key numbers, written last to mark the run finished
#   dataclass = a short way to declare a class that just holds named fields (like a TS interface/DTO)
#   Callable = "a function" as a type; `say` is a function that takes a line of text
#   lambda = a tiny unnamed function written inline
# ---------------------------------------------------------------

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

# The result types each step returns (used only as type hints here).
from churnops.config import PipelineConfig
from churnops.eda import EdaResult
from churnops.ingest import IngestResult
from churnops.preprocess import PreprocessResult
from churnops.quality import QualityReport
from churnops.runs import RunContext, count_runs, new_run_id
from churnops.train import TrainResult

# ---------------------------------------------------------------- summary lines


# One line about ingest: how many rows of the full file this run read.
def ingest_line(r: IngestResult) -> str:
    return f"ingest: {r.rows} of {r.total_rows} rows, {r.columns} columns (batch {r.batch_mode}, run index {r.run_index})"


# One line about quality: "passed", or which checks failed and why.
def quality_line(q: QualityReport) -> str:
    if q.passed:
        return f"quality: passed ({len(q.checks)} checks)"
    return f"quality: {len(q.failed)} failed: " + "; ".join(f"{c.name} ({c.detail})" for c in q.failed)


# One line about cleaning: rows before/after, duplicates removed, blanks filled, outliers capped.
def preprocess_line(p: PreprocessResult) -> str:
    # dict comprehension: {column: number of blanks} for columns that had blanks and got filled.
    filled = {c: m.count for c, m in p.missing_before.items() if m.count and c in p.fill_values}
    capped = sum(o.capped for o in p.outliers.values())
    # Several f-strings side by side in brackets are joined into one string by Python.
    return (
        f"preprocess: {p.rows_in} -> {p.rows_out} rows "
        f"({p.duplicates.exact_rows} duplicate rows, {p.duplicates.repeated_ids} repeated ids removed); "
        f"imputed {filled or 'nothing'}; {capped} outliers capped"
    )


# One line about EDA: churn rate and the 5 features that best predict churn.
def eda_line(e: EdaResult) -> str:
    # `[:5]` = first 5 items; `or "n/a ..."` is the fallback when the list is empty.
    top = ", ".join(f"{s.name} {s.score:.3f}" for s in e.feature_importance[:5]) or "n/a (one target class)"
    return f"eda: churn rate {e.target_rate:.1%}; top features: {top}"


# One line about the model: its scores on the test rows, or why training was skipped.
def model_line(t: TrainResult) -> str:
    if t.skipped:
        return f"model: skipped ({t.reason})"
    m = t.metrics
    # ROC-AUC can be missing (None) when the test rows hold only one class.
    auc = f"{m['roc_auc']:.3f}" if m["roc_auc"] is not None else "n/a"
    return (
        f"model: {t.algorithm} on {t.rows_train} rows, tested on {t.rows_test}: "
        f"accuracy {m['accuracy']:.3f}, recall {m['recall']:.3f}, precision {m['precision']:.3f}, ROC-AUC {auc}"
    )


# The headline numbers saved into manifest.json; our FastAPI /runs endpoints read them back.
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


# What run_local hands back: the run's folder, the printed lines, and the manifest numbers.
# frozen=True = read-only after creation (like a const object).
@dataclass(frozen=True)
class LocalRun:
    run: RunContext
    lines: list[str]
    manifest: dict


# Runs the whole pipeline in this process with no Prefect: handy for debugging and for tests.
# `say` defaults to a do-nothing function; the CLI passes `print` so each line shows in the terminal.
def run_local(cfg: PipelineConfig, say: Callable[[str], None] = lambda line: None) -> LocalRun:
    """Every step in order, in this process. Raises DatasetError / DataContractError on a broken input."""
    # Imports inside the function so the heavy libraries load only when a run actually happens.
    from churnops.charts import all_charts, confusion_matrix_chart
    from churnops.eda import run_eda
    from churnops.ingest import ingest
    from churnops.preprocess import run_preprocess
    from churnops.quality import check_quality
    from churnops.train import train_model

    lines: list[str] = []

    # Small inner helper: remember the line (for the return value) and also pass it to `say`.
    def report(line: str) -> None:
        lines.append(line)
        say(line)

    # First do all the work in memory, reporting one line per step...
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

    # ...then save every result into a new run folder, artifacts/runs/<run_id>/.
    run = RunContext(run_id=new_run_id(), root=cfg.artifacts_dir)
    run.save_json("ingest", ingest_result)
    run.save_json("quality", quality)
    run.save_json("preprocess", prep)
    run.save_json("eda", eda)
    for name, figure in all_charts(clean, cfg, eda).items():
        run.save_figure(name, figure)
    run.save_json("model", trained)
    run.save_figure("confusion_matrix", confusion_matrix_chart(trained.confusion_matrix))
    # Save the trained model file only if training actually happened.
    if bundle is not None:
        run.save_joblib("model", bundle)
    extra = manifest_extra(run_index, quality, prep, eda, trained)
    # The manifest is written last: its presence is what marks this run as "finished".
    run.write_manifest(extra)
    return LocalRun(run=run, lines=lines, manifest=extra)
