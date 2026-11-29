"""The one entry point for humans: `churnops <command>`."""

from __future__ import annotations

import platform
from importlib import metadata
from pathlib import Path

import typer

from churnops.config import ConfigError, load_config
from churnops.runs import count_runs
from churnops.settings import Settings

app = typer.Typer(add_completion=False, no_args_is_help=True, help="ChurnOps pipeline commands.")


def _not_built(phase: int) -> None:
    typer.echo(f"not built yet (Phase {phase}). See docs/PLAN.md.", err=True)
    raise typer.Exit(code=2)


def _load_config_or_exit():
    try:
        return load_config()
    except ConfigError as error:
        typer.echo(f"config: INVALID - {error}", err=True)
        raise typer.Exit(code=1) from error


@app.command()
def doctor() -> None:
    """Check the environment: versions, config, data, secrets (presence only, never values)."""
    typer.echo(f"python: {platform.python_version()} ({platform.machine()})")
    for package in ("prefect", "pandas", "scikit-learn", "httpx"):
        try:
            typer.echo(f"{package}: {metadata.version(package)}")
        except metadata.PackageNotFoundError:
            typer.echo(f"{package}: NOT INSTALLED")

    try:
        cfg = load_config()
    except ConfigError as error:
        typer.echo(f"config: INVALID - {error}", err=True)
        raise typer.Exit(code=1) from error
    typer.echo(f"config: ok (dataset={cfg.dataset.name}, every {cfg.schedule.interval_seconds}s, batch={cfg.batch.mode})")
    typer.echo(f"dataset file: {'present' if cfg.raw_path.is_file() else 'missing (run: churnops fetch-data)'}")
    typer.echo(f"finished runs: {count_runs(cfg.artifacts_dir)}")

    for variable, is_set in Settings().presence().items():
        typer.echo(f"{variable}: {'set' if is_set else 'missing'}")


@app.command("fetch-data")
def fetch_data() -> None:
    """Download the dataset once and verify it."""
    from churnops.ingest import DatasetError, ensure_dataset, load_raw, sha256_of

    cfg = _load_config_or_exit()
    try:
        path = ensure_dataset(cfg)
        df = load_raw(path, cfg)
    except DatasetError as error:
        typer.echo(f"dataset: FAILED - {error}", err=True)
        raise typer.Exit(code=1) from error
    typer.echo(f"dataset: {path}")
    typer.echo(f"rows: {len(df)}  columns: {df.shape[1]}")
    typer.echo(f"sha256: {sha256_of(path)}")


@app.command("run-once")
def run_once(
    local: bool = typer.Option(False, "--local", help="Run without Prefect (no dashboard entry)."),
) -> None:
    """Run the whole pipeline one time. By default as a Prefect flow run (shows on the dashboard)."""
    from churnops.ingest import DatasetError
    from churnops.quality import DataContractError

    cfg = _load_config_or_exit()
    if local:
        from churnops.pipeline import run_local

        try:
            result = run_local(cfg, say=typer.echo)
        except (DatasetError, DataContractError) as error:
            typer.echo(f"run: FAILED - {error}", err=True)
            raise typer.Exit(code=1) from error
        typer.echo(f"saved: {result.run.dir}")
        return

    from churnops.flow import churn_pipeline

    state = churn_pipeline(return_state=True)
    if not state.is_completed():
        typer.echo(f"run: FAILED - flow run ended {state.name}: {state.message}", err=True)
        raise typer.Exit(code=1)
    manifest = state.result()
    typer.echo(f"run {manifest['run_id']} completed: {manifest['rows_in']} rows in, {len(manifest['files'])} files")
    typer.echo(f"saved: {cfg.artifacts_dir / 'runs' / manifest['run_id']}")


@app.command()
def serve() -> None:
    """Serve the flow so Prefect Cloud runs it every interval_seconds (Ctrl+C to stop)."""
    from churnops.flow import serve_pipeline

    cfg = _load_config_or_exit()
    typer.echo(f"serving '{cfg.schedule.deployment_name}' every {cfg.schedule.interval_seconds}s; Ctrl+C to stop")
    serve_pipeline(cfg)


@app.command("api-report")
def api_report(html: str = typer.Option(None, "--html", help="Also write an HTML page to this path.")) -> None:
    """Read the application's details back through the Prefect Cloud REST API (assignment 3.1, 3.2)."""
    from churnops.api.client import ApiError
    from churnops.api.report import collect_details, render_console, render_html
    from churnops.settings import SettingsError

    try:
        client = _report_client()
    except SettingsError as error:
        typer.echo(f"api-report: {error}", err=True)
        raise typer.Exit(code=1) from error
    try:
        details = collect_details(client)
    except ApiError as error:
        if error.status_code in (401, 403):
            typer.echo(f"Prefect Cloud rejected the API key ({error.status_code}). Check PREFECT_API_KEY in .env.", err=True)
        else:
            typer.echo(f"api-report: {error.method} {error.path} failed with {error.status_code}: {error.detail}", err=True)
        raise typer.Exit(code=1) from None
    finally:
        close = getattr(client, "close", None)
        if close:
            close()
    typer.echo(render_console(details))
    if html:
        typer.echo(f"\nHTML page: {render_html(details, Path(html))}")


def _report_client():
    """The real client from .env. Tests replace this function."""
    from churnops.api.client import PrefectCloudClient
    from churnops.settings import Settings

    return PrefectCloudClient.from_settings(Settings())


def _prefect_client_factory():
    """Build a Prefect Cloud REST client from .env, or None when it is not configured."""
    try:
        from churnops.api.client import PrefectCloudClient
        from churnops.settings import Settings, SettingsError
    except ImportError:
        return None
    settings = Settings()
    try:
        return PrefectCloudClient(settings.api_base_url, settings.api_key, timeout=30)
    except SettingsError:
        return None


@app.command("api-serve")
def api_serve(
    port: int = typer.Option(8000, "--port", help="Port to listen on."),
    host: str = typer.Option("127.0.0.1", "--host", help="Interface to bind (127.0.0.1 = this machine only)."),
) -> None:
    """Start our own REST API (FastAPI). Swagger UI at http://HOST:PORT/docs."""
    import uvicorn

    from churnops.service import create_app

    cfg = _load_config_or_exit()
    typer.echo(f"ChurnOps API on http://{host}:{port}  (Swagger UI: http://{host}:{port}/docs; Ctrl+C to stop)")
    uvicorn.run(create_app(cfg, client_factory=_prefect_client_factory), host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
