"""The one entry point for humans: `churnops <command>`."""

# ---------------------------------------------------------------
# IN PLAIN WORDS
# What this file does: defines the terminal commands (doctor, fetch-data, run-once, serve,
#   api-report, api-serve). Each command is a small function that loads the config, calls
#   the real work in another module, and prints a short result or a clear error.
# Where it fits: the front door. Typing `churnops <command>` in a terminal runs the
#   matching function here (like the "scripts" section of a package.json).
# Words to know:
#   CLI = command-line interface, a program you drive by typing commands
#   Typer = a library that turns Python functions into CLI commands with --options
#   @app.command() = a decorator; it registers the function below it as a command
#   decorator = a line starting with @ that wraps or registers the function under it
#   exit code = number a program returns when it ends: 0 = success, anything else = failure
#   stderr (err=True) = the error output stream, separate from normal output (stdout)
#   flow run = one execution of the pipeline, tracked by Prefect (the scheduler)
#   uvicorn = the web server that runs our FastAPI app (like node/express listen())
# ---------------------------------------------------------------

from __future__ import annotations

import platform
from importlib import metadata
from pathlib import Path

import typer

from churnops.config import ConfigError, load_config
from churnops.runs import count_runs
from churnops.settings import Settings

# The CLI app object. no_args_is_help=True: plain `churnops` prints the command list.
app = typer.Typer(add_completion=False, no_args_is_help=True, help="ChurnOps pipeline commands.")


# Placeholder for a command whose build phase is not done yet: print a note and exit with code 2.
def _not_built(phase: int) -> None:
    typer.echo(f"not built yet (Phase {phase}). See docs/PLAN.md.", err=True)
    # typer.Exit stops the command and sets the exit code.
    raise typer.Exit(code=2)


# Loads the config; if it is broken, print why and stop with exit code 1 (shared by most commands).
def _load_config_or_exit():
    try:
        return load_config()
    except ConfigError as error:
        typer.echo(f"config: INVALID - {error}", err=True)
        raise typer.Exit(code=1) from error


# `churnops doctor`: a health check of the setup (versions, config, data file, secrets set or not).
# The function name becomes the command name; its docstring becomes the --help text.
@app.command()
def doctor() -> None:
    """Check the environment: versions, config, data, secrets (presence only, never values)."""
    # typer.echo = print to the terminal.
    typer.echo(f"python: {platform.python_version()} ({platform.machine()})")
    for package in ("prefect", "pandas", "scikit-learn", "httpx"):
        try:
            # metadata.version asks the installed package for its version number.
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

    # Prints "set" or "missing" for each secret; the values themselves are never shown.
    for variable, is_set in Settings().presence().items():
        typer.echo(f"{variable}: {'set' if is_set else 'missing'}")


# `churnops fetch-data`: download the CSV (if needed), check it loads, print its size and fingerprint.
# @app.command("fetch-data") sets the command name explicitly (Python names cannot contain "-").
@app.command("fetch-data")
def fetch_data() -> None:
    """Download the dataset once and verify it."""
    # Imported inside the function so `churnops --help` starts fast without loading pandas.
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


# `churnops run-once`: run the whole pipeline one time, through Prefect or (with --local) without it.
@app.command("run-once")
def run_once(
    # typer.Option(default, "--flag", help=...) declares a command-line option; here an on/off switch.
    local: bool = typer.Option(False, "--local", help="Run without Prefect (no dashboard entry)."),
) -> None:
    """Run the whole pipeline one time. By default as a Prefect flow run (shows on the dashboard)."""
    from churnops.ingest import DatasetError
    from churnops.quality import DataContractError

    cfg = _load_config_or_exit()
    if local:
        from churnops.pipeline import run_local

        try:
            # say=typer.echo hands over our print function so each step can report progress.
            result = run_local(cfg, say=typer.echo)
        # Catching a tuple of error types = catch either one.
        except (DatasetError, DataContractError) as error:
            typer.echo(f"run: FAILED - {error}", err=True)
            raise typer.Exit(code=1) from error
        typer.echo(f"saved: {result.run.dir}")
        return

    from churnops.flow import churn_pipeline

    # return_state=True: Prefect hands back the run's final state (Completed/Failed) instead of raising.
    state = churn_pipeline(return_state=True)
    if not state.is_completed():
        typer.echo(f"run: FAILED - flow run ended {state.name}: {state.message}", err=True)
        raise typer.Exit(code=1)
    # state.result() = what the flow returned: the run's manifest dict.
    manifest = state.result()
    typer.echo(f"run {manifest['run_id']} completed: {manifest['rows_in']} rows in, {len(manifest['files'])} files")
    typer.echo(f"saved: {cfg.artifacts_dir / 'runs' / manifest['run_id']}")


# `churnops serve`: keep running so Prefect Cloud can trigger the pipeline on its schedule (every 2 min).
@app.command()
def serve() -> None:
    """Serve the flow so Prefect Cloud runs it every interval_seconds (Ctrl+C to stop)."""
    from churnops.flow import serve_pipeline

    cfg = _load_config_or_exit()
    typer.echo(f"serving '{cfg.schedule.deployment_name}' every {cfg.schedule.interval_seconds}s; Ctrl+C to stop")
    # Blocks here (keeps running) until you press Ctrl+C.
    serve_pipeline(cfg)


# `churnops api-report`: read the pipeline's details back from Prefect Cloud's REST API and print them.
@app.command("api-report")
# html=None by default; --html PATH also saves the report as a web page.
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
        # 401 = not logged in / bad key, 403 = not allowed; both mean the API key is the problem.
        if error.status_code in (401, 403):
            typer.echo(f"Prefect Cloud rejected the API key ({error.status_code}). Check PREFECT_API_KEY in .env.", err=True)
        else:
            typer.echo(f"api-report: {error.method} {error.path} failed with {error.status_code}: {error.detail}", err=True)
        # "from None" hides the long original error trace; the message above is enough.
        raise typer.Exit(code=1) from None
    # finally = always runs, success or error: close the HTTP connection if the client has close().
    finally:
        # getattr(obj, "close", None) = obj.close if it exists, else None (test fakes may lack it).
        close = getattr(client, "close", None)
        if close:
            close()
    typer.echo(render_console(details))
    if html:
        typer.echo(f"\nHTML page: {render_html(details, Path(html))}")


# Builds the real Prefect Cloud client from .env; kept separate so tests can swap in a fake.
def _report_client():
    """The real client from .env. Tests replace this function."""
    from churnops.api.client import PrefectCloudClient
    from churnops.settings import Settings

    return PrefectCloudClient.from_settings(Settings())


# For our FastAPI service: a Prefect Cloud client if .env is filled in, else None
# (the service still starts; only GET /pipeline/status then answers 503 "not configured").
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


# `churnops api-serve`: start our own REST API (predictions, pipeline status) on a local port.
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
    # create_app builds the FastAPI app; we pass the factory function itself (no brackets) to call later.
    uvicorn.run(create_app(cfg, client_factory=_prefect_client_factory), host=host, port=port, log_level="info")


# Runs the CLI when this file is executed directly (python -m churnops.cli), not when imported.
if __name__ == "__main__":
    app()
