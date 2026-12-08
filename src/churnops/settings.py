"""Secrets and account identifiers, read from the environment or a git-ignored .env file."""

# ---------------------------------------------------------------
# IN PLAIN WORDS
# What this file does: loads the Prefect Cloud API key and the account/workspace ids from
#   environment variables or the .env file (same idea as dotenv / process.env in Node).
#   It also builds the base URL for Prefect Cloud's REST API from those ids.
# Where it fits: used by the API client (`churnops api-report`, our FastAPI service) and by
#   `churnops doctor`, which only says whether each secret is set, never its value.
# Words to know:
#   .env file = a local, git-ignored file of NAME=value lines holding secrets
#   environment variable = a named value the operating system passes to the program
#   BaseSettings = a pydantic class that fills its fields from env variables automatically
#   SecretStr = a wrapper that prints as '**********' so a key never leaks into logs
#   workspace = your project space inside Prefect Cloud; account = the owner of it
# ---------------------------------------------------------------

from __future__ import annotations

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from churnops.config import PROJECT_ROOT

# The fixed start of every Prefect Cloud REST address.
PREFECT_CLOUD_API = "https://api.prefect.cloud/api"


# Raised when a needed secret or id is missing, with a hint on how to fix it.
class SettingsError(RuntimeError):
    """A required environment variable is not set."""


# The secrets object. Field names match env variables case-insensitively
# (prefect_api_key <- PREFECT_API_KEY), so Settings() just reads them.
class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # Also read <project root>/.env if it exists.
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        # Other variables in .env that we do not use are ignored instead of causing an error.
        extra="ignore",
    )

    # SecretStr keeps the key out of repr(), logs and tracebacks.
    prefect_api_key: SecretStr | None = None
    prefect_account_id: str | None = None
    prefect_workspace_id: str | None = None

    # Helper: return the value, or stop with a clear message naming the missing variable.
    def _require(self, value: str | None, variable: str) -> str:
        # "not value" is true for None and for an empty string.
        if not value:
            raise SettingsError(f"{variable} is not set. Copy .env.example to .env and fill it in.")
        return value

    # The workspace's REST base URL: .../accounts/<account id>/workspaces/<workspace id>.
    @property
    def api_base_url(self) -> str:
        account = self._require(self.prefect_account_id, "PREFECT_ACCOUNT_ID")
        workspace = self._require(self.prefect_workspace_id, "PREFECT_WORKSPACE_ID")
        return f"{PREFECT_CLOUD_API}/accounts/{account}/workspaces/{workspace}"

    # The real API key text, unwrapped from SecretStr only at the moment it is needed.
    @property
    def api_key(self) -> str:
        # get_secret_value() is the one deliberate way to read the hidden text.
        secret = self.prefect_api_key.get_secret_value() if self.prefect_api_key else None
        return self._require(secret, "PREFECT_API_KEY")

    # Yes/no for each variable, used by `churnops doctor`; it never reveals the values.
    def presence(self) -> dict[str, bool]:
        """Which variables are set. Safe to print: values are never included."""
        # bool(...) turns a value into True/False; empty or None counts as False.
        return {
            "PREFECT_API_KEY": bool(self.prefect_api_key and self.prefect_api_key.get_secret_value()),
            "PREFECT_ACCOUNT_ID": bool(self.prefect_account_id),
            "PREFECT_WORKSPACE_ID": bool(self.prefect_workspace_id),
        }
