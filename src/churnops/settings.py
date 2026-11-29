"""Secrets and account identifiers, read from the environment or a git-ignored .env file."""

from __future__ import annotations

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from churnops.config import PROJECT_ROOT

PREFECT_CLOUD_API = "https://api.prefect.cloud/api"


class SettingsError(RuntimeError):
    """A required environment variable is not set."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # SecretStr keeps the key out of repr(), logs and tracebacks.
    prefect_api_key: SecretStr | None = None
    prefect_account_id: str | None = None
    prefect_workspace_id: str | None = None

    def _require(self, value: str | None, variable: str) -> str:
        if not value:
            raise SettingsError(f"{variable} is not set. Copy .env.example to .env and fill it in.")
        return value

    @property
    def api_base_url(self) -> str:
        account = self._require(self.prefect_account_id, "PREFECT_ACCOUNT_ID")
        workspace = self._require(self.prefect_workspace_id, "PREFECT_WORKSPACE_ID")
        return f"{PREFECT_CLOUD_API}/accounts/{account}/workspaces/{workspace}"

    @property
    def api_key(self) -> str:
        secret = self.prefect_api_key.get_secret_value() if self.prefect_api_key else None
        return self._require(secret, "PREFECT_API_KEY")

    def presence(self) -> dict[str, bool]:
        """Which variables are set. Safe to print: values are never included."""
        return {
            "PREFECT_API_KEY": bool(self.prefect_api_key and self.prefect_api_key.get_secret_value()),
            "PREFECT_ACCOUNT_ID": bool(self.prefect_account_id),
            "PREFECT_WORKSPACE_ID": bool(self.prefect_workspace_id),
        }
