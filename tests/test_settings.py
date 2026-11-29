import pytest

from churnops.settings import Settings, SettingsError

KEY = "pnu_THIS_IS_A_FAKE_KEY_0123456789"


def make(**values) -> Settings:
    # _env_file=None: ignore any real .env on the developer's machine
    return Settings(_env_file=None, **values)


def test_api_base_url_is_the_documented_prefect_cloud_shape():
    settings = make(prefect_account_id="acc-1", prefect_workspace_id="ws-2")
    assert settings.api_base_url == "https://api.prefect.cloud/api/accounts/acc-1/workspaces/ws-2"


def test_missing_account_id_names_the_variable():
    with pytest.raises(SettingsError, match="PREFECT_ACCOUNT_ID"):
        make(prefect_workspace_id="ws-2").api_base_url


def test_missing_key_names_the_variable():
    with pytest.raises(SettingsError, match="PREFECT_API_KEY"):
        make().api_key


def test_the_key_never_appears_in_repr_or_presence():
    settings = make(prefect_api_key=KEY, prefect_account_id="a", prefect_workspace_id="w")
    assert settings.api_key == KEY
    assert KEY not in repr(settings)
    assert KEY not in str(settings.presence())
    assert settings.presence() == {
        "PREFECT_API_KEY": True,
        "PREFECT_ACCOUNT_ID": True,
        "PREFECT_WORKSPACE_ID": True,
    }


def test_values_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("PREFECT_ACCOUNT_ID", "from-env")
    assert make().prefect_account_id == "from-env"
