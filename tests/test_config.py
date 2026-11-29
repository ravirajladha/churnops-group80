import pytest

from churnops.config import PROJECT_ROOT, ConfigError, load_config, parse_config


def test_default_config_matches_the_assignment():
    cfg = load_config()
    assert cfg.schedule.interval_seconds == 120  # assignment 1.5: every 2 minutes
    assert cfg.dataset.target == "Churn"
    assert cfg.dataset.positive_label == "Yes"
    assert "TotalCharges" in cfg.dataset.numeric
    assert cfg.raw_path == PROJECT_ROOT / "data" / "raw" / "telco_churn.csv"


def test_required_columns_start_with_the_id_and_end_with_the_target(cfg):
    assert cfg.dataset.required_columns == ["id", "months", "bill", "total", "plan", "paperless", "left"]


def test_paths_resolve_against_the_given_root(cfg, tmp_path):
    assert cfg.artifacts_dir == tmp_path / "artifacts"
    assert cfg.raw_path == tmp_path / "data" / "raw" / "tiny.csv"


def test_unknown_batch_mode_is_rejected(config_dict):
    config_dict["batch"]["mode"] = "sometimes"
    with pytest.raises(ConfigError, match="batch.mode"):
        parse_config(config_dict)


def test_a_column_cannot_have_two_roles(config_dict):
    config_dict["dataset"]["categorical"].append("bill")
    with pytest.raises(ConfigError, match="'bill' is listed as both numeric and categorical"):
        parse_config(config_dict)


def test_bins_need_one_label_per_interval(config_dict):
    config_dict["eda"]["bins"]["months"]["labels"] = ["only-one"]
    with pytest.raises(ConfigError, match="4 edges need 3 labels"):
        parse_config(config_dict)


def test_bins_must_name_a_numeric_column(config_dict):
    config_dict["eda"]["bins"]["plan"] = {"edges": [0, 1], "labels": ["x"]}
    with pytest.raises(ConfigError, match="'plan' is not a numeric column"):
        parse_config(config_dict)


def test_unknown_keys_are_rejected(config_dict):
    config_dict["schedule"]["intervall_seconds"] = 60
    with pytest.raises(ConfigError, match="intervall_seconds"):
        parse_config(config_dict)


def test_missing_file_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="cannot read config file"):
        load_config(tmp_path / "nope.yaml")
