import hashlib

import pandas as pd
import pytest

from churnops.config import parse_config
from churnops.ingest import DatasetError, IngestResult, ensure_dataset, ingest, load_raw, select_batch
from conftest import make_config_dict, make_tiny_df

CSV_WITH_BLANK = (
    "id,months,bill,total,plan,paperless,left\n"
    "c1,1,20.5,20.5,monthly,Yes,Yes\n"
    "c2,0,30.0, ,yearly,No,No\n"
    "c3,5,40.0,200.0,monthly,No,No\n"
)


def _cfg(tmp_path, sha256=None, **batch):
    data = make_config_dict()
    data["dataset"]["sha256"] = sha256
    data["batch"].update(batch)
    return parse_config(data, root=tmp_path)


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def test_load_raw_turns_blank_numeric_strings_into_nan(tmp_path, cfg):
    path = tmp_path / "tiny.csv"
    path.write_text(CSV_WITH_BLANK, encoding="utf-8")
    df = load_raw(path, cfg)
    assert pd.api.types.is_float_dtype(df["total"])
    assert df["total"].isna().sum() == 1
    assert pd.isna(df.loc[1, "total"])


def test_load_raw_rejects_real_text_in_a_numeric_column(tmp_path, cfg):
    path = tmp_path / "tiny.csv"
    path.write_text(CSV_WITH_BLANK.replace("200.0", "lots"), encoding="utf-8")
    with pytest.raises(DatasetError, match="total"):
        load_raw(path, cfg)


def test_load_raw_reads_categoricals_as_text(tmp_path, cfg):
    path = tmp_path / "tiny.csv"
    path.write_text(CSV_WITH_BLANK, encoding="utf-8")
    df = load_raw(path, cfg)
    assert all(isinstance(value, str) for value in df["plan"])


def test_ensure_dataset_skips_download_when_file_and_hash_match(tmp_path):
    payload = CSV_WITH_BLANK.encode()
    cfg = _cfg(tmp_path, sha256=_sha(payload))
    cfg.raw_dir.mkdir(parents=True)
    cfg.raw_path.write_bytes(payload)

    def fetch(url):
        raise AssertionError("must not download")

    assert ensure_dataset(cfg, fetch=fetch) == cfg.raw_path


def test_ensure_dataset_downloads_when_missing(tmp_path):
    payload = CSV_WITH_BLANK.encode()
    cfg = _cfg(tmp_path, sha256=_sha(payload))
    calls = []

    def fetch(url):
        calls.append(url)
        return payload

    path = ensure_dataset(cfg, fetch=fetch)
    assert calls == [cfg.dataset.url]
    assert path.read_bytes() == payload


def test_hash_mismatch_raises_and_leaves_no_partial_file(tmp_path):
    cfg = _cfg(tmp_path, sha256="0" * 64)
    with pytest.raises(DatasetError, match="sha256"):
        ensure_dataset(cfg, fetch=lambda url: b"something else")
    assert not cfg.raw_path.exists()
    assert list(cfg.raw_dir.glob("*")) == []


def test_select_batch_growing_mode():
    df = make_tiny_df(rows=300)
    data = make_config_dict()
    data["batch"] = {"mode": "growing", "base_rows": 100, "step_rows": 50}
    cfg = parse_config(data)
    assert len(select_batch(df, cfg, run_index=0)) == 100
    assert len(select_batch(df, cfg, run_index=2)) == 200
    assert len(select_batch(df, cfg, run_index=10_000)) == 300


def test_select_batch_full_mode_ignores_run_index():
    df = make_tiny_df(rows=300)
    cfg = parse_config(make_config_dict())  # batch.mode == full
    assert len(select_batch(df, cfg, run_index=0)) == 300
    assert len(select_batch(df, cfg, run_index=7)) == 300


def test_select_batch_does_not_mutate_or_alias_input():
    df = make_tiny_df(rows=300)
    cfg = parse_config(make_config_dict())
    batch = select_batch(df, cfg, run_index=0)
    batch.loc[batch.index[0], "bill"] = -1
    assert df.loc[df.index[0], "bill"] != -1


def test_ingest_returns_batch_and_json_safe_result(tmp_path):
    payload = make_tiny_df(rows=300).to_csv(index=False).encode()
    cfg = _cfg(tmp_path, sha256=_sha(payload), mode="growing", base_rows=100, step_rows=50)
    df, result = ingest(cfg, run_index=1, fetch=lambda url: payload)
    assert isinstance(result, IngestResult)
    assert len(df) == 150
    info = result.to_dict()
    assert info["rows"] == 150 and info["total_rows"] == 300
    assert info["columns"] == 7
    assert info["batch_mode"] == "growing" and info["run_index"] == 1
    assert info["sha256"] == _sha(payload)
