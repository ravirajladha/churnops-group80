import json

import joblib
import pytest
from conftest import make_config_dict

from churnops.config import parse_config
from churnops.preprocess import run_preprocess
from churnops.train import ModelBundle, Prediction, TrainResult, predict, train_model


@pytest.fixture
def prepared(cfg, tiny_df):
    clean, _scaled, prep = run_preprocess(tiny_df, cfg)
    return clean, prep


def test_model_learns_the_seeded_signal(cfg, prepared):
    bundle, result = train_model(*prepared[:1], cfg, prepared[1])
    assert isinstance(bundle, ModelBundle)
    assert isinstance(result, TrainResult)
    assert result.skipped is False
    assert result.metrics["recall"] > 0.6
    assert result.metrics["roc_auc"] > 0.7


def test_metrics_are_plain_floats_and_confusion_matrix_adds_up(cfg, prepared):
    _, result = train_model(prepared[0], cfg, prepared[1])
    for name in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        value = result.metrics[name]
        assert type(value) is float and 0.0 <= value <= 1.0
    matrix = result.confusion_matrix
    assert sum(sum(row) for row in matrix) == result.rows_test
    assert result.rows_train + result.rows_test == len(prepared[0])
    json.dumps(result.to_dict(), allow_nan=False)


def test_random_forest_option(tmp_path, tiny_df):
    data = make_config_dict()
    data["model"] = {"algorithm": "random_forest", "test_size": 0.25, "random_state": 0}
    cfg = parse_config(data, root=tmp_path)
    clean, _, prep = run_preprocess(tiny_df, cfg)
    bundle, result = train_model(clean, cfg, prep)
    assert result.algorithm == "random_forest"
    assert result.metrics["roc_auc"] > 0.7


def test_single_target_class_is_skipped_not_raised(cfg, prepared):
    clean, prep = prepared
    one_class = clean[clean["left"] == "No"]
    bundle, result = train_model(one_class, cfg, prep)
    assert bundle is None
    assert result.skipped is True
    assert "class" in result.reason
    json.dumps(result.to_dict(), allow_nan=False)


def test_too_few_minority_rows_is_skipped(cfg, prepared):
    import pandas as pd

    clean, prep = prepared
    few = pd.concat([clean[clean["left"] == "No"].head(100), clean[clean["left"] == "Yes"].head(5)])
    bundle, result = train_model(few, cfg, prep)
    assert bundle is None and result.skipped is True


def test_predict_on_raw_records_with_gaps_and_unseen_values(cfg, prepared, tmp_path):
    bundle, _ = train_model(prepared[0], cfg, prepared[1])
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    loaded = joblib.load(path)

    records = [
        {"months": 2, "bill": 95.0, "total": 190.0, "plan": "monthly", "paperless": "Yes"},
        {"months": 70, "bill": 25.0, "total": None, "plan": "two-year", "paperless": "No"},
        {"months": 10, "bill": 50.0, "plan": "lifetime", "paperless": "Maybe"},  # unseen + missing field
    ]
    predictions = predict(loaded, records)
    assert len(predictions) == 3
    assert all(isinstance(p, Prediction) and 0.0 <= p.churn_probability <= 1.0 for p in predictions)
    assert predictions[0].churn_probability > predictions[1].churn_probability
    assert predictions[0].churn == (predictions[0].churn_probability >= 0.5)


def test_predict_matches_training_encoding(cfg, prepared):
    """Predicting on the training rows themselves must reproduce the model's own probabilities."""
    clean, prep = prepared
    bundle, _ = train_model(clean, cfg, prep)
    records = clean.head(20).drop(columns=["left"]).to_dict(orient="records")
    via_predict = [p.churn_probability for p in predict(bundle, records)]
    direct = bundle.model.predict_proba(bundle.transform(clean.head(20)))[:, 1]
    assert via_predict == pytest.approx(list(direct))
