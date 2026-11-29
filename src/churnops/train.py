"""Churn model: train one baseline classifier per run and predict for raw customer records.

The model never sees raw data directly. `ModelBundle.transform` repeats the run's own
pre-processing (fill values, outlier fences, scaling, one-hot columns), so a record sent to
`/predict` is treated exactly like a training row.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from churnops.config import PipelineConfig
from churnops.eda import encode_features
from churnops.preprocess import PreprocessResult, ScaleParams
from churnops.runs import to_jsonable

MIN_MINORITY_ROWS = 10
THRESHOLD = 0.5


@dataclass(frozen=True)
class Prediction:
    churn_probability: float
    churn: bool


@dataclass(frozen=True)
class TrainResult:
    skipped: bool
    reason: str | None = None
    algorithm: str | None = None
    rows_train: int = 0
    rows_test: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
    confusion_matrix: list[list[int]] = field(default_factory=list)  # [[TN, FP], [FN, TP]]
    threshold: float = THRESHOLD
    top_features: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return to_jsonable(self.__dict__)


@dataclass
class ModelBundle:
    """Everything needed to score a raw record. Saved per run as `model.joblib`."""

    algorithm: str
    model: Any
    target: str
    positive_label: str
    numeric: list[str]
    categorical: list[str]
    feature_columns: list[str]
    fill_values: dict[str, float]
    fences: dict[str, tuple[float, float]]
    scale_params: dict[str, ScaleParams]
    metrics: dict[str, float] = field(default_factory=dict)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        frame = df.copy()
        for column in [*self.numeric, *self.categorical]:
            if column not in frame.columns:
                frame[column] = np.nan
        parts = []
        for column in self.numeric:
            values = pd.to_numeric(frame[column], errors="coerce").astype("float64").fillna(self.fill_values[column])
            if column in self.fences:
                lower, upper = self.fences[column]
                values = values.clip(lower=lower, upper=upper)
            parts.append(self.scale_params[column].apply(values).rename(column))
        for column in self.categorical:
            text = frame[column].astype("str").where(frame[column].notna())
            parts.append(pd.get_dummies(text, prefix=column, prefix_sep="_", dtype="int64"))
        wide = pd.concat(parts, axis=1)
        return wide.reindex(columns=self.feature_columns, fill_value=0).astype("float64")


def _make_model(cfg: PipelineConfig):
    if cfg.model.algorithm == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, class_weight="balanced", random_state=cfg.model.random_state, n_jobs=-1
        )
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(class_weight="balanced", max_iter=1000, random_state=cfg.model.random_state)


def _top_features(model, columns: list[str], k: int = 10) -> list[dict[str, Any]]:
    if hasattr(model, "coef_"):
        weights = model.coef_[0]
        order = np.argsort(-np.abs(weights))[:k]
        return [{"name": columns[i], "weight": float(weights[i])} for i in order]
    weights = model.feature_importances_
    order = np.argsort(-weights)[:k]
    return [{"name": columns[i], "importance": float(weights[i])} for i in order]


def train_model(
    clean: pd.DataFrame, cfg: PipelineConfig, prep: PreprocessResult
) -> tuple[ModelBundle | None, TrainResult]:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import train_test_split

    target = cfg.dataset.target
    y = (clean[target].astype(str) == cfg.dataset.positive_label).astype(int)
    counts = y.value_counts()
    if counts.size < 2:
        return None, TrainResult(skipped=True, reason="only one target class in this batch", algorithm=cfg.model.algorithm)
    if counts.min() < MIN_MINORITY_ROWS:
        reason = f"only {int(counts.min())} rows of the minority class (need {MIN_MINORITY_ROWS})"
        return None, TrainResult(skipped=True, reason=reason, algorithm=cfg.model.algorithm)

    encoded = encode_features(clean, cfg)
    feature_columns = [c for c in encoded.columns if c != target]
    bundle = ModelBundle(
        algorithm=cfg.model.algorithm,
        model=_make_model(cfg),
        target=target,
        positive_label=cfg.dataset.positive_label,
        numeric=list(cfg.dataset.numeric),
        categorical=list(cfg.dataset.categorical),
        feature_columns=feature_columns,
        fill_values=dict(prep.fill_values),
        fences={c: (o.lower, o.upper) for c, o in prep.outliers.items() if o.upper > o.lower},
        scale_params=dict(prep.scale_params),
    )
    X = bundle.transform(clean)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.model.test_size, random_state=cfg.model.random_state, stratify=y
    )
    bundle.model.fit(X_train, y_train)
    probability = bundle.model.predict_proba(X_test)[:, 1]
    predicted = (probability >= THRESHOLD).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision": float(precision_score(y_test, predicted, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, zero_division=0)),
        "f1": float(f1_score(y_test, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probability)) if y_test.nunique() == 2 else None,
    }
    bundle.metrics = metrics
    result = TrainResult(
        skipped=False,
        algorithm=cfg.model.algorithm,
        rows_train=len(X_train),
        rows_test=len(X_test),
        metrics=metrics,
        confusion_matrix=confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
        top_features=_top_features(bundle.model, feature_columns),
    )
    return bundle, result


def predict(bundle: ModelBundle, records: list[dict[str, Any]]) -> list[Prediction]:
    if not records:
        return []
    X = bundle.transform(pd.DataFrame.from_records(records))
    probability = bundle.model.predict_proba(X)[:, 1]
    return [Prediction(churn_probability=float(p), churn=bool(p >= THRESHOLD)) for p in probability]
