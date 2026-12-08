"""Churn model: train one baseline classifier per run and predict for raw customer records.

The model never sees raw data directly. `ModelBundle.transform` repeats the run's own
pre-processing (fill values, outlier fences, scaling, one-hot columns), so a record sent to
`/predict` is treated exactly like a training row.
"""

# ---------------------------------------------------------------
# IN PLAIN WORDS
# What this file does: teaches a model to guess "will this customer leave?" from the clean
#   table, grades it on customers it never saw, and packs the model together with the
#   cleaning rules so a brand-new customer can be scored later.
# Where it fits: the "train" step at the end of each pipeline run (after preprocess and EDA).
#   The flow calls train_model(); the saved bundle is loaded by our FastAPI /predict endpoint,
#   which calls predict().
# Words to know:
#   model = a learned function: customer details in, churn probability out
#   train / fit = let the model learn from examples (a slow "compile" from data)
#   classifier = a model that picks a class (here: churn yes or no)
#   logistic regression = a simple model: weighted sum of inputs squeezed into a 0..1 probability
#   random forest = many small decision trees voting together
#   class imbalance = far fewer leavers than stayers; class_weight="balanced" makes rare ones count more
#   train/test split = hold back some rows as an exam; stratified = same churn share in both parts
#   probability / threshold = the model gives 0..1; at 0.5 or above we say "will churn"
#   one-hot = text column turned into 0/1 columns, one per value
#   accuracy = share of all guesses that were right
#   precision = of the customers we flagged as leaving, how many really left
#   recall = of the customers who really left, how many we caught
#   F1 = one score balancing precision and recall
#   ROC-AUC = 0.5 (coin toss) to 1.0 (perfect): how well the model ranks leavers above stayers
#   confusion matrix = 2x2 count of right and wrong guesses (TN, FP, FN, TP)
# ---------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from churnops.config import PipelineConfig
from churnops.eda import encode_features
from churnops.preprocess import PreprocessResult, ScaleParams
from churnops.runs import to_jsonable

# Skip training if the rarer class (usually "left") has fewer than 10 rows: too few to learn from.
MIN_MINORITY_ROWS = 10
# Probability at or above 0.5 counts as "will churn".
THRESHOLD = 0.5


# One answer from /predict: the probability and the yes/no decision.
@dataclass(frozen=True)
class Prediction:
    churn_probability: float
    churn: bool


# The training report: skipped or not (and why), row counts, scores and the top features.
@dataclass(frozen=True)
class TrainResult:
    skipped: bool
    reason: str | None = None
    algorithm: str | None = None
    rows_train: int = 0
    rows_test: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
    # TN = stayed, predicted stay; FP = stayed, flagged; FN = left, missed; TP = left, caught.
    confusion_matrix: list[list[int]] = field(default_factory=list)  # [[TN, FP], [FN, TP]]
    threshold: float = THRESHOLD
    top_features: list[dict[str, Any]] = field(default_factory=list)

    # Convert to plain JSON-friendly dicts and lists.
    def to_dict(self) -> dict:
        return to_jsonable(self.__dict__)


# The trained model plus every cleaning rule learned in this run, saved together in one file.
# Like shipping a binary with its config: whoever loads it can score customers on their own.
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

    # Turn raw customer rows into the exact all-number table the model was trained on:
    # fill gaps, cap outliers, rescale, one-hot encode, then line the columns up in training order.
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        frame = df.copy()
        # A /predict request may leave fields out; add them as empty so they get the default fill.
        for column in [*self.numeric, *self.categorical]:
            if column not in frame.columns:
                frame[column] = np.nan
        parts = []
        for column in self.numeric:
            # to_numeric(errors="coerce") turns bad text like " " into NaN instead of crashing,
            # then fillna uses the median saved at training time.
            values = pd.to_numeric(frame[column], errors="coerce").astype("float64").fillna(self.fill_values[column])
            if column in self.fences:
                lower, upper = self.fences[column]
                values = values.clip(lower=lower, upper=upper)
            # Same min-max scaling as training, using the saved min and range.
            parts.append(self.scale_params[column].apply(values).rename(column))
        for column in self.categorical:
            text = frame[column].astype("str").where(frame[column].notna())
            parts.append(pd.get_dummies(text, prefix=column, prefix_sep="_", dtype="int64"))
        wide = pd.concat(parts, axis=1)
        # reindex = force the exact training column list and order: missing columns become 0,
        # unknown extra columns (e.g. a value never seen in training) are dropped.
        return wide.reindex(columns=self.feature_columns, fill_value=0).astype("float64")


# Build an untrained model of the type chosen in pipeline.yaml (logistic regression by default).
def _make_model(cfg: PipelineConfig):
    if cfg.model.algorithm == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        # 200 trees; min_samples_leaf=3 stops trees memorising single customers (overfitting);
        # class_weight="balanced" makes the rarer leavers count more; random_state = repeatable results.
        return RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, class_weight="balanced", random_state=cfg.model.random_state, n_jobs=-1
        )
    from sklearn.linear_model import LogisticRegression

    # max_iter=1000 gives the solver enough rounds to settle on its answer.
    return LogisticRegression(class_weight="balanced", max_iter=1000, random_state=cfg.model.random_state)


# List the k columns the trained model leans on most, for the report.
def _top_features(model, columns: list[str], k: int = 10) -> list[dict[str, Any]]:
    # Logistic regression has coef_ (one weight per column): + pushes towards churn, - away from it.
    if hasattr(model, "coef_"):
        weights = model.coef_[0]
        # Sort by size ignoring the sign (np.abs), biggest first (the minus sign), keep k positions.
        order = np.argsort(-np.abs(weights))[:k]
        return [{"name": columns[i], "weight": float(weights[i])} for i in order]
    # Random forest has feature_importances_ instead (always positive, adds up to 1).
    weights = model.feature_importances_
    order = np.argsort(-weights)[:k]
    return [{"name": columns[i], "importance": float(weights[i])} for i in order]


# Train the model on this run's clean data and grade it on a held-back 20% "exam" set.
# Returns (bundle, report), or (None, report saying why) when the batch is too small to learn from.
def train_model(
    clean: pd.DataFrame, cfg: PipelineConfig, prep: PreprocessResult
) -> tuple[ModelBundle | None, TrainResult]:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import train_test_split

    target = cfg.dataset.target
    # The answer column as 1 (left) / 0 (stayed).
    y = (clean[target].astype(str) == cfg.dataset.positive_label).astype(int)
    counts = y.value_counts()
    # Safety checks: with only stayers, or very few leavers, a model cannot learn anything useful.
    if counts.size < 2:
        return None, TrainResult(skipped=True, reason="only one target class in this batch", algorithm=cfg.model.algorithm)
    if counts.min() < MIN_MINORITY_ROWS:
        reason = f"only {int(counts.min())} rows of the minority class (need {MIN_MINORITY_ROWS})"
        return None, TrainResult(skipped=True, reason=reason, algorithm=cfg.model.algorithm)

    # Encode once here only to learn the full list of model input columns (everything but the target).
    encoded = encode_features(clean, cfg)
    feature_columns = [c for c in encoded.columns if c != target]
    # Copy the cleaning rules from the preprocess step into the bundle so /predict reuses them.
    bundle = ModelBundle(
        algorithm=cfg.model.algorithm,
        model=_make_model(cfg),
        target=target,
        positive_label=cfg.dataset.positive_label,
        numeric=list(cfg.dataset.numeric),
        categorical=list(cfg.dataset.categorical),
        feature_columns=feature_columns,
        fill_values=dict(prep.fill_values),
        # Keep only real fences (upper > lower); a column with IQR 0 was never capped.
        fences={c: (o.lower, o.upper) for c, o in prep.outliers.items() if o.upper > o.lower},
        scale_params=dict(prep.scale_params),
    )
    # Training rows go through the exact same transform as /predict requests will.
    X = bundle.transform(clean)
    # Split into 80% to learn from and 20% exam; stratify=y keeps the churn share equal in both.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.model.test_size, random_state=cfg.model.random_state, stratify=y
    )
    # fit = learn from the training rows only; the exam rows stay unseen.
    bundle.model.fit(X_train, y_train)
    # predict_proba gives [P(stay), P(leave)] per row; [:, 1] keeps the "leave" column.
    probability = bundle.model.predict_proba(X_test)[:, 1]
    # Turn probabilities into yes/no using the 0.5 cut-off.
    predicted = (probability >= THRESHOLD).astype(int)

    # Grade the exam: compare the true answers (y_test) with the guesses.
    # zero_division=0 returns 0 instead of an error when the model flagged nobody.
    metrics = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision": float(precision_score(y_test, predicted, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, zero_division=0)),
        "f1": float(f1_score(y_test, predicted, zero_division=0)),
        # ROC-AUC uses the raw probabilities and needs both classes in the exam set.
        "roc_auc": float(roc_auc_score(y_test, probability)) if y_test.nunique() == 2 else None,
    }
    bundle.metrics = metrics
    result = TrainResult(
        skipped=False,
        algorithm=cfg.model.algorithm,
        rows_train=len(X_train),
        rows_test=len(X_test),
        metrics=metrics,
        # labels=[0, 1] fixes the order so the 2x2 grid is always [[TN, FP], [FN, TP]].
        confusion_matrix=confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
        top_features=_top_features(bundle.model, feature_columns),
    )
    return bundle, result


# Score new customers (a list of dicts, as sent in the /predict JSON body) with a saved bundle.
def predict(bundle: ModelBundle, records: list[dict[str, Any]]) -> list[Prediction]:
    if not records:
        return []
    # from_records turns a list of dicts into a table, one row per customer.
    X = bundle.transform(pd.DataFrame.from_records(records))
    probability = bundle.model.predict_proba(X)[:, 1]
    return [Prediction(churn_probability=float(p), churn=bool(p >= THRESHOLD)) for p in probability]
