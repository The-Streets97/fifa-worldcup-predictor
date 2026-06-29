"""
model_training.py
-----------------
Trains and compares two classifiers for FIFA match-outcome prediction:
    * sklearn ``RandomForestClassifier``
    * ``XGBClassifier``

Both are wrapped in a :class:`sklearn.pipeline.Pipeline` with a
``StandardScaler`` preprocessing step (harmless for RF, useful for XGB's
numerical stability on features of very different scales such as
``total_points`` vs ``win_rate``).

Validation
----------
We use :class:`sklearn.model_selection.TimeSeriesSplit` (5 folds) to evaluate
the models. Each fold trains on an expanding window of **past** matches and
validates on the next contiguous block — this is the only honest way to score
a match-prediction model, because a shuffled K-fold would leak future form
into past training folds.

Metrics
-------
* **Log Loss** — the primary metric. Our downstream Streamlit UI shows
  probabilities, so calibration matters more than raw accuracy.
* **Accuracy** — reported as a secondary, human-interpretable metric.

The winning model (lowest mean log-loss) is retrained on the **entire**
history and persisted along with its ``LabelEncoder`` and the
``GlobalAverages`` object into ``artifacts/model.joblib``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from data_preprocessing import (
    MODEL_FEATURE_COLS,
    GlobalAverages,
    build_feature_matrix,
)

ARTIFACTS_DIR: Path = Path("artifacts")
MODEL_PATH: Path = ARTIFACTS_DIR / "model.joblib"
N_SPLITS: int = 5
RANDOM_STATE: int = 42


@dataclass
class CVResult:
    """Cross-validation summary for one model."""
    name: str
    mean_log_loss: float
    std_log_loss: float
    mean_accuracy: float
    std_accuracy: float
    fold_log_losses: list[float]
    fold_accuracies: list[float]

    def __str__(self) -> str:
        return (
            f"{self.name:<20} "
            f"log-loss = {self.mean_log_loss:.4f} ± {self.std_log_loss:.4f}   "
            f"accuracy = {self.mean_accuracy:.4f} ± {self.std_accuracy:.4f}"
        )


def build_candidates() -> dict[str, Pipeline]:
    """Return the two candidate modelling pipelines to compare.

    Both classifiers are wrapped in CalibratedClassifierCV (isotonic regression,
    3-fold internal CV) so the predicted probabilities are well-calibrated for
    log-loss optimization and trustworthy display in the Streamlit UI.
    """
    rf = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("clf", CalibratedClassifierCV(
            estimator=RandomForestClassifier(
                n_estimators=400,
                max_depth=12,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                class_weight="balanced_subsample",
            ),
            method="isotonic",
            cv=3,
        )),
    ])
    xgb = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("clf", CalibratedClassifierCV(
            estimator=XGBClassifier(
                n_estimators=500,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="multi:softprob",
                eval_metric="mlogloss",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            method="isotonic",
            cv=3,
        )),
    ])
    return {"RandomForest": rf, "XGBoost": xgb}


def _fit_predict_fold(
    pipeline: Pipeline,
    X_train: pd.DataFrame, y_train: np.ndarray,
    X_val: pd.DataFrame,   y_val: np.ndarray,
    all_classes: np.ndarray,
) -> tuple[float, float]:
    """Fit one pipeline on a fold, return (log_loss, accuracy) on the val set."""
    pipeline.fit(X_train, y_train)
    proba = pipeline.predict_proba(X_val)
    preds = pipeline.predict(X_val)
    # Pass labels= to log_loss so folds with a missing class still align correctly.
    ll = log_loss(y_val, proba, labels=all_classes)
    acc = accuracy_score(y_val, preds)
    return ll, acc


def time_series_cv(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    name: str,
    n_splits: int = N_SPLITS,
) -> CVResult:
    """Evaluate a pipeline with TimeSeriesSplit, returning aggregated metrics."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    all_classes = np.unique(y)
    lls, accs = [], []
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]
        ll, acc = _fit_predict_fold(
            pipeline, X_tr, y_tr, X_va, y_va, all_classes
        )
        lls.append(ll)
        accs.append(acc)
        print(f"  [{name}] fold {fold}/{n_splits}: "
              f"log-loss={ll:.4f}  accuracy={acc:.4f}  "
              f"(train={len(X_tr):,}  val={len(X_va):,})")
    return CVResult(
        name=name,
        mean_log_loss=float(np.mean(lls)),
        std_log_loss=float(np.std(lls)),
        mean_accuracy=float(np.mean(accs)),
        std_accuracy=float(np.std(accs)),
        fold_log_losses=lls,
        fold_accuracies=accs,
    )


def train_and_select_best(
    features: pd.DataFrame,
) -> tuple[str, Pipeline, LabelEncoder, dict[str, CVResult]]:
    """
    Run TimeSeriesSplit CV on both candidates, pick the winner by mean
    log-loss, and refit it on the entire history.
    """
    features = features.sort_values("date").reset_index(drop=True)
    X = features[MODEL_FEATURE_COLS].copy()
    encoder = LabelEncoder().fit(features["outcome"])
    y = encoder.transform(features["outcome"])

    candidates = build_candidates()
    cv_results: dict[str, CVResult] = {}
    for name, pipe in candidates.items():
        print(f"\nCross-validating {name} ...")
        cv_results[name] = time_series_cv(pipe, X, y, name)

    winner_name = min(cv_results, key=lambda n: cv_results[n].mean_log_loss)
    winner = candidates[winner_name]
    print(f"\nWinner (lowest mean log-loss): {winner_name}")
    print("Refitting winner on full history ...")
    winner.fit(X, y)
    return winner_name, winner, encoder, cv_results


def save_model(
    model: Pipeline,
    encoder: LabelEncoder,
    globals_: GlobalAverages,
    model_name: str,
    cv_results: dict[str, CVResult],
    path: Path = MODEL_PATH,
) -> None:
    """Persist model + encoder + globals in a single joblib file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": model,
        "label_encoder": encoder,
        "global_averages": globals_,
        "model_name": model_name,
        "feature_cols": MODEL_FEATURE_COLS,
        "cv_results": {
            n: {
                "mean_log_loss": r.mean_log_loss,
                "std_log_loss":  r.std_log_loss,
                "mean_accuracy": r.mean_accuracy,
                "std_accuracy":  r.std_accuracy,
            }
            for n, r in cv_results.items()
        },
    }
    joblib.dump(payload, path)
    print(f"Saved: {path}")


def load_model(path: Path = MODEL_PATH) -> dict[str, Any]:
    """Load a previously saved model payload."""
    return joblib.load(path)


def main() -> None:
    print("Building feature matrix ...")
    features, globals_ = build_feature_matrix(
        Path("data/raw/results.csv"),
        Path("data/raw/fifa_ranking.csv"),
    )
    print(f"  {len(features):,} matches, {len(MODEL_FEATURE_COLS)} features")

    name, model, encoder, cv_results = train_and_select_best(features)

    print("\nFinal CV summary:")
    for result in cv_results.values():
        print(" ", result)

    save_model(model, encoder, globals_, name, cv_results)


if __name__ == "__main__":
    main()
