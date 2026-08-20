"""Training, evaluating, and predicting with the Logistic Regression model."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

N_CV_SPLITS = 5  # walk-forward cross-validation folds for the accuracy estimate
N_BOOTSTRAP_ITERATIONS = 100  # how many times to refit-and-predict for the average
BOOTSTRAP_RANDOM_SEED = 42


def train_model(X: pd.DataFrame, y: pd.Series) -> tuple[LogisticRegression, StandardScaler]:
    if y.nunique() < 2:
        raise RuntimeError("Training data contains only one class - cannot fit a classifier")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_scaled, y)
    return model, scaler


def walk_forward_evaluate(
    df: pd.DataFrame, feature_cols: list[str], target_col: str, n_splits: int
) -> list[float]:
    """Expanding-window (walk-forward) cross-validation for chronological data.

    A single 80/20 split gives one accuracy number that depends heavily on
    which 20% of matches happened to land in the test set. TimeSeriesSplit
    instead carves the chronologically-sorted matches into n_splits
    forward-only folds: fold k trains on everything before it and tests on
    the next block, so every fold's "future" data is honestly held out and
    we get a distribution of accuracies rather than a single lucky/unlucky
    estimate.
    """
    if len(df) < (n_splits + 1) * 2:
        raise RuntimeError(
            f"Only {len(df)} matches available; too few for {n_splits} CV folds"
        )

    splitter = TimeSeriesSplit(n_splits=n_splits)
    accuracies: list[float] = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(df), start=1):
        train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
        if train_df[target_col].nunique() < 2:
            logger.warning("Skipping fold %d: training fold has a single class", fold)
            continue

        model, scaler = train_model(train_df[feature_cols], train_df[target_col])
        predictions = model.predict(scaler.transform(test_df[feature_cols]))
        fold_accuracy = accuracy_score(test_df[target_col], predictions)
        accuracies.append(fold_accuracy)

        logger.info(
            "Fold %d: train=%d matches (through %s), test=%d matches (%s to %s) -> accuracy %.4f",
            fold,
            len(train_df),
            train_df["date"].max().date(),
            len(test_df),
            test_df["date"].min().date(),
            test_df["date"].max().date(),
            fold_accuracy,
        )

    if not accuracies:
        raise RuntimeError("No valid CV folds produced - check class balance or n_splits")

    return accuracies


def bootstrap_predict_probabilities(
    completed: pd.DataFrame,
    X_pred: pd.DataFrame,
    feature_cols: list[str],
    n_iterations: int,
    random_seed: int,
) -> list[float]:
    """Refit on n_iterations bootstrap resamples of the completed matches and
    collect the predicted win probability each time.

    A single LogisticRegression fit is deterministic, so running the exact
    same prediction 100 times would just repeat one number. Resampling the
    training data (with replacement) before each fit instead measures how
    sensitive the prediction is to which historical matches happened to be
    available, which is what makes an "average of 100 runs" meaningful.
    """
    rng = np.random.default_rng(random_seed)
    n_rows = len(completed)
    probabilities: list[float] = []

    for _ in range(n_iterations):
        sample_idx = rng.integers(0, n_rows, size=n_rows)
        sample = completed.iloc[sample_idx]

        if sample["warriors_win"].nunique() < 2:
            continue  # skip degenerate resamples that happened to draw one class only

        model, scaler = train_model(sample[feature_cols], sample["warriors_win"])
        probabilities.append(model.predict_proba(scaler.transform(X_pred))[0, 1])

    if not probabilities:
        raise RuntimeError("Every bootstrap resample was degenerate (single class only)")

    return probabilities
