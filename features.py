"""Turning labelled matches into the numeric feature vectors the model trains on."""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

ROLLING_WINDOW = 5  # games considered for the rolling-form features
FEATURE_COLS = [
    "is_home",
    "opponent_id_encoded",
    "rolling_avg_points_scored",
    "rolling_avg_points_conceded",
]


def fit_opponent_encoder(df: pd.DataFrame) -> dict[str, int]:
    """Build a stable opponent-name -> integer-code mapping from completed matches."""
    codes, uniques = pd.factorize(df["opponent_id"])
    return {name: code for code, name in enumerate(uniques)}


def apply_opponent_encoder(df: pd.DataFrame, mapping: dict[str, int]) -> pd.Series:
    """Encode opponent ids using a fitted mapping; unseen opponents get a new code."""
    next_code = len(mapping)
    encoded = []
    for opponent in df["opponent_id"]:
        if opponent not in mapping:
            logger.warning("Opponent %r unseen in training data; assigning new code", opponent)
            mapping[opponent] = next_code
            next_code += 1
        encoded.append(mapping[opponent])
    return pd.Series(encoded, index=df.index)


def engineer_completed_features(df: pd.DataFrame, opponent_mapping: dict[str, int]) -> pd.DataFrame:
    """Add basic numeric features. Rolling stats use only prior games (no leakage)."""
    df = df.copy()
    df["opponent_id_encoded"] = apply_opponent_encoder(df, opponent_mapping)

    # Rolling averages of Warriors' own scoring/conceding form, shifted by
    # one game so the current match's result never leaks into its own features.
    df["rolling_avg_points_scored"] = (
        df["warriors_score"].shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean()
    )
    df["rolling_avg_points_conceded"] = (
        df["opponent_score"].shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean()
    )

    # The very first match has no history; back-fill with the dataset mean
    # so we don't have to drop the row (it sits in the training split anyway).
    for col in ("rolling_avg_points_scored", "rolling_avg_points_conceded"):
        df[col] = df[col].fillna(df[col].mean())

    return df


def build_missing_match_features(
    missing_row: pd.Series, completed_df: pd.DataFrame, opponent_mapping: dict[str, int]
) -> pd.DataFrame:
    """Build the same feature vector for a single not-yet-scored fixture."""
    recent = completed_df[completed_df["date"] < missing_row["date"]].tail(ROLLING_WINDOW)
    if recent.empty:
        # No history before this fixture; fall back to the overall completed-data mean.
        recent = completed_df

    one_row = pd.DataFrame([{"opponent_id": missing_row["opponent_id"]}])
    opponent_encoded = apply_opponent_encoder(one_row, opponent_mapping).iloc[0]

    features = {
        "is_home": missing_row["is_home"],
        "opponent_id_encoded": opponent_encoded,
        "rolling_avg_points_scored": recent["warriors_score"].mean(),
        "rolling_avg_points_conceded": recent["opponent_score"].mean(),
    }
    return pd.DataFrame([features])[FEATURE_COLS]
