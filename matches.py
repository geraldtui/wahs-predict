"""Filtering match_data.csv down to Warriors fixtures and labelling results."""

from __future__ import annotations

import logging

import pandas as pd

from data_sources import require_columns

logger = logging.getLogger(__name__)


def canonicalize_and_filter(
    match_data: pd.DataFrame, name_lookup: dict[str, str], warriors_id: str
) -> pd.DataFrame:
    """Keep every Warriors fixture (played or not) with canonical team ids."""
    required = [
        "date",
        "match_id",
        "round",
        "competition_year",
        "home_team",
        "away_team",
        "home_team_score",
        "away_team_score",
    ]
    require_columns(match_data, required, "match_data")

    df = match_data.copy()
    df["home_team_id"] = df["home_team"].map(name_lookup).fillna(df["home_team"])
    df["away_team_id"] = df["away_team"].map(name_lookup).fillna(df["away_team"])

    is_warriors_match = (df["home_team_id"] == warriors_id) | (
        df["away_team_id"] == warriors_id
    )
    df = df.loc[is_warriors_match].copy()
    if df.empty:
        raise RuntimeError("No Warriors matches found after filtering - check team ids")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["home_team_score"] = pd.to_numeric(df["home_team_score"], errors="coerce")
    df["away_team_score"] = pd.to_numeric(df["away_team_score"], errors="coerce")

    before = len(df)
    df = df.dropna(subset=["date"])
    dropped = before - len(df)
    if dropped:
        logger.warning("Dropped %d Warriors rows with an unparseable date", dropped)

    df = df.sort_values(["date", "match_id"]).reset_index(drop=True)
    df["is_home"] = (df["home_team_id"] == warriors_id).astype(int)
    df["opponent_id"] = df["away_team_id"].where(df["is_home"] == 1, df["home_team_id"])
    return df


def label_completed_matches(filtered: pd.DataFrame) -> pd.DataFrame:
    """From all Warriors fixtures, keep only those with a recorded score and label them."""
    df = filtered.dropna(subset=["home_team_score", "away_team_score"]).copy()
    if df.empty:
        raise RuntimeError("No completed Warriors matches (with scores) available")

    df["warriors_score"] = df["home_team_score"].where(
        df["is_home"] == 1, df["away_team_score"]
    )
    df["opponent_score"] = df["away_team_score"].where(
        df["is_home"] == 1, df["home_team_score"]
    )
    # Target: 1 = win, 0 = loss or draw.
    df["warriors_win"] = (df["warriors_score"] > df["opponent_score"]).astype(int)

    logger.info(
        "Labelled %d completed Warriors matches (%d wins, %d losses/draws)",
        len(df),
        df["warriors_win"].sum(),
        (df["warriors_win"] == 0).sum(),
    )
    return df


def get_missing_matches(filtered: pd.DataFrame) -> pd.DataFrame:
    """Warriors fixtures in match_data.csv that have no recorded score yet."""
    missing = filtered[
        filtered["home_team_score"].isna() | filtered["away_team_score"].isna()
    ].copy()
    return missing.sort_values(["date", "match_id"]).reset_index(drop=True)
