"""Turning labelled matches into the numeric feature vectors the model trains on."""

from __future__ import annotations

import logging

import pandas as pd

from data_sources import require_columns

logger = logging.getLogger(__name__)

ROLLING_WINDOW = 5  # games considered for the rolling-form features
FEATURE_COLS = [
    "is_home",
    "opponent_id_encoded",
    "rolling_avg_points_scored",
    "rolling_avg_points_conceded",
    "opponent_recent_win_rate",
    "head_to_head_win_rate",
]
LEAGUE_AVERAGE_WIN_RATE = 0.5  # fallback for teams/match-ups with no prior recorded games


def build_team_match_history(
    match_data: pd.DataFrame, name_lookup: dict[str, str]
) -> pd.DataFrame:
    """Long-format history (one row per team per completed match, league-wide).

    Used to compute an opponent's OWN recent form - their win rate over
    their last few games against anyone, not just against the Warriors -
    since the Warriors-only slice of the data doesn't show how the rest of
    each opponent's season has been going.
    """
    required = [
        "date",
        "match_id",
        "home_team",
        "away_team",
        "home_team_score",
        "away_team_score",
    ]
    require_columns(match_data, required, "match_data")

    df = match_data.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["home_team_score"] = pd.to_numeric(df["home_team_score"], errors="coerce")
    df["away_team_score"] = pd.to_numeric(df["away_team_score"], errors="coerce")
    df["home_team_id"] = df["home_team"].map(name_lookup).fillna(df["home_team"])
    df["away_team_id"] = df["away_team"].map(name_lookup).fillna(df["away_team"])
    df = df.dropna(subset=["date", "home_team_score", "away_team_score"])

    home_rows = pd.DataFrame(
        {
            "match_id": df["match_id"],
            "date": df["date"],
            "team_id": df["home_team_id"],
            "team_score": df["home_team_score"],
            "opponent_score": df["away_team_score"],
        }
    )
    away_rows = pd.DataFrame(
        {
            "match_id": df["match_id"],
            "date": df["date"],
            "team_id": df["away_team_id"],
            "team_score": df["away_team_score"],
            "opponent_score": df["home_team_score"],
        }
    )
    history = pd.concat([home_rows, away_rows], ignore_index=True)
    history["team_win"] = (history["team_score"] > history["opponent_score"]).astype(int)
    history = history.sort_values(["team_id", "date", "match_id"]).reset_index(drop=True)

    logger.info(
        "Built league-wide team match history: %d team-match rows across %d teams",
        len(history),
        history["team_id"].nunique(),
    )
    return history


def attach_opponent_form(df: pd.DataFrame, team_history: pd.DataFrame) -> pd.DataFrame:
    """Attach each opponent's own rolling win rate entering that specific match."""
    per_team_form = team_history.copy()
    # Shift by one so a team's form entering match_id excludes that match's own result.
    per_team_form["opponent_recent_win_rate"] = (
        per_team_form.groupby("team_id")["team_win"]
        .transform(lambda s: s.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean())
    )
    lookup = per_team_form[["match_id", "team_id", "opponent_recent_win_rate"]].rename(
        columns={"team_id": "opponent_id"}
    )

    merged = df.merge(lookup, on=["match_id", "opponent_id"], how="left")
    missing = merged["opponent_recent_win_rate"].isna().sum()
    if missing:
        logger.warning(
            "%d rows missing opponent recent-form data; filling with league average (%.2f)",
            missing,
            LEAGUE_AVERAGE_WIN_RATE,
        )
    merged["opponent_recent_win_rate"] = merged["opponent_recent_win_rate"].fillna(
        LEAGUE_AVERAGE_WIN_RATE
    )
    return merged


def attach_head_to_head(df: pd.DataFrame) -> pd.DataFrame:
    """Warriors' all-time win rate against this specific opponent, entering this match.

    Head-to-head meetings are infrequent (often 1-2 per season), so a
    5-game rolling window would frequently span a decade or more. An
    expanding (all-time-to-date) mean is a more sensible summary of "how
    has this match-up historically gone" than a short rolling window.
    """
    df = df.copy()
    df["head_to_head_win_rate"] = (
        df.groupby("opponent_id")["warriors_win"]
        .transform(lambda s: s.shift(1).expanding().mean())
    )
    df["head_to_head_win_rate"] = df["head_to_head_win_rate"].fillna(LEAGUE_AVERAGE_WIN_RATE)
    return df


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
    missing_row: pd.Series,
    completed_df: pd.DataFrame,
    opponent_mapping: dict[str, int],
    team_history: pd.DataFrame,
) -> pd.DataFrame:
    """Build the same feature vector for a single not-yet-scored fixture."""
    recent = completed_df[completed_df["date"] < missing_row["date"]].tail(ROLLING_WINDOW)
    if recent.empty:
        # No history before this fixture; fall back to the overall completed-data mean.
        recent = completed_df

    one_row = pd.DataFrame([{"opponent_id": missing_row["opponent_id"]}])
    opponent_encoded = apply_opponent_encoder(one_row, opponent_mapping).iloc[0]

    # This fixture has no score yet, so it never made it into team_history;
    # look up the opponent's last ROLLING_WINDOW games strictly before this date instead.
    opponent_recent = team_history[
        (team_history["team_id"] == missing_row["opponent_id"])
        & (team_history["date"] < missing_row["date"])
    ].tail(ROLLING_WINDOW)
    opponent_recent_win_rate = (
        opponent_recent["team_win"].mean() if not opponent_recent.empty else LEAGUE_AVERAGE_WIN_RATE
    )

    head_to_head = completed_df[
        (completed_df["opponent_id"] == missing_row["opponent_id"])
        & (completed_df["date"] < missing_row["date"])
    ]
    head_to_head_win_rate = (
        head_to_head["warriors_win"].mean() if not head_to_head.empty else LEAGUE_AVERAGE_WIN_RATE
    )

    features = {
        "is_home": missing_row["is_home"],
        "opponent_id_encoded": opponent_encoded,
        "rolling_avg_points_scored": recent["warriors_score"].mean(),
        "rolling_avg_points_conceded": recent["opponent_score"].mean(),
        "opponent_recent_win_rate": opponent_recent_win_rate,
        "head_to_head_win_rate": head_to_head_win_rate,
    }
    return pd.DataFrame([features])[FEATURE_COLS]
