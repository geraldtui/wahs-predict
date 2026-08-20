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
    "warriors_ladder_position_normalized",
    "days_since_last_game",
]
LEAGUE_AVERAGE_WIN_RATE = 0.5  # fallback for teams/match-ups with no prior recorded games
NEUTRAL_LADDER_POSITION = 0.5  # fallback: mid-table, for when no standing is available
TYPICAL_REST_DAYS = 7.0  # fallback: a standard one-week turnaround between rounds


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


def build_ladder_history(ladder_data: pd.DataFrame, name_lookup: dict[str, str]) -> pd.DataFrame:
    """Ladder standing per (competition_year, round, team), normalized to a
    0 (top of table) - 1 (bottom) scale so competitions of different sizes
    are comparable - the league has ranged from 8 to 20 teams across the
    Warriors' 31-year history.
    """
    require_columns(
        ladder_data, ["competition_year", "year", "round", "ladder_position", "team"], "ladder_round_data"
    )

    df = ladder_data.copy()
    df["team_id"] = df["team"].map(name_lookup).fillna(df["team"])
    teams_per_round = df.groupby(["competition_year", "round"])["team_id"].transform("nunique")
    denominator = (teams_per_round - 1).replace(0, 1)  # avoid divide-by-zero for 1-team edge cases
    df["ladder_position_normalized"] = (df["ladder_position"] - 1) / denominator

    logger.info(
        "Built ladder history: %d (competition_year, round, team) standings",
        len(df),
    )
    return df[["competition_year", "year", "round", "team_id", "ladder_position_normalized"]]


def attach_ladder_position(
    df: pd.DataFrame, ladder_history: pd.DataFrame, warriors_id: str
) -> pd.DataFrame:
    """Attach the Warriors' own normalized ladder standing entering each match.

    Always uses a standing recorded BEFORE the match, never the round
    it's part of (that round's ladder row already reflects this match's
    own result, which would leak the answer):
      - regular-season round N (N > 1): standing after round N-1, same season
      - finals rounds (round has no number, e.g. "Grand Final"): the last
        regular-season standing recorded that season
      - round 1 of a season: how the Warriors finished the previous season
      - none of the above available: a neutral mid-table default
    """
    df = df.copy()
    df["round_number"] = df["round"].str.extract(r"(\d+)")[0].astype(float)
    df["prior_round"] = df["round_number"] - 1
    df["match_year"] = pd.to_datetime(df["date"]).dt.year

    warriors_ladder = ladder_history[ladder_history["team_id"] == warriors_id]

    prior_round_lookup = warriors_ladder.rename(
        columns={"round": "prior_round", "ladder_position_normalized": "pos_prior_round"}
    )[["competition_year", "prior_round", "pos_prior_round"]]
    df = df.merge(prior_round_lookup, on=["competition_year", "prior_round"], how="left")

    season_end_lookup = (
        warriors_ladder.sort_values("round")
        .groupby("competition_year")
        .tail(1)[["competition_year", "ladder_position_normalized"]]
        .rename(columns={"ladder_position_normalized": "pos_season_end"})
    )
    df = df.merge(season_end_lookup, on="competition_year", how="left")

    prev_season_end_lookup = (
        warriors_ladder.sort_values("round")
        .groupby("year")
        .tail(1)[["year", "ladder_position_normalized"]]
        .rename(columns={"ladder_position_normalized": "pos_prev_season"})
    )
    prev_season_end_lookup["match_year"] = prev_season_end_lookup["year"] + 1
    df = df.merge(
        prev_season_end_lookup[["match_year", "pos_prev_season"]], on="match_year", how="left"
    )

    is_round_one = df["round_number"] == 1
    is_finals = df["round_number"].isna()

    df["warriors_ladder_position_normalized"] = df["pos_prior_round"]
    df.loc[is_finals, "warriors_ladder_position_normalized"] = df.loc[is_finals, "pos_season_end"]
    df.loc[is_round_one, "warriors_ladder_position_normalized"] = df.loc[is_round_one, "pos_prev_season"]
    df["warriors_ladder_position_normalized"] = df["warriors_ladder_position_normalized"].fillna(
        NEUTRAL_LADDER_POSITION
    )

    return df.drop(
        columns=["round_number", "prior_round", "match_year", "pos_prior_round", "pos_season_end", "pos_prev_season"]
    )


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


def attach_rest_days(df: pd.DataFrame) -> pd.DataFrame:
    """Days since the Warriors' previous match (any competition), entering
    this one - a proxy for fatigue and, for an Auckland-based club flying
    to every away fixture, recovery/travel time.
    """
    df = df.copy()
    df["days_since_last_game"] = df["date"].diff().dt.days
    df["days_since_last_game"] = df["days_since_last_game"].fillna(TYPICAL_REST_DAYS)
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
    ladder_history: pd.DataFrame,
    warriors_id: str,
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

    ladder_row = pd.DataFrame(
        [{"competition_year": missing_row["competition_year"], "round": missing_row["round"], "date": missing_row["date"]}]
    )
    ladder_row = attach_ladder_position(ladder_row, ladder_history, warriors_id)
    warriors_ladder_position_normalized = ladder_row["warriors_ladder_position_normalized"].iloc[0]

    prior_games = completed_df[completed_df["date"] < missing_row["date"]]
    if prior_games.empty:
        days_since_last_game = TYPICAL_REST_DAYS
    else:
        days_since_last_game = (missing_row["date"] - prior_games["date"].max()).days

    features = {
        "is_home": missing_row["is_home"],
        "opponent_id_encoded": opponent_encoded,
        "rolling_avg_points_scored": recent["warriors_score"].mean(),
        "rolling_avg_points_conceded": recent["opponent_score"].mean(),
        "opponent_recent_win_rate": opponent_recent_win_rate,
        "head_to_head_win_rate": head_to_head_win_rate,
        "warriors_ladder_position_normalized": warriors_ladder_position_normalized,
        "days_since_last_game": days_since_last_game,
    }
    return pd.DataFrame([features])[FEATURE_COLS]
