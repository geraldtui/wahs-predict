"""
Predict New Zealand Warriors NRL match outcomes.

Pipeline: load match/team data from a local clone of the uselessnrlstats
repo, isolate Warriors fixtures, engineer a handful of numeric features,
evaluate a Logistic Regression classifier with walk-forward (expanding
window) cross-validation, then use a model refit on all labelled data to
predict the earliest Warriors fixture that has no recorded score yet
("the next missing match_data game").

Data quirks this script works around (verified against the live CSVs):
  - match_data.csv has NO numeric team id column. Teams are identified by
    free-text names that change over the club's history (e.g. "Auckland
    Warriors", "Warriors", "New Zealand Warriors" all refer to the same
    club). team_data.csv provides a canonical "team_unique" name that we
    use as the de-facto unique team identifier.
  - The raw URLs in the original request point one directory too shallow
    (github.com/.../cleaned_data/match_data.csv returns 404). The real
    files live under cleaned_data/nrl/.
  - A small number of Warriors rows have NA scores. These are fixtures
    the scrape hasn't recorded a result for yet - they are what we treat
    as "missing" games to predict, rather than genuinely future fixtures.

Data source: a local sparse clone of the repo, set up with:
    git clone --filter=blob:none --no-checkout --depth 1 \\
        https://github.com/uselessnrlstats/uselessnrlstats.git uselessnrlstats
    cd uselessnrlstats && git sparse-checkout init --cone \\
        && git sparse-checkout set cleaned_data && git checkout main
Re-run `git -C uselessnrlstats pull` to refresh the data.
"""

from __future__ import annotations

import logging
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("warriors_predict")

REPO_DIR = Path(__file__).resolve().parent / "uselessnrlstats"
MATCH_DATA_PATH = REPO_DIR / "cleaned_data" / "nrl" / "match_data.csv"
TEAM_DATA_PATH = REPO_DIR / "cleaned_data" / "nrl" / "team_data.csv"
LADDER_DATA_PATH = REPO_DIR / "cleaned_data" / "nrl" / "ladder_round_data.csv"

WARRIORS_ABBR = "NZW"  # team_abbr in team_data.csv used to locate the club
ROLLING_WINDOW = 5  # games considered for the rolling-form features
N_CV_SPLITS = 5  # walk-forward cross-validation folds for the accuracy estimate
N_BOOTSTRAP_ITERATIONS = 100  # how many times to refit-and-predict for the average
BOOTSTRAP_RANDOM_SEED = 42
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


def load_csv(path: Path, description: str) -> pd.DataFrame:
    """Load a CSV from the local repo clone into a DataFrame, with clear failure modes."""
    if not path.exists():
        raise RuntimeError(
            f"{description} not found at {path}. Clone the data repo first:\n"
            f"  git clone --filter=blob:none --no-checkout --depth 1 "
            f"https://github.com/uselessnrlstats/uselessnrlstats.git {REPO_DIR.name}\n"
            f"  cd {REPO_DIR.name} && git sparse-checkout init --cone "
            f"&& git sparse-checkout set cleaned_data && git checkout main"
        )

    try:
        df = pd.read_csv(path)
    except pd.errors.ParserError as exc:
        raise RuntimeError(f"Could not parse {description} as CSV") from exc
    except OSError as exc:
        raise RuntimeError(f"Could not read {description} from {path}") from exc

    if df.empty:
        raise RuntimeError(f"{description} loaded but contains no rows")

    logger.info("Loaded %s: %d rows, %d columns", description, len(df), len(df.columns))
    return df


def require_columns(df: pd.DataFrame, columns: list[str], description: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise RuntimeError(f"{description} is missing expected columns: {missing}")


def build_team_name_lookup(team_data: pd.DataFrame) -> dict[str, str]:
    """Map every historical team name/short-name onto its canonical team_unique."""
    require_columns(team_data, ["team_short", "team_name", "team_unique"], "team_data")

    lookup: dict[str, str] = {}
    for _, row in team_data.iterrows():
        canonical = row["team_unique"]
        for alias_col in ("team_short", "team_name", "team_unique"):
            alias = row[alias_col]
            if isinstance(alias, str) and alias.strip():
                lookup[alias] = canonical
    return lookup


def resolve_warriors_id(team_data: pd.DataFrame) -> str:
    """Find the Warriors' canonical unique identifier (team_unique) via team_abbr."""
    require_columns(team_data, ["team_abbr", "team_unique"], "team_data")

    matches = team_data.loc[team_data["team_abbr"] == WARRIORS_ABBR, "team_unique"]
    if matches.empty:
        raise RuntimeError(
            f"Could not find a team with abbr '{WARRIORS_ABBR}' in team_data.csv"
        )

    warriors_id = matches.iloc[0]
    logger.info("Resolved Warriors unique id: %r", warriors_id)
    return warriors_id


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


def bootstrap_predict_probabilities(
    completed: pd.DataFrame, X_pred: pd.DataFrame, n_iterations: int, random_seed: int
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

        model, scaler = train_model(sample[FEATURE_COLS], sample["warriors_win"])
        probabilities.append(model.predict_proba(scaler.transform(X_pred))[0, 1])

    if not probabilities:
        raise RuntimeError("Every bootstrap resample was degenerate (single class only)")

    return probabilities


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


def train_model(X: pd.DataFrame, y: pd.Series) -> tuple[LogisticRegression, StandardScaler]:
    if y.nunique() < 2:
        raise RuntimeError("Training data contains only one class - cannot fit a classifier")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_scaled, y)
    return model, scaler


def main() -> int:
    try:
        match_data = load_csv(MATCH_DATA_PATH, "match_data.csv")
        team_data = load_csv(TEAM_DATA_PATH, "team_data.csv")
        ladder_data = load_csv(LADDER_DATA_PATH, "ladder_round_data.csv")

        warriors_id = resolve_warriors_id(team_data)
        name_lookup = build_team_name_lookup(team_data)

        filtered = canonicalize_and_filter(match_data, name_lookup, warriors_id)
        completed = label_completed_matches(filtered)

        team_history = build_team_match_history(match_data, name_lookup)
        ladder_history = build_ladder_history(ladder_data, name_lookup)

        opponent_mapping = fit_opponent_encoder(completed)
        completed = engineer_completed_features(completed, opponent_mapping)
        completed = attach_opponent_form(completed, team_history)
        completed = attach_head_to_head(completed)
        completed = attach_ladder_position(completed, ladder_history, warriors_id)
        completed = attach_rest_days(completed)

        # 1. Evaluate via walk-forward cross-validation instead of one 80/20 split.
        fold_accuracies = walk_forward_evaluate(
            completed, FEATURE_COLS, "warriors_win", N_CV_SPLITS
        )
        mean_accuracy = statistics.mean(fold_accuracies)
        std_accuracy = statistics.pstdev(fold_accuracies)
        print(
            f"Walk-forward CV accuracy: {mean_accuracy:.4f} (std dev {std_accuracy:.4f}) "
            f"across {len(fold_accuracies)} folds"
        )

        missing = get_missing_matches(filtered)
        if missing.empty:
            print("No missing (unscored) Warriors matches found in match_data.csv.")
            return 0

        next_match = missing.iloc[0]
        opponent_name = next_match["opponent_id"]
        venue = "home" if next_match["is_home"] == 1 else "away"

        # 2. Build the fixture's features once, then refit N_BOOTSTRAP_ITERATIONS
        # models on resampled training data and average their win probabilities.
        X_pred = build_missing_match_features(
            next_match, completed, opponent_mapping, team_history, ladder_history, warriors_id
        )
        probabilities = bootstrap_predict_probabilities(
            completed, X_pred, N_BOOTSTRAP_ITERATIONS, BOOTSTRAP_RANDOM_SEED
        )
        avg_probability = statistics.mean(probabilities)
        std_probability = statistics.pstdev(probabilities)
        win_votes = sum(1 for p in probabilities if p >= 0.5)
        predicted_label = "WIN" if avg_probability >= 0.5 else "LOSS/DRAW"

        print()
        print("Next missing match_data game for the Warriors:")
        print(f"  Date:      {next_match['date'].date()}")
        print(f"  Round:     {next_match['round']}")
        print(f"  Fixture:   Warriors ({venue}) vs {opponent_name}")
        print(f"  Bootstrap runs:  {len(probabilities)}/{N_BOOTSTRAP_ITERATIONS} (degenerate resamples skipped)")
        print(f"  Average P(win):  {avg_probability:.3f}  (std dev {std_probability:.3f})")
        print(f"  WIN predicted in {win_votes}/{len(probabilities)} runs")
        print(f"  Final prediction: {predicted_label}")
        return 0

    except RuntimeError as exc:
        logger.error("Pipeline failed: %s", exc)
        return 1
    except Exception:
        logger.exception("Unexpected error while running the pipeline")
        return 1


if __name__ == "__main__":
    sys.exit(main())
