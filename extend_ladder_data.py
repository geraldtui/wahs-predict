"""
Extend ladder_round_data.csv forward using freshly-scored match results.

ladder_round_data.csv isn't scraped - the repo's own produce_ladders.R
computes it from match_data.csv: 2 points per win, 1 per draw/bye, 0 per
loss, cumulative through the season, ranked by (points, score_diff,
score_for, score_against) descending within each round. This script
replicates that same formula in Python to extend the ladder from wherever
it currently stops through the last fully-scored round, so it stays in
sync after update_match_data.py brings in new results.

Deliberately does NOT replicate produce_ladders.R's ~10 historical
special-case point deductions (salary cap breaches, etc.) - those are all
dated well before 2026 and only apply to rounds already present in the
file, which this script never touches or recomputes.

Run this after update_match_data.py:
    .venv/bin/python3 update_match_data.py
    .venv/bin/python3 extend_ladder_data.py

Safe to re-run: it only ever appends rounds strictly after whatever is
already in the file, and only for rounds where every match has a score.
"""

from __future__ import annotations

import sys

import pandas as pd

LADDER_CSV = "uselessnrlstats/cleaned_data/nrl/ladder_round_data.csv"
MATCH_DATA_CSV = "uselessnrlstats/cleaned_data/nrl/match_data.csv"
COMPETITION_YEAR = "NRL Premiership 2026"
SEASON = 2026

POINTS = {"W": 2, "L": 0, "D": 1, "B": 2}


def load_season_matches(match_data_path: str) -> pd.DataFrame:
    match_data = pd.read_csv(match_data_path)
    season = match_data[match_data["competition_year"] == COMPETITION_YEAR].copy()
    season = season[season["round"].str.match(r"^Round \d+$", na=False)]
    season["round_number"] = season["round"].str.extract(r"(\d+)").astype(int)
    return season


def compute_round_results(season: pd.DataFrame, round_number: int, all_teams: set[str]) -> pd.DataFrame:
    """Per-team W/L/D/B result and score for/against for a single round."""
    round_matches = season[season["round_number"] == round_number]

    home = round_matches[["home_team", "home_team_score", "away_team_score"]].rename(
        columns={"home_team": "team", "home_team_score": "score_for", "away_team_score": "score_against"}
    )
    away = round_matches[["away_team", "away_team_score", "home_team_score"]].rename(
        columns={"away_team": "team", "away_team_score": "score_for", "home_team_score": "score_against"}
    )
    played = pd.concat([home, away], ignore_index=True)
    played["result"] = played.apply(
        lambda r: "W" if r["score_for"] > r["score_against"] else ("L" if r["score_for"] < r["score_against"] else "D"),
        axis=1,
    )

    bye_teams = all_teams - set(played["team"])
    byes = pd.DataFrame(
        [{"team": t, "score_for": 0, "score_against": 0, "result": "B"} for t in bye_teams]
    )
    return pd.concat([played, byes], ignore_index=True)


def extend_ladder(ladder_path: str, match_data_path: str) -> int:
    ladder = pd.read_csv(ladder_path)
    season_ladder = ladder[ladder["competition_year"] == COMPETITION_YEAR]
    if season_ladder.empty:
        raise RuntimeError(f"No existing ladder rows found for {COMPETITION_YEAR!r} to extend from")
    last_computed_round = int(season_ladder["round"].max())

    season_matches = load_season_matches(match_data_path)
    if season_matches.empty:
        raise RuntimeError(f"No {COMPETITION_YEAR!r} matches found in match_data.csv")

    fully_scored = season_matches.groupby("round_number").apply(
        lambda g: g["home_team_score"].notna().all() and g["away_team_score"].notna().all()
    )
    scored_rounds = sorted(r for r, ok in fully_scored.items() if ok and r > last_computed_round)
    if not scored_rounds:
        print(f"Ladder already up to date through Round {last_computed_round}; nothing fully-scored to add.")
        return 0

    all_teams = set(season_matches["home_team"]) | set(season_matches["away_team"])

    # Baseline cumulative stats: the last already-computed round's ladder rows.
    baseline = season_ladder[season_ladder["round"] == last_computed_round].set_index("team")
    cumulative = {
        team: {
            "points": int(baseline.loc[team, "points"]),
            "played": int(baseline.loc[team, "played"]),
            "wins": int(baseline.loc[team, "wins"]),
            "losses": int(baseline.loc[team, "losses"]),
            "draws": int(baseline.loc[team, "draws"]),
            "byes": int(baseline.loc[team, "byes"]),
            "score_for": int(baseline.loc[team, "score_for"]),
            "score_against": int(baseline.loc[team, "score_against"]),
        }
        for team in all_teams
    }

    new_rows = []
    for round_number in scored_rounds:
        round_results = compute_round_results(season_matches, round_number, all_teams)
        for team in all_teams:
            team_rows = round_results[round_results["team"] == team]
            round_points = sum(POINTS[r] for r in team_rows["result"])
            round_played = int((team_rows["result"] != "B").sum())
            round_wins = int((team_rows["result"] == "W").sum())
            round_losses = int((team_rows["result"] == "L").sum())
            round_draws = int((team_rows["result"] == "D").sum())
            round_byes = int((team_rows["result"] == "B").sum())
            round_for = int(team_rows["score_for"].sum())
            round_against = int(team_rows["score_against"].sum())

            c = cumulative[team]
            c["points"] += round_points
            c["played"] += round_played
            c["wins"] += round_wins
            c["losses"] += round_losses
            c["draws"] += round_draws
            c["byes"] += round_byes
            c["score_for"] += round_for
            c["score_against"] += round_against

            new_rows.append(
                {
                    "competition_year": COMPETITION_YEAR,
                    "year": SEASON,
                    "round": round_number,
                    "team": team,
                    "points": c["points"],
                    "played": c["played"],
                    "wins": c["wins"],
                    "losses": c["losses"],
                    "draws": c["draws"],
                    "byes": c["byes"],
                    "score_for": c["score_for"],
                    "score_against": c["score_against"],
                    "score_diff": c["score_for"] - c["score_against"],
                }
            )

    new_df = pd.DataFrame(new_rows)
    new_df = new_df.sort_values(
        ["round", "points", "score_diff", "score_for", "score_against"],
        ascending=[True, False, False, False, False],
    )
    new_df["ladder_position"] = new_df.groupby("round").cumcount() + 1
    new_df = new_df[
        [
            "competition_year", "year", "round", "ladder_position", "team",
            "points", "played", "wins", "losses", "draws", "byes",
            "score_for", "score_against", "score_diff",
        ]
    ]

    combined = pd.concat([ladder, new_df], ignore_index=True)
    combined.to_csv(ladder_path, index=False)

    print(f"Extended ladder from Round {last_computed_round} through Round {scored_rounds[-1]} "
          f"({len(scored_rounds)} rounds, {len(new_df)} rows added)")
    return len(new_df)


def main() -> int:
    try:
        extend_ladder(LADDER_CSV, MATCH_DATA_CSV)
        return 0
    except RuntimeError as exc:
        print(f"Ladder extension failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
