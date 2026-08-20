"""
Predict New Zealand Warriors NRL match outcomes.

Pipeline: load match/team data from a local clone of the uselessnrlstats
repo, isolate Warriors fixtures, engineer a handful of numeric features,
evaluate a Logistic Regression classifier with walk-forward (expanding
window) cross-validation, then use a model refit on all labelled data to
predict the earliest Warriors fixture that has no recorded score yet
("the next missing match_data game").

This file is just the entry point/orchestration - each stage of the
pipeline lives in its own module, read in the order the pipeline runs:
  data_sources.py  - where the CSVs are and how to load them safely
  teams.py         - resolving free-text team names to a canonical id
  matches.py       - filtering to Warriors fixtures, labelling wins
  features.py      - turning labelled matches into numeric features
  modeling.py       - training, walk-forward evaluation, bootstrap prediction

Data quirks this pipeline works around (verified against the live CSVs):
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
"""

from __future__ import annotations

import logging
import statistics
import sys

from data_sources import LADDER_DATA_PATH, MATCH_DATA_PATH, TEAM_DATA_PATH, load_csv
from features import (
    FEATURE_COLS,
    attach_head_to_head,
    attach_ladder_position,
    attach_opponent_form,
    attach_rest_days,
    build_ladder_history,
    build_missing_match_features,
    build_team_match_history,
    engineer_completed_features,
    fit_opponent_encoder,
)
from matches import canonicalize_and_filter, get_missing_matches, label_completed_matches
from modeling import (
    BOOTSTRAP_RANDOM_SEED,
    N_BOOTSTRAP_ITERATIONS,
    N_CV_SPLITS,
    bootstrap_predict_probabilities,
    walk_forward_evaluate,
)
from teams import build_team_name_lookup, resolve_warriors_id

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("warriors_predict")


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
            completed, X_pred, FEATURE_COLS, N_BOOTSTRAP_ITERATIONS, BOOTSTRAP_RANDOM_SEED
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
