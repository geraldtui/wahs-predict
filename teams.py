"""Resolving team identity.

match_data.csv has NO numeric team id column - teams are identified by
free-text names that change over the club's history (e.g. "Auckland
Warriors", "Warriors", "New Zealand Warriors" all refer to the same club).
team_data.csv provides a canonical "team_unique" name that we use as the
de-facto unique team identifier everywhere else in the pipeline.
"""

from __future__ import annotations

import logging

import pandas as pd

from data_sources import require_columns

logger = logging.getLogger(__name__)

WARRIORS_ABBR = "NZW"  # team_abbr in team_data.csv used to locate the club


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
