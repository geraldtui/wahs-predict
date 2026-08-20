"""
Update the local match_data.csv clone with fresh results, LEAGUE-WIDE.

The uselessnrlstats repo (our data source, cloned into ./uselessnrlstats)
is scraped from rugbyleagueproject.org, but its own scrape can fall
behind the live season - as of this writing its last commit was stuck at
Round 16 of a 27-round season. This script re-scrapes the current NRL
season's results page from rugbyleagueproject.org directly (same source,
same team-name/match-id conventions) and patches match_data.csv in place:
existing placeholder rows (score = NA) get filled in, and matches that
didn't exist as rows yet get inserted.

Deliberately covers EVERY team's matches, not just the Warriors': two
features depend on full league data to be accurate for recent rounds -
opponent_recent_win_rate needs every opponent's own match history, and
the ladder-position feature (see extend_ladder_data.py) needs every
team's results to compute standings. An earlier version of this script
only scraped Warriors rows, which silently left every other team's
recent-form data stale past Round 16 - this version fixes that.

Run it any time you want fresher data (e.g. weekly, as the season
progresses):
    .venv/bin/python3 update_match_data.py
    .venv/bin/python3 extend_ladder_data.py   # after this, to refresh the ladder too

Safe to re-run: matches already scored are skipped, matches with an
unchanged score are left alone, and everything is matched by
rugbyleagueproject.org's own match_id so there's no duplication risk.
"""

from __future__ import annotations

import datetime as dt
import re
import sys

import pandas as pd
import requests
from bs4 import BeautifulSoup

# rugbyleagueproject.org's internal competition ID for the "2026 Telstra
# NRL Premiership" season. Find the current season's ID at
# https://www.rugbyleagueproject.org/competitions/nrl/seasons.html if this
# script is reused for a later season.
COMPETITION_ID = 3183
RESULTS_URL = f"https://www.rugbyleagueproject.org/competitions/{COMPETITION_ID}/results.html"
MATCH_DATA_CSV = "uselessnrlstats/cleaned_data/nrl/match_data.csv"
TEAM_DATA_CSV = "uselessnrlstats/cleaned_data/nrl/team_data.csv"
SEASON_START_MONTH = 3  # NRL seasons open in March
SEASON_START_YEAR = 2026
REQUEST_TIMEOUT_SECS = 30

WEEKDAY_ABBR = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}


def fetch_results_page(url: str) -> str:
    try:
        response = requests.get(url, timeout=REQUEST_TIMEOUT_SECS)
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Could not fetch {url}: {exc}") from exc
    return response.text


def parse_season_rows(html: str) -> list[dict]:
    """Extract every match row from the season results table, in order.

    Dates on the page are given as a bare day-of-month (e.g. "27") that
    only shows the month when it changes (e.g. "Jul 10"), so the month is
    tracked incrementally and cross-checked against the page's own
    weekday label (e.g. "Fri") - a mismatch means our month tracking has
    drifted and raises rather than silently writing a wrong date.
    """
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", class_="list")
    if table is None:
        raise RuntimeError("Results table not found - page layout may have changed")
    rows = table.find_all("tr")

    current_round_label = None
    parsed: list[dict] = []
    current_month, current_year = SEASON_START_MONTH, SEASON_START_YEAR

    for tr in rows:
        ths = tr.find_all("th")
        tds = tr.find_all("td")
        if len(ths) == 1 and len(tds) == 0:
            current_round_label = ths[0].get_text(strip=True)
            continue
        if len(tds) != 11:
            continue

        texts = [td.get_text(strip=True) for td in tds]
        day_field, time_field = texts[1], texts[2]
        weekday_abbr, kickoff_time = time_field.split(" ", 1)

        month_match = re.match(r"([A-Za-z]{3}) (\d{1,2})", day_field)
        if month_match:
            month_name, day_str = month_match.groups()
            current_month = dt.datetime.strptime(month_name, "%b").month
            day = int(day_str)
        else:
            day = int(day_field)

        candidate = dt.date(current_year, current_month, day)
        # Roll over to the next month if the day number goes backwards.
        if parsed and candidate < parsed[-1]["date"]:
            current_month += 1
            if current_month > 12:
                current_month, current_year = 1, current_year + 1
            candidate = dt.date(current_year, current_month, day)

        expected_weekday = WEEKDAY_ABBR.get(weekday_abbr)
        if expected_weekday is None:
            raise RuntimeError(f"Unrecognised weekday abbreviation: {weekday_abbr!r}")
        if candidate.weekday() != expected_weekday:
            raise RuntimeError(
                f"Weekday mismatch for {current_round_label!r}: "
                f"computed {candidate} but page says {weekday_abbr} "
                "(month-tracking has likely drifted - stopping rather than writing a bad date)"
            )

        home_team, away_team = texts[3], texts[5]

        round_parts = current_round_label.split(" - ", 1)
        round_name = round_parts[0]
        special_round = round_parts[1] if len(round_parts) == 2 else "NA"

        link = tds[10].find("a")
        if link is None or "href" not in link.attrs:
            continue
        match_id = link["href"].split("/")[-1]

        parsed.append(
            {
                "date": candidate,
                "round": round_name,
                "special_round": special_round,
                "time_24hr_obj": dt.datetime.strptime(kickoff_time, "%I:%M%p").time(),
                "match_id": match_id,
                "home_team": home_team,
                "home_team_score": texts[4] or "NA",
                "away_team": away_team,
                "away_team_score": texts[6] or "NA",
                "crowd": texts[9].replace(",", "") if texts[9] else "NA",
            }
        )
    return parsed


def check_team_coverage(team_data_path: str, scraped: list[dict]) -> None:
    """Warn (don't fail) if a scraped team name isn't a known alias in
    team_data.csv - the pipeline would silently treat it as a brand-new,
    historyless team rather than resolving it to the right club.
    """
    team_data = pd.read_csv(team_data_path)
    known_names = set(team_data["team_short"]) | set(team_data["team_name"]) | set(
        team_data["team_unique"]
    )
    seen = {row["home_team"] for row in scraped} | {row["away_team"] for row in scraped}
    unknown = seen - known_names
    if unknown:
        print(
            f"WARNING: {len(unknown)} team name(s) not found in team_data.csv, "
            f"these will not resolve correctly in the pipeline: {sorted(unknown)}"
        )
    else:
        print(f"All {len(seen)} team names in this scrape are known aliases in team_data.csv")


def build_preferred_name_map(match_data: pd.DataFrame, team_data_path: str) -> dict[str, str]:
    """Map every team alias (however it's spelled) onto whichever exact string
    the existing match_data.csv already uses for that team this season.

    rugbyleagueproject.org's results-list table uses short display names
    (e.g. "Cronulla"), but match_data.csv's established convention for this
    season uses full names ("Cronulla Sutherland Sharks"). Both resolve to
    the same team through team_data.csv, but writing the short form into
    new rows would make the SAME team look like two different identities
    across rounds when the ladder is computed - so newly-inserted rows are
    normalized to match whatever the untouched, pre-existing rows already use.
    """
    # Some short codes are genuinely ambiguous across eras (e.g. "Gold
    # Coast" covers four different historical clubs: Titans, Giants,
    # Seagulls, Chargers), so each alias maps to a SET of candidate
    # team_unique values rather than a single one.
    team_data = pd.read_csv(team_data_path)
    alias_to_uniques: dict[str, set[str]] = {}
    for _, row in team_data.iterrows():
        canonical = row["team_unique"]
        for alias_col in ("team_short", "team_name", "team_unique"):
            alias = row[alias_col]
            if isinstance(alias, str) and alias.strip():
                alias_to_uniques.setdefault(alias, set()).add(canonical)

    season_mask = match_data["competition_year"] == f"NRL Premiership {SEASON_START_YEAR}"
    existing_names = pd.concat(
        [match_data.loc[season_mask, "home_team"], match_data.loc[season_mask, "away_team"]]
    ).unique()

    # Which team_unique values are actually in use this season, keyed by
    # whichever exact string is already used for them in existing rows.
    unique_to_preferred: dict[str, str] = {}
    for name in existing_names:
        candidates = alias_to_uniques.get(name, set())
        if len(candidates) == 1:
            unique_to_preferred.setdefault(next(iter(candidates)), name)

    preferred_map: dict[str, str] = {}
    for alias, candidates in alias_to_uniques.items():
        # Disambiguate by picking whichever candidate is already in use
        # this season; skip (leave unresolved) if that's not decisive.
        in_use = [c for c in candidates if c in unique_to_preferred]
        if len(in_use) == 1:
            preferred_map[alias] = unique_to_preferred[in_use[0]]
        elif len(candidates) == 1:
            canonical = next(iter(candidates))
            if canonical in unique_to_preferred:
                preferred_map[alias] = unique_to_preferred[canonical]
    return preferred_map


def apply_updates(match_data_path: str, team_data_path: str, scraped: list[dict]) -> tuple[int, int]:
    match_data = pd.read_csv(match_data_path, dtype=str, keep_default_na=False)
    match_data["match_id"] = match_data["match_id"].astype(str)
    preferred_names = build_preferred_name_map(match_data, team_data_path)

    # The upstream repo's own scrape had already drifted to short names for
    # some Round 16-17 placeholder rows before it stalled (its last commit
    # coincides exactly with Round 16). Normalize every existing row for
    # this season too, not just newly-inserted ones, so team identity is
    # consistent throughout.
    season_mask = match_data["competition_year"] == f"NRL Premiership {SEASON_START_YEAR}"
    renamed = 0
    for col in ("home_team", "away_team"):
        mapped = match_data.loc[season_mask, col].map(preferred_names)
        changed = mapped.notna() & (mapped != match_data.loc[season_mask, col])
        renamed += changed.sum()
        match_data.loc[season_mask, col] = mapped.where(mapped.notna(), match_data.loc[season_mask, col])
    if renamed:
        print(f"Normalized {renamed} pre-existing team-name cells to the season's established convention")

    updated, inserted = 0, 0
    new_rows = []

    for row in scraped:
        match_id = row["match_id"]
        existing = match_data.index[match_data["match_id"] == match_id]

        if len(existing):
            idx = existing[0]
            before = (
                match_data.at[idx, "home_team_score"],
                match_data.at[idx, "away_team_score"],
            )
            after = (row["home_team_score"], row["away_team_score"])
            if before != after:
                match_data.at[idx, "home_team_score"] = row["home_team_score"]
                match_data.at[idx, "away_team_score"] = row["away_team_score"]
                match_data.at[idx, "crowd"] = row["crowd"]
                print(f"  updated match_id={match_id}: scores {before} -> {after}")
                updated += 1
        else:
            time_str = row["time_24hr_obj"].strftime("%-I:%M%p").lower() + " (local time)"
            home_team = preferred_names.get(row["home_team"], row["home_team"])
            away_team = preferred_names.get(row["away_team"], row["away_team"])
            new_rows.append(
                {
                    "competition": "NRL Premiership",
                    "competition_year": f"NRL Premiership {SEASON_START_YEAR}",
                    "round": row["round"],
                    "special_round": row["special_round"],
                    "date": row["date"].isoformat(),
                    "time": time_str,
                    "time_24hr": row["time_24hr_obj"].strftime("%H:%M:%S"),
                    "match_id": match_id,
                    "venue_id": "NA",
                    "crowd": row["crowd"],
                    "home_team": home_team,
                    "home_team_ht_score": "NA",
                    "home_team_score": row["home_team_score"],
                    "home_team_penalties": "NA",
                    "away_team": away_team,
                    "away_team_ht_score": "NA",
                    "away_team_score": row["away_team_score"],
                    "away_team_penalties": "NA",
                }
            )
            print(
                f"  inserted match_id={match_id}: {row['round']} "
                f"{home_team} {row['home_team_score']} v "
                f"{away_team} {row['away_team_score']} ({row['date']})"
            )
            inserted += 1

    if new_rows:
        match_data = pd.concat([match_data, pd.DataFrame(new_rows)], ignore_index=True)

    match_data.to_csv(match_data_path, index=False)
    return updated, inserted


def main() -> int:
    try:
        html = fetch_results_page(RESULTS_URL)
        scraped = parse_season_rows(html)
        print(f"Parsed {len(scraped)} matches (all teams) from {RESULTS_URL}")

        check_team_coverage(TEAM_DATA_CSV, scraped)
        updated, inserted = apply_updates(MATCH_DATA_CSV, TEAM_DATA_CSV, scraped)
        print(f"\nDone: {updated} rows updated, {inserted} rows inserted.")
        return 0
    except RuntimeError as exc:
        print(f"Update failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
