"""
Update the local match_data.csv clone with fresh Warriors results.

The uselessnrlstats repo (our data source, cloned into ./uselessnrlstats)
is scraped from rugbyleagueproject.org, but its own scrape can fall
behind the live season - as of this writing its last commit was stuck at
Round 16 of a 27-round season. This script re-scrapes the current NRL
season's results page from rugbyleagueproject.org directly (same source,
same team-name/match-id conventions) and patches match_data.csv in place:
existing placeholder rows (score = NA) get filled in, and rounds that
didn't exist as rows yet get inserted.

This only updates match_data.csv. It does NOT update ladder_round_data.csv
(used by the ladder-position feature) - rounds patched in by this script
will fall back to a neutral mid-table ladder value until that's addressed
separately.

Run it any time you want fresher data (e.g. weekly, as the season
progresses):
    .venv/bin/python3 update_match_data.py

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


def parse_warriors_rows(html: str) -> list[dict]:
    """Extract every Warriors row from the season results table, in order.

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
        if "Warriors" not in (home_team, away_team):
            continue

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


def apply_updates(match_data_path: str, scraped: list[dict]) -> tuple[int, int]:
    match_data = pd.read_csv(match_data_path, dtype=str, keep_default_na=False)
    match_data["match_id"] = match_data["match_id"].astype(str)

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
                    "home_team": row["home_team"],
                    "home_team_ht_score": "NA",
                    "home_team_score": row["home_team_score"],
                    "home_team_penalties": "NA",
                    "away_team": row["away_team"],
                    "away_team_ht_score": "NA",
                    "away_team_score": row["away_team_score"],
                    "away_team_penalties": "NA",
                }
            )
            print(
                f"  inserted match_id={match_id}: {row['round']} "
                f"{row['home_team']} {row['home_team_score']} v "
                f"{row['away_team']} {row['away_team_score']} ({row['date']})"
            )
            inserted += 1

    if new_rows:
        match_data = pd.concat([match_data, pd.DataFrame(new_rows)], ignore_index=True)

    match_data.to_csv(match_data_path, index=False)
    return updated, inserted


def main() -> int:
    try:
        html = fetch_results_page(RESULTS_URL)
        scraped = parse_warriors_rows(html)
        print(f"Parsed {len(scraped)} Warriors rows from {RESULTS_URL}")

        updated, inserted = apply_updates(MATCH_DATA_CSV, scraped)
        print(f"\nDone: {updated} rows updated, {inserted} rows inserted.")
        return 0
    except RuntimeError as exc:
        print(f"Update failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
