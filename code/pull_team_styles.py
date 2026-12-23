"""
Pulls the team style data I need and caches it locally.

    python pull_team_styles.py

For each season it grabs three things from stats.nba.com:
  - advanced team stats (pace, assist rate, rebound rates, turnover rate)
  - four factors (effective FG%, free throw rate)
  - shot locations (what share of shots come from each part of the floor)

Everything is cached as csv in ../data so I only have to hit the API once.
The point of keeping style separate from strength is that the project is about
whether HOW a team plays predicts matchups on top of HOW GOOD they are, so the
style columns deliberately leave out offensive and defensive rating.
"""
import os
import time
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

from nba_api.stats.endpoints import leaguedashteamstats, leaguedashteamshotlocations

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "data"))
os.makedirs(DATA, exist_ok=True)

# shot location data starts in 1996-97, but I start at 2000-01 to stay clear of
# the earliest seasons where some of the tracking is patchy. 2025-26 is the most
# recent completed season; 2026-27 is still being played so it comes back empty.
SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2000, 2026)]
PAUSE = 0.6          # be polite to the API


def fetch(season):
    """The three tables for one season, joined on team id."""
    adv = leaguedashteamstats.LeagueDashTeamStats(
        season=season, measure_type_detailed_defense="Advanced", timeout=60
    ).get_data_frames()[0]
    time.sleep(PAUSE)

    four = leaguedashteamstats.LeagueDashTeamStats(
        season=season, measure_type_detailed_defense="Four Factors", timeout=60
    ).get_data_frames()[0]
    time.sleep(PAUSE)

    shots = leaguedashteamshotlocations.LeagueDashTeamShotLocations(
        season=season, timeout=60
    ).get_data_frames()[0]
    time.sleep(PAUSE)

    # the shot location table comes back with two header rows, so flatten it
    if isinstance(shots.columns, pd.MultiIndex):
        shots.columns = [
            c[1] if c[0] in ("", "TEAM_ID", "TEAM_NAME") else f"{c[0]}_{c[1]}"
            for c in shots.columns
        ]

    df = adv.merge(four, on="TEAM_ID", suffixes=("", "_ff"))
    df = df.merge(shots, on="TEAM_ID", suffixes=("", "_sl"))
    df["SEASON"] = season
    return df


def main():
    out = os.path.join(DATA, "team_season_raw.csv")

    # only pull what I do not already have, so re-running after a new season
    # ends costs one request set instead of twenty-six
    frames, have = [], set()
    if os.path.exists(out):
        cached = pd.read_csv(out)
        frames.append(cached)
        have = set(cached["SEASON"].unique())
        print(f"cached already: {len(have)} seasons")

    todo = [s for s in SEASONS if s not in have]
    if not todo:
        print("nothing new to pull")
        return
    print(f"pulling {len(todo)}: {', '.join(todo)}")

    for s in todo:
        try:
            frames.append(fetch(s))
            print(f"  {s}  ok")
        except Exception as e:
            print(f"  {s}  FAILED {type(e).__name__}: {str(e)[:60]}")

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out, index=False)
    print(f"\nsaved {df.shape[0]} team-seasons x {df.shape[1]} columns -> {out}")


if __name__ == "__main__":
    main()
