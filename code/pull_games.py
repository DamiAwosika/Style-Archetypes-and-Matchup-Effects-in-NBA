"""
Pulls every regular season and playoff game result from 2000-01 through
2025-26 and caches it locally.

    python pull_games.py

The league game log returns one row per team per game, so each game shows
up twice (once from each side). I keep it that way in the raw file and pair the
rows up later in the notebook.

Each season is saved as soon as it comes back, so if the API times out halfway
through I can just run the script again and it picks up where it left off.
"""
import os
import time
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

from nba_api.stats.endpoints import leaguegamelog

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "data"))
CACHE = os.path.join(DATA, "games_by_season")
os.makedirs(CACHE, exist_ok=True)

SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2000, 2026)]
TYPES = ["Regular Season", "Playoffs"]
PAUSE = 1.0          # be polite to the API
TRIES = 4

# keep the whole box score, not just the result. The shot and possession
# columns let me track how a team's style moves during a season later on.
KEEP = ["SEASON_ID", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME", "GAME_ID",
        "GAME_DATE", "MATCHUP", "WL", "MIN", "FGM", "FGA", "FG3M", "FG3A",
        "FTM", "FTA", "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PF",
        "PTS", "PLUS_MINUS"]


def fetch(season, kind):
    for attempt in range(1, TRIES + 1):
        try:
            # nba_api's own default headers are what worked for the team pull,
            # so I leave them alone here
            df = leaguegamelog.LeagueGameLog(
                season=season, season_type_all_star=kind,
                player_or_team_abbreviation="T", timeout=60,
            ).get_data_frames()[0]
            return df
        except Exception as e:
            wait = 5 * attempt
            print(f"    attempt {attempt} failed ({type(e).__name__}), waiting {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"gave up on {season} {kind}")


def main():
    for season in SEASONS:
        for kind in TYPES:
            tag = "reg" if kind == "Regular Season" else "po"
            path = os.path.join(CACHE, f"{season}_{tag}.csv")
            if os.path.exists(path):
                continue
            df = fetch(season, kind)
            df = df[[c for c in KEEP if c in df.columns]].copy()
            df["SEASON"] = season
            df["SEASON_TYPE"] = kind
            df.to_csv(path, index=False)
            print(f"  {season} {kind:<15} {len(df):5d} rows")
            time.sleep(PAUSE)

    parts = [pd.read_csv(os.path.join(CACHE, f)) for f in sorted(os.listdir(CACHE))
             if f.endswith(".csv")]
    games = pd.concat(parts, ignore_index=True)
    out = os.path.join(DATA, "games_raw.csv")
    games.to_csv(out, index=False)
    n_reg = games.loc[games.SEASON_TYPE == "Regular Season", "GAME_ID"].nunique()
    n_po = games.loc[games.SEASON_TYPE == "Playoffs", "GAME_ID"].nunique()
    print(f"\nsaved {len(games)} team-game rows ({n_reg} regular season games, "
          f"{n_po} playoff games) -> {out}")


if __name__ == "__main__":
    main()
