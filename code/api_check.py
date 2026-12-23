"""
Quick check of which NBA API requests work from this machine.

    python api_check.py

Each test gets 30 seconds. It prints OK or FAILED for each one, so we can see
whether the problem is the headers, the endpoint, or the API itself.
"""
import time
import warnings

warnings.filterwarnings("ignore")

from nba_api.stats.endpoints import (leaguedashteamstats, leaguegamefinder,
                                     leaguegamelog)

BROWSER = {
    "Host": "stats.nba.com",
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
    "Connection": "keep-alive",
}

TESTS = [
    ("1. team stats, default headers (what worked before)",
     lambda: leaguedashteamstats.LeagueDashTeamStats(season="2024-25", timeout=30)),
    ("2. game log, default headers",
     lambda: leaguegamelog.LeagueGameLog(season="2024-25", season_type_all_star="Playoffs",
                                         timeout=30)),
    ("3. game finder, default headers",
     lambda: leaguegamefinder.LeagueGameFinder(season_nullable="2024-25",
                                               season_type_nullable="Playoffs",
                                               league_id_nullable="00", timeout=30)),
    ("4. game log, browser headers",
     lambda: leaguegamelog.LeagueGameLog(season="2024-25", season_type_all_star="Playoffs",
                                         headers=BROWSER, timeout=30)),
]

for name, call in TESTS:
    t0 = time.time()
    try:
        df = call().get_data_frames()[0]
        print(f"OK      {name}: {len(df)} rows in {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"FAILED  {name}: {type(e).__name__} after {time.time() - t0:.1f}s")
    time.sleep(2)

# 5. the backup source (Basketball-Reference), in case the NBA site is the problem
import requests

t0 = time.time()
try:
    r = requests.get("https://www.basketball-reference.com/leagues/NBA_2025_games.html",
                     headers={"User-Agent": BROWSER["User-Agent"]}, timeout=30)
    status = "OK    " if r.status_code == 200 else "FAILED"
    print(f"{status}  5. Basketball-Reference backup: HTTP {r.status_code} in {time.time() - t0:.1f}s")
except Exception as e:
    print(f"FAILED  5. Basketball-Reference backup: {type(e).__name__} after {time.time() - t0:.1f}s")
