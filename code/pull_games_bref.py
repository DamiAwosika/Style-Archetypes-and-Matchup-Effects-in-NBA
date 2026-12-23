"""
Backup source for game results: Basketball-Reference schedule pages.

    python pull_games_bref.py

Only needed if stats.nba.com will not answer (see api_check.py). It walks the
monthly schedule pages for 2000-01 through 2025-26, keeps every finished game,
and marks whether it was a regular season or playoff game.

Basketball-Reference asks scrapers to stay under 20 requests a minute, so this
waits 4 seconds between pages. That makes a full run take roughly 15-20
minutes. Every page is cached in data/bref_cache, so a second run is instant
and an interrupted run picks up where it stopped.

Output: data/games_bref.csv, one row per game.
"""
import os
import re
import time
from datetime import datetime
from html.parser import HTMLParser

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "data"))
CACHE = os.path.join(DATA, "bref_cache")
os.makedirs(CACHE, exist_ok=True)

BASE = "https://www.basketball-reference.com"
END_YEARS = range(2001, 2027)          # 2001 means the 2000-01 season
PAUSE = 4.0
HEADERS = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")}


def get(url, name):
    """Download a page once and keep a copy on disk."""
    path = os.path.join(CACHE, name)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    for attempt in range(1, 5):
        r = requests.get(url, headers=HEADERS, timeout=60)
        if r.status_code == 200:
            with open(path, "w", encoding="utf-8") as f:
                f.write(r.text)
            time.sleep(PAUSE)
            return r.text
        if r.status_code == 429:
            print("    told to slow down (429). Waiting 2 minutes...")
            time.sleep(120)
        else:
            print(f"    {url} returned {r.status_code}, retrying")
            time.sleep(10 * attempt)
    raise RuntimeError(f"could not download {url}")


class ScheduleParser(HTMLParser):
    """Reads the table with id="schedule" row by row."""

    def __init__(self):
        super().__init__()
        self.in_table = False
        self.in_body = False
        self.row = None
        self.cell = None
        self.rows = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table" and a.get("id") == "schedule":
            self.in_table = True
        elif self.in_table and tag == "tbody":
            self.in_body = True
        elif self.in_body and tag == "tr":
            self.row = {"_class": a.get("class") or "", "_text": ""}
        elif self.row is not None and tag in ("td", "th"):
            self.cell = a.get("data-stat") or f"col{len(self.row)}"
            self.row[self.cell] = ""
        elif self.row is not None and tag == "a" and self.cell:
            m = re.match(r"/teams/([A-Z]{3})/", a.get("href") or "")
            if m:
                self.row[self.cell + "_abbr"] = m.group(1)

    def handle_endtag(self, tag):
        if tag == "table" and self.in_table:
            self.in_table = self.in_body = False
        elif tag in ("td", "th"):
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None

    def handle_data(self, data):
        if self.row is not None:
            self.row["_text"] += data
            if self.cell:
                self.row[self.cell] += data


def parse_month(html):
    p = ScheduleParser()
    p.feed(html)
    games, stage = [], "Regular Season"
    for r in p.rows:
        text = r["_text"].strip()
        if "thead" in r["_class"] or "visitor_team_name" not in r:
            # separator rows such as "Playoffs" switch the stage
            if "Play-In" in text:
                stage = "PlayIn"
            elif "Playoffs" in text:
                stage = "Playoffs"
            continue
        vp, hp = r.get("visitor_pts", "").strip(), r.get("home_pts", "").strip()
        if not vp or not hp:
            continue                       # not played (or postponed)
        games.append({
            "GAME_DATE": datetime.strptime(r["date_game"].strip(), "%a, %b %d, %Y").date(),
            "STAGE": stage,
            "AWAY_NAME": r["visitor_team_name"].strip(),
            "AWAY_ABBR": r.get("visitor_team_name_abbr", ""),
            "AWAY_PTS": int(vp),
            "HOME_NAME": r["home_team_name"].strip(),
            "HOME_ABBR": r.get("home_team_name_abbr", ""),
            "HOME_PTS": int(hp),
        })
    return games


def main():
    frames = []
    for y in END_YEARS:
        season = f"{y - 1}-{str(y)[-2:]}"
        index = get(f"{BASE}/leagues/NBA_{y}_games.html", f"NBA_{y}_games.html")
        months = list(dict.fromkeys(
            re.findall(rf'href="(/leagues/NBA_{y}_games-[a-z0-9-]+\.html)"', index)))
        rows = []
        for m in months:
            html = get(BASE + m, m.split("/")[-1])
            rows += parse_month(html)
        df = pd.DataFrame(rows)
        df["SEASON"] = season
        frames.append(df)
        print(f"  {season}: {len(months)} months, "
              f"{(df.STAGE == 'Regular Season').sum()} regular season, "
              f"{(df.STAGE == 'Playoffs').sum()} playoff games")

    games = pd.concat(frames, ignore_index=True)
    out = os.path.join(DATA, "games_bref.csv")
    games.to_csv(out, index=False)
    print(f"\nsaved {len(games)} games -> {out}")


if __name__ == "__main__":
    main()
