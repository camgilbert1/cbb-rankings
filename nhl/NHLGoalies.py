"""
Starting goalies for upcoming NHL games (started Dec 8 2026), from ESPN's scoreboard (free, no key).

    python nhl/NHLGoalies.py [YYYYMMDD]    tonight's starters with status and our current rating; logs a snapshot

ESPN lists each team's probable starter with a status: "Expected" (projected) until the team confirms it
("Confirmed", usually after the morning skate). Each pull is appended to nhl_parsed/goalie_starters_log.parquet
so we can later measure how often "Expected" turned out wrong (ESPN doesn't keep that history).

Rating = goals saved above expected per xG faced (decayed, shrunk toward 0), the same number the game model uses
(NHLRatings.goalie_ratings), here including every game played so far.
"""

import os
import sys
import unicodedata
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(__file__))
import NHLRatings as R  # noqa: E402
from NHLLines import ABBR  # noqa: E402

SB = 'https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates={d}'
LOG = os.path.join(R.ROOT, 'goalie_starters_log.parquet')


def current_ratings(halflife=100000, k=60.0):
    """Each goalie's rating after all games so far: {goalie_id: (rating, decayed xG faced, last name, initial)}."""
    # Career memory (no decay), shrunk with k=60 xG: beat the 40-game half-life in all 3 test seasons (Dec 8 2026,
    # win log loss 0.6682 -> 0.6678). Goalie results swing a lot game to game; the long track record predicts better.
    s = pd.read_parquet(os.path.join(R.ROOT, 'shot_xg.parquet'))
    s = s[(s['empty_net'] == 0) & s['goalie_id'].notna() & (s['period_type'] != 'SO')]
    s['ga'] = (s['event'] == 'goal').astype(int)
    gg = s.groupby(['game_id', 'goalie_id']).agg(xg=('xg', 'sum'), ga=('ga', 'sum')).reset_index()
    g = pd.read_parquet(os.path.join(R.ROOT, 'games.parquet'), columns=['game_id', 'game_date'])
    gg = gg.merge(g, on='game_id').sort_values(['game_date', 'game_id'])
    alpha = 1 - 0.5 ** (1 / halflife)
    out = {}
    for gid, grp in gg.groupby('goalie_id'):
        sv = xg = 0.0
        for a, b in zip(grp['xg'].values, grp['ga'].values):
            sv, xg = sv * (1 - alpha) + (a - b), xg * (1 - alpha) + a
        out[int(gid)] = (sv / (xg + k), xg)
    return out


def _roster():
    """Goalie id -> (name 'J. Daccord', latest team id, last game date)."""
    q = pd.read_parquet(os.path.join(R.ROOT, 'goalies.parquet'))
    g = pd.read_parquet(os.path.join(R.ROOT, 'games.parquet'), columns=['game_id', 'game_date', 'home_id', 'home_abbrev',
                                                                         'away_id', 'away_abbrev'])
    q = q.merge(g[['game_id', 'game_date']], on='game_id').sort_values('game_date')
    last = q.groupby('goalie_id').tail(1)
    team_abbr = {**dict(zip(g['home_id'], g['home_abbrev'])), **dict(zip(g['away_id'], g['away_abbrev']))}
    return pd.DataFrame({'goalie_id': last['goalie_id'].astype(int), 'name': last['name'],
                         'team': last['team_id'].map(team_abbr), 'last_game': last['game_date']})


def _plain(s):
    """Lowercase, accents removed (ESPN writes Merilainen, the NHL feed Meriläinen)."""
    return unicodedata.normalize('NFKD', s or '').encode('ascii', 'ignore').decode().lower()


def _match(full_name, team, roster):
    """ESPN full name -> NHL goalie id: same first initial + last name, preferring the same team."""
    roster = roster.assign(name=roster['name'].map(_plain))
    parts = _plain(full_name).replace('.', '').split()
    if len(parts) < 2:
        return None
    key = f'{parts[0][0]}. {" ".join(parts[1:])}'.lower()
    c = roster[roster['name'] == key]
    if len(c) > 1:
        c = c[c['team'] == team] if (c['team'] == team).any() else c.sort_values('last_game').tail(1)
    if c.empty:   # last name only (e.g. nickname first names), same team
        c = roster[(roster['name'].str.split('. ', n=1).str[-1] == ' '.join(parts[1:])) & (roster['team'] == team)]
    return int(c['goalie_id'].iloc[0]) if len(c) == 1 else None


def starters(day=None):
    """One row per team in the day's games: ESPN starter, status, matched goalie id, rating."""
    day = day or date.today().strftime('%Y%m%d')
    sb = requests.get(SB.format(d=day), headers={'User-Agent': 'hobby-nhl-model/0.1'}, timeout=30).json()
    roster, rate = _roster(), current_ratings()
    rows = []
    for ev in sb.get('events', []):
        c = ev['competitions'][0]
        for t in c['competitors']:
            abbr = ABBR.get(t['team']['abbreviation'], t['team']['abbreviation'])
            p = next((p for p in t.get('probables', []) if p.get('name') == 'probableStartingGoalie'), None)
            nm = ((p or {}).get('athlete') or {}).get('displayName')
            gid = _match(nm, abbr, roster) if nm else None
            r, xg = rate.get(gid, (0.0, 0.0)) if gid else (0.0, 0.0)
            rows.append({'espn_id': ev['id'], 'game_date': day, 'start_utc': ev.get('date'), 'team': abbr,
                         'home': t['homeAway'] == 'home', 'goalie': nm, 'status': ((p or {}).get('status') or {}).get('name'),
                         'goalie_id': gid, 'rating': r, 'xg_faced': xg, 'game_state': ev['status']['type']['name'],
                         'pulled_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')})
    return pd.DataFrame(rows)


def log(df):
    old = pd.read_parquet(LOG) if os.path.exists(LOG) else pd.DataFrame()
    pd.concat([old, df], ignore_index=True).to_parquet(LOG, index=False)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    d = starters(sys.argv[1] if len(sys.argv) > 1 else None)
    log(d)
    for _, r in d.iterrows():
        rating = f'{r.rating:+.3f} ({r.xg_faced:.0f} xG faced)' if r.goalie_id else 'no history (league average)'
        print(f"{r.team:<4} {'home' if r.home else 'away'}  {r.goalie or '-':<24} {r.status or '-':<10} {rating}")
    print(f'{d.goalie.notna().sum()} of {len(d)} starters listed, {d.goalie_id.notna().sum()} matched to our data')
