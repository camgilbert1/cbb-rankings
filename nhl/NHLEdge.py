"""
Daily snapshot of NHL EDGE team stats (started Dec 15 2026) -> nhl_parsed/edge_snapshots.parquet.

The official EDGE API (api-web.nhle.com/v1/edge/...) only gives season-to-date totals, with no history by date, so
an honest test of this season's EDGE numbers needs our own dated copies. One row per team per day: skating speed
bursts, top speed, hard shots, distance skated, shots on goal / shooting %, and zone time by strength, plus the
games the team had played when the snapshot was taken. Not a model input yet: Dec 15 2026 test with LAST season's
EDGE numbers found a small real signal (speed bursts: totals O/U log loss 0.6916 -> 0.6914); in-season values get
tested once enough snapshots build up (first look ~Feb 2027, verdict ~Apr 2027).

    python nhl/NHLEdge.py        take today's snapshot (skips if today's is already saved)
"""

import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(__file__))
import NHLRatings as R  # noqa: E402

PATH = os.path.join(R.ROOT, 'edge_snapshots.parquet')
API = 'https://api-web.nhle.com/v1/edge'


def _team(team_id, season):
    rec = {}
    d = requests.get(f'{API}/team-detail/{team_id}/{season}/2', timeout=30).json()
    ss, sk = d.get('shotSpeed', {}), d.get('skatingSpeed', {})
    rec['hard90'] = ss.get('shotAttemptsOver90', {}).get('value')
    rec['top_shot'] = ss.get('topShotSpeed', {}).get('imperial')
    rec['bursts22'] = sk.get('burstsOver22', {}).get('value')
    rec['bursts20'] = sk.get('burstsOver20', {}).get('value')
    rec['speed_max'] = sk.get('speedMax', {}).get('imperial')
    rec['distance'] = d.get('distanceSkated', {}).get('total', {}).get('imperial')
    for s in d.get('sogSummary', []):
        if s.get('locationCode') == 'all':
            rec['sog'] = s.get('shots')
            rec['sh_pct'] = s.get('shootingPctg')
    time.sleep(0.3)
    z = requests.get(f'{API}/team-zone-time-details/{team_id}/{season}/2', timeout=30).json()
    for row in z.get('zoneTimeDetails', []):
        st = row.get('strengthCode')
        rec[f'oz_{st}'] = row.get('offensiveZonePctg')
        rec[f'nz_{st}'] = row.get('neutralZonePctg')
        rec[f'dz_{st}'] = row.get('defensiveZonePctg')
    time.sleep(0.3)
    return rec


def snapshot():
    today = datetime.now(timezone.utc).date().isoformat()
    old = pd.read_parquet(PATH) if os.path.exists(PATH) else pd.DataFrame()
    if not old.empty and (old['snap_date'] == today).any():
        print(f'EDGE snapshot: {today} already saved')
        return
    g = pd.read_parquet(os.path.join(R.ROOT, 'games.parquet'))
    season = int(g['season'].max())
    g = g[(g['season'] == season) & (g['game_type'] == 2)]
    played = g[g['home_score'].notna()]
    gp = pd.concat([played['home_id'], played['away_id']]).value_counts()
    rows = []
    for t in sorted(set(g['home_id']) | set(g['away_id'])):
        try:
            rec = _team(int(t), season)
        except Exception as e:                       # one team failing never loses the others
            print(f'  EDGE {t}: {type(e).__name__}: {e}')
            continue
        rows.append({'snap_date': today, 'season': season, 'team_id': int(t), 'gp': int(gp.get(t, 0)), **rec})
    if not rows:
        print('EDGE snapshot: nothing fetched')
        return
    out = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    out.to_parquet(PATH, index=False)
    print(f'EDGE snapshot {today}: {len(rows)} teams ({len(out)} rows saved)')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    snapshot()
