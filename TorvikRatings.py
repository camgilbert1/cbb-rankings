"""
Bart Torvik (barttorvik.com) daily team ratings, used by v3 as a third margin opinion (ModelV3.TORVIK_SHARE).

Torvik asks people not to scrape his site, so this reads ONLY the CSV he publishes for download,
https://barttorvik.com/{season}_team_results.csv, at most once per day (skipped when today's snapshot is saved).

    python TorvikRatings.py                          # daily: save the current season's ratings (workflow step)
    python TorvikRatings.py --backfill a.csv b.csv   # one-time: load daily history files (date,team,adjoe,...)

Table workspace.default.torvik_daily: snapshot_date, season, team (Torvik's name), adjoe, adjde, adjt, barthag, record.
snapshot_date = the last day of games the ratings include. The history files' "date" column is already that (a
2026-01-15 row includes 01-15's games). The morning download includes games through yesterday, so it is saved as
yesterday, and only the FIRST download for a date is kept: a later re-run could include some of today's results.
v3 uses, for a game on day D, the newest snapshot dated before D, so no game's own result is ever in its inputs.
"""

import os
import sys
from datetime import datetime, timedelta
from io import StringIO

import numpy as np
import pandas as pd
import pytz
import requests
from dotenv import load_dotenv

load_dotenv()
TABLE = 'workspace.default.torvik_daily'
URL = 'https://barttorvik.com/{season}_team_results.csv'
COLS = ['adjoe', 'adjde', 'adjt', 'barthag']
# Torvik's older names for schools that were renamed (2023-24 files) -> the current name
ALIAS = {'College of Charleston': 'Charleston', 'Detroit': 'Detroit Mercy', 'Fort Wayne': 'Purdue Fort Wayne',
         'IUPUI': 'IU Indy', 'LIU Brooklyn': 'LIU', 'Louisiana Lafayette': 'Louisiana',
         'North Carolina St.': 'N.C. State', 'St. Francis PA': 'Saint Francis'}

# v3 features (ModelV3.TV_MODEL_FEATURES): Torvik efficiency/tempo matchup, as of the day before the game
FEATURES = ['tv_em_diff', 'tv_oe_m', 'tv_de_m', 'tv_b_diff', 'tv_poss', 'tv_margin_est', 'tv_total_est']


def _ensure_table(cur):
    cur.execute(f"""CREATE TABLE IF NOT EXISTS {TABLE} (snapshot_date DATE, season INT, team STRING,
                    adjoe DOUBLE, adjde DOUBLE, adjt DOUBLE, barthag DOUBLE, record STRING) USING DELTA""")


def _insert(cur, df, batch=2000):
    num = lambda v: 'NULL' if v is None or pd.isna(v) else repr(float(v))
    q = lambda s: "'" + str(s).replace("'", "''") + "'"
    for i in range(0, len(df), batch):
        vals = ', '.join(f"('{r.snapshot_date}', {int(r.season)}, {q(r.team)}, {num(r.adjoe)}, {num(r.adjde)}, "
                         f"{num(r.adjt)}, {num(r.barthag)}, {q(r.record)})" for r in df.iloc[i:i + batch].itertuples())
        cur.execute(f"INSERT INTO {TABLE} (snapshot_date, season, team, adjoe, adjde, adjt, barthag, record) VALUES {vals}")


def daily(season=None):
    import TrainModel as T
    season = season or T.CURRENT_SEASON
    snap = (datetime.now(pytz.timezone('US/Eastern')).date() - timedelta(days=1)).isoformat()
    conn = T.db_connect(); cur = conn.cursor()
    _ensure_table(cur)
    cur.execute(f"SELECT COUNT(*) FROM {TABLE} WHERE snapshot_date = '{snap}'")
    if cur.fetchone()[0]:
        print(f"Torvik {snap} already saved; not downloading again")
        cur.close(); conn.close(); return
    r = requests.get(URL.format(season=season), timeout=60, headers={'User-Agent': 'cbb-model daily ratings (1 request/day)'})
    r.raise_for_status()
    x = pd.read_csv(StringIO(r.text))
    x.columns = [c.strip() for c in x.columns]
    x = x[['team', 'record'] + COLS].copy()
    if len(x) < 300 or x[COLS].isna().mean().max() > 0.05:
        raise SystemExit(f"Torvik CSV looks wrong ({len(x)} teams); not saving")
    x['team'] = x['team'].replace(ALIAS)
    x['snapshot_date'], x['season'] = snap, season
    _insert(cur, x)
    cur.close(); conn.close()
    print(f"Torvik ratings saved: {len(x)} teams as of {snap} (games through that date)")


def backfill(paths):
    import TrainModel as T
    conn = T.db_connect(); cur = conn.cursor()
    _ensure_table(cur)
    for p in paths:
        x = pd.read_csv(p, usecols=['date', 'team', 'record'] + COLS)
        x['snapshot_date'] = pd.to_datetime(x['date'].astype(str)).dt.strftime('%Y-%m-%d')
        d0 = pd.to_datetime(x['snapshot_date'].min())
        x['season'] = d0.year + 1 if d0.month >= 10 else d0.year
        x['team'] = x['team'].replace(ALIAS)
        cur.execute(f"DELETE FROM {TABLE} WHERE snapshot_date BETWEEN '{x['snapshot_date'].min()}' AND '{x['snapshot_date'].max()}'")
        _insert(cur, x)
        print(f"  {os.path.basename(p)}: {len(x)} rows, season {x['season'].iloc[0]}, "
              f"{x['snapshot_date'].min()} to {x['snapshot_date'].max()}")
    cur.close(); conn.close()


def load(cur, min_season=2024):
    cur.execute(f"SELECT snapshot_date, season, team, adjoe, adjde, adjt, barthag FROM {TABLE} WHERE season >= {min_season}")
    rows = cur.fetchall()
    tv = pd.DataFrame(rows, columns=['snapshot_date', 'season', 'team'] + COLS)
    tv['snap'] = pd.to_datetime(tv['snapshot_date']).astype('datetime64[ns]')
    tv['season'] = tv['season'].astype('int64')
    for c in COLS:
        tv[c] = tv[c].astype(float)
    lg = tv.groupby('snap')[['adjoe', 'adjt']].mean().rename(columns={'adjoe': 'lg_eff', 'adjt': 'lg_t'})
    return tv.join(lg, on='snap').drop(columns=['snapshot_date'])


def add_features(df, tv):
    """df + Torvik features from the newest snapshot strictly before each game_date (same season). Row order kept;
    games where either team has no Torvik snapshot get NaN (v3 then leaves their margin unchanged)."""
    from team_names import find_team_match
    names = pd.DataFrame({'team_name': sorted(tv['team'].unique())})
    m = {e: find_team_match(e, names) for e in set(df['home_team']) | set(df['away_team'])}
    d = df.copy()
    d['_row'] = np.arange(len(d))
    d['_date'] = pd.to_datetime(d['game_date']).astype('datetime64[ns]')
    d['_season'] = d['season'].astype('int64')
    d = d.sort_values('_date')
    for side, p in (('home', 'h'), ('away', 'a')):
        d[f'_{p}tv'] = d[f'{side}_team'].map(m)
        sub = tv.rename(columns={'team': f'_{p}tv', 'season': '_season', 'adjoe': f'_{p}o', 'adjde': f'_{p}d',
                                 'adjt': f'_{p}t', 'barthag': f'_{p}b', 'lg_eff': f'_{p}le', 'lg_t': f'_{p}lt'}
                        ).sort_values('snap')
        d = pd.merge_asof(d, sub, left_on='_date', right_on='snap', by=[f'_{p}tv', '_season'],
                          direction='backward', allow_exact_matches=False).drop(columns=['snap'])
    lge, lgt = d['_hle'].fillna(d['_ale']), d['_hlt'].fillna(d['_alt'])
    d['tv_em_diff'] = (d['_ho'] - d['_hd']) - (d['_ao'] - d['_ad'])
    d['tv_oe_m'], d['tv_de_m'] = d['_ho'] - d['_ad'], d['_ao'] - d['_hd']
    d['tv_b_diff'] = d['_hb'] - d['_ab']
    d['tv_poss'] = d['_ht'] * d['_at'] / lgt
    hp, ap = d['tv_poss'] / 100 * d['_ho'] * d['_ad'] / lge, d['tv_poss'] / 100 * d['_ao'] * d['_hd'] / lge
    d['tv_margin_est'], d['tv_total_est'] = hp - ap, hp + ap
    d = d.sort_values('_row')
    d.index = df.index
    return d.drop(columns=[c for c in d.columns if c.startswith('_')])


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--backfill':
        backfill(sys.argv[2:])
    else:
        daily()
