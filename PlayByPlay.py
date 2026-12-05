"""
Play-by-play features for v3 (added Dec 5 2026), from CollegeBasketballData.com (CBBD) /plays/date:
one API call returns every play of every game on a (UTC) date. Free tier: 1,000 calls a month; the daily
run normally needs 1 (CBBDRatings uses 4).

Per team-game we keep only a summary (table workspace.default.cbbd_pbp_team_games):
    shots by type (rim = dunks/layups/tip-ins, mid-range jumpers, threes) attempted and made, assisted makes,
    and possession timing: for each possession where the team got a shot off, seconds from the possession start
    (made basket / defensive rebound / turnover / made free throw by the other side, or a new period) to the
    first shot, and how many of those came in 10 seconds or less (transition).
Team values before each game (this season's earlier games only) are shrunk toward the league with K league-
average games, offense and defense separately; matchup features = my offense + their defense - league.

Used by v3's box and KenPom margin models (all FEATURES) and the KenPom total correction (TIME_FEATURES only).
Honest backtest vs the full v3 (test 2025-26 / 2024-25):
    margin RMSE 11.413 / 11.320 -> 11.394 / 11.314 (pooled 11.367 -> 11.354)
    total  RMSE 17.149 / 16.464 -> 17.138 / 16.458 (timing only; pooled 16.810 -> 16.801)
    shot mix alone did nothing for either; 1H totals unchanged.

    python PlayByPlay.py                     # daily: fetch completed dates not saved yet (normally 1 call)
    python PlayByPlay.py --load-cache DIR    # one-time: load locally downloaded raw plays (CBBD backfill)
"""

import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytz
import requests
from dotenv import load_dotenv

load_dotenv()
API = 'https://api.collegebasketballdata.com'
TABLE = 'workspace.default.cbbd_pbp_team_games'
DATES_TABLE = 'workspace.default.cbbd_pbp_dates'          # every (UTC) date fetched, even if it had no plays
EASTERN = pytz.timezone('US/Eastern')
LOOKBACK_DAYS = 7
FG_TYPES = {'JumpShot', 'LayUpShot', 'DunkShot', 'TipShot'}
CNT = ['fga', 'rim_a', 'rim_m', 'mid_a', 'mid_m', 'three_a', 'three_m', 'ast', 'poss_shots', 'secs', 'fast']
K = 5
NAMES = ['rimr', 'midr', 'rimp', 'midp', 'astr', 'secs', 'fast']
RATES = [('rim_a', 'fga', 'rimr'), ('mid_a', 'fga', 'midr'), ('rim_m', 'rim_a', 'rimp'), ('mid_m', 'mid_a', 'midp'),
         ('ast', 'fga', 'astr'), ('secs', 'poss_shots', 'secs'), ('fast', 'poss_shots', 'fast')]
FEATURES = [f'exp_h_{n}' for n in NAMES] + [f'exp_a_{n}' for n in NAMES] + ['exp_secs_sum', 'exp_fast_sum']
TIME_FEATURES = ['exp_h_secs', 'exp_a_secs', 'exp_h_fast', 'exp_a_fast', 'exp_secs_sum', 'exp_fast_sum']


# ---------------------------------------------------------------- raw plays -> per team-game summary
def fetch_plays(date):
    r = requests.get(API + '/plays/date', params={'date': date}, timeout=180,
                     headers={'Authorization': 'Bearer ' + os.environ['CBBD_API_KEY']})
    r.raise_for_status()
    rows = []
    for p in r.json():
        s = p.get('shotInfo') or {}
        rows.append({'gameSourceId': p.get('gameSourceId'), 'isHomeTeam': p.get('isHomeTeam'), 'teamId': p.get('teamId'),
                     'period': p.get('period'), 'secondsRemaining': p.get('secondsRemaining'), 'playType': p.get('playType'),
                     'shot_range': s.get('range'), 'shot_made': s.get('made'), 'assisted': s.get('assisted')})
    return pd.DataFrame(rows), r.headers.get('X-CallLimit-Remaining')


def summarize(d):
    """Raw plays of one date -> one row per (game_id = ESPN event id, is_home) for that team's offense."""
    if d.empty or 'gameSourceId' not in d:
        return pd.DataFrame(columns=['game_id', 'is_home'] + CNT)
    d = d.dropna(subset=['gameSourceId', 'period', 'secondsRemaining']).copy()
    d['ord'] = np.arange(len(d))
    d['t'] = (d['period'] - 1) * 10000 - d['secondsRemaining']
    out = []
    for gid, g in d.sort_values(['gameSourceId', 't', 'ord']).groupby('gameSourceId', sort=False):
        home = g.loc[g['isHomeTeam'] == True, 'teamId']
        if home.empty:
            continue
        hid = home.iloc[0]
        side = lambda tid: 'h' if tid == hid else 'a'
        other = lambda s: 'a' if s == 'h' else 'h'
        c = {s: dict.fromkeys(CNT, 0) for s in 'ha'}
        own, start, shot_taken, period = None, None, True, None
        for r in g.itertuples(index=False):
            left = r.secondsRemaining
            if r.period != period:                      # new period: possession clock restarts
                period, own, start, shot_taken = r.period, None, left, True
            pt, tid = r.playType or '', r.teamId
            if tid is None or pd.isna(tid):
                continue
            if pt in FG_TYPES:
                s = side(tid); x = c[s]; made = bool(r.shot_made)
                x['fga'] += 1
                key = {'rim': 'rim', 'jumper': 'mid', 'three_pointer': 'three'}.get(r.shot_range)
                if key:
                    x[f'{key}_a'] += 1; x[f'{key}_m'] += int(made)
                if made and r.assisted:
                    x['ast'] += 1
                if own == s and not shot_taken and start is not None and 0 <= start - left <= 35:
                    x['poss_shots'] += 1; x['secs'] += start - left; x['fast'] += int(start - left <= 10)
                shot_taken = True
                if made:
                    own, start, shot_taken = other(s), left, False
            elif pt == 'Defensive Rebound':
                own, start, shot_taken = side(tid), left, False
            elif 'Turnover' in pt:
                own, start, shot_taken = other(side(tid)), left, False
            elif pt == 'MadeFreeThrow' and r.shot_made:
                own, start, shot_taken = other(side(tid)), left, False
        for s in 'ha':
            out.append(dict(game_id=int(gid), is_home=(s == 'h'), **c[s]))
    return pd.DataFrame(out, columns=['game_id', 'is_home'] + CNT)


# ---------------------------------------------------------------- Databricks
def _ensure(cur):
    cols = ', '.join(f'{c} DOUBLE' if c == 'secs' else f'{c} INT' for c in CNT)
    cur.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} (file_date DATE, game_id BIGINT, is_home BOOLEAN, {cols}) USING DELTA")
    cur.execute(f"CREATE TABLE IF NOT EXISTS {DATES_TABLE} (file_date DATE, n_plays INT, fetched_at TIMESTAMP) USING DELTA")


def _save(cur, date, summ, n_plays, batch=1500):
    cur.execute(f"DELETE FROM {TABLE} WHERE file_date = '{date}'")
    for i in range(0, len(summ), batch):
        vals = ', '.join(f"('{date}', {int(r.game_id)}, {str(bool(r.is_home)).lower()}, "
                         + ', '.join(repr(float(getattr(r, c))) if c == 'secs' else str(int(getattr(r, c))) for c in CNT) + ')'
                         for r in summ.iloc[i:i + batch].itertuples(index=False))
        cur.execute(f"INSERT INTO {TABLE} (file_date, game_id, is_home, {', '.join(CNT)}) VALUES {vals}")
    cur.execute(f"DELETE FROM {DATES_TABLE} WHERE file_date = '{date}'")
    cur.execute(f"INSERT INTO {DATES_TABLE} VALUES ('{date}', {int(n_plays)}, current_timestamp())")


def load(cur):
    cur.execute(f"SELECT file_date, game_id, is_home, {', '.join(CNT)} FROM {TABLE}")
    s = pd.DataFrame(cur.fetchall(), columns=['file_date', 'game_id', 'is_home'] + CNT)
    s['game_id'] = s['game_id'].astype('int64')
    for c in CNT:
        s[c] = s[c].astype(float)
    # a late game shows up in two UTC dates' files; keep the first (earliest date), as in the backtest
    return s.sort_values('file_date', kind='stable').drop_duplicates(['game_id', 'is_home'], keep='first')


def daily(season_games_path):
    """Fetch every UTC date in the last LOOKBACK_DAYS (up to yesterday, Eastern) that had games and isn't saved.
    A UTC date's file also holds the previous evening's late games, so only finished dates are fetched."""
    import TrainModel as T
    today = datetime.now(EASTERN).date()
    g = pd.read_parquet(season_games_path)
    gd = {pd.Timestamp(str(x)[:10]).date() for x in g['game_date'].unique()}
    want = sorted({d + timedelta(days=k) for d in gd for k in (0, 1)
                   if today - timedelta(days=LOOKBACK_DAYS) <= d + timedelta(days=k) < today})
    conn = T.db_connect(); cur = conn.cursor(); _ensure(cur)
    cur.execute(f"SELECT DISTINCT file_date FROM {DATES_TABLE}")
    have = {r[0] for r in cur.fetchall()}
    todo = [d for d in want if d not in have]
    print(f"Play-by-play: {len(todo)} date(s) to fetch {[str(d) for d in todo]}")
    for d in todo:
        raw, left = fetch_plays(str(d))
        summ = summarize(raw)
        _save(cur, str(d), summ, len(raw))
        print(f"  {d}: {len(raw)} plays -> {len(summ) // 2} games saved (API calls left this month: {left})")
    cur.close(); conn.close()


def load_cache(folder):
    """One-time: summarize locally cached raw plays (one parquet per UTC date) and save them."""
    import glob
    import TrainModel as T
    conn = T.db_connect(); cur = conn.cursor(); _ensure(cur)
    files = sorted(glob.glob(os.path.join(folder, '*.parquet')))
    parts, dates = [], []
    for f in files:
        date = os.path.basename(f)[:10]
        raw = pd.read_parquet(f)
        parts.append(summarize(raw).assign(file_date=date)); dates.append((date, len(raw)))
    s = pd.concat(parts, ignore_index=True)
    ds = ', '.join(f"'{d}'" for d, _ in dates)
    cur.execute(f"DELETE FROM {TABLE} WHERE file_date IN ({ds})")
    cur.execute(f"DELETE FROM {DATES_TABLE} WHERE file_date IN ({ds})")
    for i in range(0, len(s), 1500):
        vals = ', '.join(f"('{r.file_date}', {int(r.game_id)}, {str(bool(r.is_home)).lower()}, "
                         + ', '.join(repr(float(getattr(r, c))) if c == 'secs' else str(int(getattr(r, c))) for c in CNT) + ')'
                         for r in s.iloc[i:i + 1500].itertuples(index=False))
        cur.execute(f"INSERT INTO {TABLE} (file_date, game_id, is_home, {', '.join(CNT)}) VALUES {vals}")
        print(f"  {min(i + 1500, len(s))}/{len(s)} team-games saved", flush=True)
    cur.execute(f"INSERT INTO {DATES_TABLE} VALUES " + ', '.join(f"('{d}', {n}, current_timestamp())" for d, n in dates))
    print(f"  {len(dates)} dates saved")
    cur.close(); conn.close()


# ---------------------------------------------------------------- features
def _team_rows(summ, games):
    """Summaries + ESPN team ids, our Eastern game date and season (from the box-score feed's games), + defense."""
    g = games[['game_id', 'home_team_id', 'away_team_id', 'season', 'game_date']].copy()
    g['game_id'] = pd.to_numeric(g['game_id'], errors='coerce')
    g = g.dropna(subset=['game_id']).drop_duplicates('game_id')
    g['game_id'] = g['game_id'].astype('int64')
    g['game_date'] = pd.to_datetime(g['game_date'].astype(str).str[:10])
    summ = summ.drop(columns=['file_date'], errors='ignore').astype({c: float for c in CNT})
    summ = summ.astype({'game_id': 'int64', 'is_home': bool})
    s = summ.merge(g, on='game_id', how='inner')
    s['team_id'] = np.where(s['is_home'], s['home_team_id'], s['away_team_id'])
    opp = s[['game_id', 'is_home'] + CNT].copy(); opp['is_home'] = ~opp['is_home']
    return s.merge(opp.rename(columns={c: 'opp_' + c for c in CNT}), on=['game_id', 'is_home'])


def _rates(x, L, Ln):
    """Shrunk team rates from summed counts x (team) and L (league over Ln team-games)."""
    v = {}
    for pre, tag in (('', 'o'), ('opp_', 'd')):
        for num, den, name in RATES:
            lr = L[pre + num] / L[pre + den]
            per = L[pre + den] / Ln
            v[f'{tag}_{name}'] = (x[pre + num] + K * lr * per) / (x[pre + den] + K * per)
            v[f'lg_{name}'] = lr
    return v


def pregame_values(s):
    """Per (game_id, team_id): values from the team's earlier dates this season."""
    cols = CNT + ['opp_' + c for c in CNT]
    s = s.sort_values(['season', 'team_id', 'game_date', 'game_id'])
    daily_ = s.groupby(['season', 'team_id', 'game_date'])[cols].sum()
    cum = daily_.groupby(level=[0, 1]).cumsum().groupby(level=[0, 1]).shift(1).fillna(0)
    lg = s.groupby(['season', 'game_date'])[cols].sum().groupby(level=0).cumsum().groupby(level=0).shift(1)
    lgn = s.groupby(['season', 'game_date']).size().groupby(level=0).cumsum().groupby(level=0).shift(1)
    x = s[['game_id', 'team_id', 'season', 'game_date']].merge(cum.reset_index(), on=['season', 'team_id', 'game_date'], how='left')
    idx = pd.MultiIndex.from_arrays([x['season'], x['game_date']])
    L, Ln = lg.reindex(idx).reset_index(drop=True), lgn.reindex(idx).reset_index(drop=True)
    v = pd.DataFrame({'game_id': x['game_id'], 'team_id': x['team_id']})
    for k, col in _rates(x, L, Ln).items():
        v[k] = np.asarray(col, dtype=float)
    return v.drop_duplicates(['game_id', 'team_id'])


def upcoming_values(s, season):
    """{team_id: values for the team's next game} from all of this season's saved games."""
    cols = CNT + ['opp_' + c for c in CNT]
    s = s[s['season'] == season]
    tot = s.groupby('team_id')[cols].sum()
    v = _rates(tot, s[cols].sum(), float(len(s)))
    return pd.DataFrame({k: (col if isinstance(col, pd.Series) else pd.Series(col, index=tot.index)) for k, col in v.items()})


def _matchup(m):
    for n in NAMES:
        m[f'exp_h_{n}'] = m[f'h_o_{n}'] + m[f'a_d_{n}'] - m[f'lg_{n}']
        m[f'exp_a_{n}'] = m[f'a_o_{n}'] + m[f'h_d_{n}'] - m[f'lg_{n}']
    m['exp_secs_sum'] = m['exp_h_secs'] + m['exp_a_secs']
    m['exp_fast_sum'] = m['exp_h_fast'] + m['exp_a_fast']
    drop = [c for c in m.columns if c.startswith(('h_o_', 'h_d_', 'a_o_', 'a_d_', 'lg_'))]
    return m.drop(columns=drop)


def attach(df, summ, games):
    """Add FEATURES to a v3 training frame (game_id, home_team_id, away_team_id). NaN where unavailable."""
    v = pregame_values(_team_rows(summ, games))
    m = df.drop(columns=[c for c in FEATURES if c in df.columns]).copy()
    m['_row'] = np.arange(len(m))
    m['_gid'] = pd.to_numeric(m['game_id'], errors='coerce')      # the frame's own game_id is left as it is
    v = v.rename(columns={'game_id': '_gid'})
    for side, p in (('home', 'h'), ('away', 'a')):
        part = v.rename(columns={c: f'{p}_{c}' for c in v.columns if c.startswith(('o_', 'd_'))})
        part = part.rename(columns={'team_id': f'{side}_team_id'})
        if side == 'away':
            part = part.drop(columns=[c for c in part.columns if c.startswith('lg_')])
        m = m.merge(part, on=['_gid', f'{side}_team_id'], how='left')
    m = m.drop(columns='_gid')
    return _matchup(m).sort_values('_row').drop(columns='_row').reset_index(drop=True)


def attach_upcoming(X, summ, games, season):
    """Add FEATURES to today's rows (home_id / away_id = ESPN team ids)."""
    up = upcoming_values(_team_rows(summ, games), season)
    X = X.copy()
    for side, p in (('home', 'h'), ('away', 'a')):
        ids = pd.to_numeric(X[f'{side}_id'], errors='coerce')
        for c in up.columns:
            if c.startswith(('o_', 'd_')):
                X[f'{p}_{c}'] = ids.map(up[c]).values
    for n in NAMES:
        X[f'lg_{n}'] = float(up[f'lg_{n}'].iloc[0]) if len(up) else np.nan
    return _matchup(X)


def blank(X):
    X = X.copy()
    for c in FEATURES:
        X[c] = np.nan
    return X


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    if '--load-cache' in sys.argv:
        load_cache(sys.argv[sys.argv.index('--load-cache') + 1])
    else:
        import BoxRatings as B
        import TrainModel as T
        p = B.download_box([T.CURRENT_SEASON], current_season=T.CURRENT_SEASON, datasets=('games',))
        daily(p[('games', T.CURRENT_SEASON)])
