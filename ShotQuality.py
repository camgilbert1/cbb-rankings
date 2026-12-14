"""
Shot quality and shooting luck for v3's margin (added Dec 2026), from ESPN play-by-play (shot locations).

Every field-goal attempt gets a make probability from a fixed shot model (XGBoost, SHOT_MODEL_FILE in this folder):
distance and angle from the basket, three / corner three, shot type and the play's description (driving, pull-up,
step back, hook, ...), putback / second chance, seconds into the possession, score and game time. Per team-game we
keep FGA, points from field goals and expected points (table SHOT_TABLE). Free throws are not included.

Before each game, from the team's earlier games this season (shrunk toward the league with K average games):
    quality = expected points per FGA the team creates minus the league; same for what its defense allows
    luck    = (actual - expected) points per FGA, offense and defense, relative to the league
    q_diff    = (home created - home allowed) - (away created - away allowed)
    luck_diff = same for luck
v3 margin += C_LUCK x luck_diff + C_Q x q_diff (both teams 3+ games this season, else 0): teams that have shot better
than their shots deserve are marked down, teams that create better shots are marked up.

Honest test (this code): shot model fit on 2025-26 shots only, C_LUCK / C_Q fit on 2025-26 out-of-sample margins
(box + KenPom), then applied unchanged to 2026-27 live v3 margins (1,049 games): margin RMSE 11.799 -> 11.698 (spread
11.731), ATS 50.1% -> 53.6% (all games), 58.9% -> 64.8% (top 10% edges). Monthly walk-forward inside 2025-26 (first
version of the features): 11.247 -> 11.218, ATS top 10% edges 53.0% -> 57.9%.

ESPN: one scoreboard call per date plus one summary call per game (~100 on a busy day), no key.
    python ShotQuality.py                     # daily: completed dates in the last LOOKBACK_DAYS not saved yet
    python ShotQuality.py --load-cache DIR    # one-time: local backfill (one plays parquet per date)
    python ShotQuality.py --train-model DIR   # one-time: fit SHOT_MODEL_FILE from the local backfill
"""

import os
import sys
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytz
import requests

SHOT_TABLE = 'workspace.default.espn_shot_team_games'
DATES_TABLE = 'workspace.default.espn_shot_dates'           # every date fetched, even with no games
SHOT_MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shot_model.json')
SB = 'https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard'
SUM = 'https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/summary'
EASTERN = pytz.timezone('US/Eastern')
LOOKBACK_DAYS = 7
PAUSE = 0.4
K = 5                      # shrink: league-average games added to each team's history
MIN_GP = 3                 # both teams need this many saved games this season, else no correction
C_LUCK, C_Q = -17.1, 10.75  # points of margin per unit of luck_diff / q_diff (least squares on 2025-26, see above)
WORDS = ['driving', 'floating', 'pullup', 'step back', 'hook', 'fade', 'alley oop', 'putback', 'running',
         'turnaround', 'tip', 'dunk', 'layup', 'reverse', 'bank', 'finger roll']
SHOT_FEATURES = ['dist', 'ang', 'is3', 'corner3', 'typ', 'secs', 'putback', 'second_chance', 'late_clock',
                 'score_diff', 'late_game'] + ['w_' + w.replace(' ', '_') for w in WORDS]
COUNTS = ['fga', 'pts', 'xpts']


# ---------------------------------------------------------------- ESPN
def _get(session, url, params):
    for k in range(4):
        try:
            r = session.get(url, params=params, timeout=30)
            if r.status_code == 200:
                time.sleep(PAUSE)
                return r.json()
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1) ** 2)
    raise RuntimeError(f'ESPN request failed: {url} {params}')


def fetch_date(date):
    """All completed D-I games on an Eastern date: one row per play, with ESPN team ids."""
    s = requests.Session()
    sb = _get(s, SB, {'dates': date.replace('-', ''), 'groups': 50, 'limit': 500}) or {}
    rows = []
    for ev in sb.get('events', []):
        if not ev.get('status', {}).get('type', {}).get('completed'):
            continue
        comp = ev['competitions'][0]
        ids = {c['homeAway']: int(c['team']['id']) for c in comp['competitors']}
        side = {str(v): k for k, v in ids.items()}
        summ = _get(s, SUM, {'event': ev['id']}) or {}
        for p in summ.get('plays') or []:
            c = p.get('coordinate') or {}
            rows.append({'event_id': int(ev['id']), 'home_id': ids.get('home'), 'away_id': ids.get('away'),
                         'seq': p.get('sequenceNumber'), 'type': (p.get('type') or {}).get('text'), 'text': p.get('text'),
                         'period': (p.get('period') or {}).get('number'), 'clock': (p.get('clock') or {}).get('displayValue'),
                         'team_side': side.get((p.get('team') or {}).get('id')), 'scoring': p.get('scoringPlay'),
                         'shooting': p.get('shootingPlay'), 'pts_att': p.get('pointsAttempted'), 'x': c.get('x'), 'y': c.get('y'),
                         'home_score': p.get('homeScore'), 'away_score': p.get('awayScore')})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- plays -> shots with pre-shot context
def shots(P):
    """Field-goal attempts with SHOT_FEATURES, 'made' and 'pts_att'. P: plays of one or more games."""
    if P.empty:
        return pd.DataFrame()
    P = P.copy()
    P['seq'] = pd.to_numeric(P['seq'], errors='coerce')
    P = P.sort_values(['event_id', 'seq']).reset_index(drop=True)
    mm = P['clock'].fillna('0:00').str.extract(r'(\d+):(\d+)').astype(float)
    left = mm[0] * 60 + mm[1]
    per = pd.to_numeric(P['period'], errors='coerce').fillna(1).astype(int)
    P['t'] = np.where(per <= 2, (per - 1) * 1200 + (1200 - left), 2400 + (per - 3) * 300 + (300 - left))
    pts_att = pd.to_numeric(P['pts_att'], errors='coerce')
    fga = pts_att.isin([2, 3]) & (P['shooting'] == True)
    opp = P['team_side'].map({'home': 'away', 'away': 'home'})
    # possession starts: defensive rebound / steal (that team), made FG / made last FT / turnover (the other team)
    start_for = pd.Series(np.nan, index=P.index, dtype=object)
    start_for[P['type'].isin(['Defensive Rebound', 'Steal'])] = P['team_side']
    ftn = P['text'].str.extract(r'(\d) of (\d)')
    last_ft = P['type'].eq('MadeFreeThrow') & (ftn[0] == ftn[1]) & (P['scoring'] == True)
    start_for[(fga & (P['scoring'] == True)) | last_ft] = opp
    turnover = P['type'].str.contains('Turnover', na=False)
    start_for[turnover & start_for.isna()] = opp
    for s in ('home', 'away'):
        P[f'st_{s}'] = np.where(start_for == s, P['t'], np.nan)
    P['period_start'] = np.where(P['period'] != P.groupby('event_id')['period'].shift(), P['t'], np.nan)
    g = P.groupby('event_id')
    for c in ('st_home', 'st_away', 'period_start'):
        P[c] = g[c].ffill()
    ns = P[~P['type'].isin(['Substitution', 'OfficialTVTimeOut', 'ShortTimeOut', 'RegularTimeOut', 'Block Shot'])]
    gg = ns.groupby('event_id')
    P = P.join(pd.DataFrame({'prev_type': gg['type'].shift(), 'prev_side': gg['team_side'].shift(), 'prev_t': gg['t'].shift()}))
    S = P[fga].copy()
    S['pts_att'] = pts_att[fga]
    S['made'] = (S['scoring'] == True).astype(int)
    S['x'], S['y'] = pd.to_numeric(S['x'], errors='coerce'), pd.to_numeric(S['y'], errors='coerce')
    S = S[S['x'].between(0, 50) & S['y'].between(-5, 94)]           # ESPN court feet; basket at (25, 0.25)
    S['is3'] = (S['pts_att'] == 3).astype(int)
    S['dist'] = np.hypot(S['x'] - 25, S['y'] - 0.25)
    S['ang'] = np.degrees(np.arctan2((S['x'] - 25).abs(), S['y'] - 0.25 + 1e-6))
    S['corner3'] = ((S['is3'] == 1) & (S['y'] <= 8)).astype(int)
    txt = S['text'].str.lower().fillna('')
    for w in WORDS:
        S['w_' + w.replace(' ', '_')] = txt.str.contains(w, regex=False).astype(int)
    S['typ'] = S['type'].map({'JumpShot': 0, 'LayUpShot': 1, 'DunkShot': 2, 'TipShot': 3}).fillna(4)
    st = np.where(S['team_side'] == 'home', S['st_home'], S['st_away'])
    st = np.fmax(np.nan_to_num(st.astype(float), nan=-1), S['period_start'].fillna(0))
    S['secs'] = (S['t'] - st).clip(0, 60)
    own_orb = (S['prev_type'] == 'Offensive Rebound') & (S['prev_side'] == S['team_side'])
    S['putback'] = (own_orb & ((S['t'] - S['prev_t']) <= 4)).astype(int)
    S['second_chance'] = own_orb.astype(int)
    S['late_clock'] = (S['secs'] >= 25).astype(int)
    hs, as_ = pd.to_numeric(S['home_score'], errors='coerce'), pd.to_numeric(S['away_score'], errors='coerce')
    S['score_diff'] = np.where(S['team_side'] == 'home', hs - as_, as_ - hs) - S['made'] * S['pts_att']   # before the shot
    S['late_game'] = (S['t'] >= 2280).astype(int)
    return S


def _xp_model():
    from xgboost import XGBClassifier
    m = XGBClassifier()
    m.load_model(SHOT_MODEL_FILE)
    return m


def team_games(P, model=None):
    """Plays -> one row per (event_id, team_id): fga, pts (from field goals), xpts (expected)."""
    S = shots(P)
    if S.empty:
        return pd.DataFrame(columns=['event_id', 'team_id', 'is_home'] + COUNTS)
    model = model or _xp_model()
    S['xpts'] = model.predict_proba(S[SHOT_FEATURES].astype(float))[:, 1] * S['pts_att']
    S['pts'] = S['made'] * S['pts_att']
    S['is_home'] = S['team_side'] == 'home'
    S['team_id'] = np.where(S['is_home'], S['home_id'], S['away_id'])
    S = S[S['team_side'].isin(['home', 'away'])]
    return S.groupby(['event_id', 'team_id', 'is_home']).agg(fga=('made', 'size'), pts=('pts', 'sum'),
                                                              xpts=('xpts', 'sum')).reset_index()


# ---------------------------------------------------------------- Databricks
def _ensure(cur):
    cur.execute(f"CREATE TABLE IF NOT EXISTS {SHOT_TABLE} (game_date DATE, event_id BIGINT, team_id INT, is_home BOOLEAN, "
                f"fga INT, pts INT, xpts DOUBLE) USING DELTA")
    cur.execute(f"CREATE TABLE IF NOT EXISTS {DATES_TABLE} (game_date DATE, n_games INT, fetched_at TIMESTAMP) USING DELTA")


def _save(cur, rows, dates):
    """rows: team-game rows with game_date; dates: [(date, n_games)]. Replaces those dates."""
    ds = ', '.join(f"'{d}'" for d, _ in dates)
    cur.execute(f"DELETE FROM {SHOT_TABLE} WHERE game_date IN ({ds})")
    cur.execute(f"DELETE FROM {DATES_TABLE} WHERE game_date IN ({ds})")
    for i in range(0, len(rows), 1500):
        vals = ', '.join(f"('{r.game_date}', {int(r.event_id)}, {int(r.team_id)}, {str(bool(r.is_home)).lower()}, "
                         f"{int(r.fga)}, {int(r.pts)}, {float(r.xpts):.4f})" for r in rows.iloc[i:i + 1500].itertuples(index=False))
        cur.execute(f"INSERT INTO {SHOT_TABLE} VALUES {vals}")
    cur.execute(f"INSERT INTO {DATES_TABLE} VALUES " + ', '.join(f"('{d}', {int(n)}, current_timestamp())" for d, n in dates))


def load(cur):
    cur.execute(f"SELECT game_date, event_id, team_id, is_home, fga, pts, xpts FROM {SHOT_TABLE}")
    t = pd.DataFrame(cur.fetchall(), columns=['game_date', 'event_id', 'team_id', 'is_home'] + COUNTS)
    t['game_date'] = pd.to_datetime(t['game_date'])
    for c in COUNTS:
        t[c] = t[c].astype(float)
    return t.astype({'event_id': 'int64', 'team_id': 'int64'}).drop_duplicates(['event_id', 'team_id'])


def daily():
    import TrainModel as T
    today = datetime.now(EASTERN).date()
    want = [today - timedelta(days=k) for k in range(LOOKBACK_DAYS, 0, -1)]
    conn = T.db_connect(); cur = conn.cursor(); _ensure(cur)
    cur.execute(f"SELECT DISTINCT game_date FROM {DATES_TABLE}")
    have = {r[0] for r in cur.fetchall()}
    todo = [d for d in want if d not in have]
    print(f"Shot quality: {len(todo)} date(s) to fetch {[str(d) for d in todo]}")
    model = _xp_model()
    for d in todo:
        P = fetch_date(str(d))
        tg = team_games(P, model).assign(game_date=str(d))
        _save(cur, tg, [(str(d), tg['event_id'].nunique() if len(tg) else 0)])
        print(f"  {d}: {P['event_id'].nunique() if len(P) else 0} games, {len(tg)} team-games saved")
    cur.close(); conn.close()


def load_cache(folder):
    """One-time: local plays (one parquet per Eastern date, espn_pbp_backfill.py format) -> SHOT_TABLE.
    Those files have names instead of ids; ids come from the box-score feed's games (event id = game_id)."""
    import glob
    import BoxRatings as B
    import TrainModel as T
    ids = pd.concat([pd.read_parquet(p) for p in B.download_box([2026, 2027], current_season=T.CURRENT_SEASON,
                                                                   datasets=('games',)).values()])
    ids = ids[['game_id', 'home_team_id', 'away_team_id']].dropna().astype('int64').drop_duplicates('game_id')
    ids = ids.rename(columns={'game_id': 'event_id', 'home_team_id': 'home_id', 'away_team_id': 'away_id'})
    model = _xp_model()
    parts, dates = [], []
    for f in sorted(glob.glob(os.path.join(folder, '*.parquet'))):
        d = os.path.basename(f)[:10]
        P = pd.read_parquet(f)
        if not P.empty:
            P['event_id'] = P['event_id'].astype('int64')
            P = P.drop(columns=['home_id', 'away_id'], errors='ignore').merge(ids, on='event_id', how='inner')
        tg = team_games(P, model).assign(game_date=d) if not P.empty else pd.DataFrame()
        parts.append(tg); dates.append((d, tg['event_id'].nunique() if len(tg) else 0))
    rows = pd.concat(parts, ignore_index=True)
    conn = T.db_connect(); cur = conn.cursor(); _ensure(cur)
    _save(cur, rows, dates)
    print(f"  {len(rows)} team-games from {len(dates)} dates saved")
    cur.close(); conn.close()


def train_model(folder):
    """One-time: fit SHOT_MODEL_FILE on every shot in the local backfill."""
    import glob
    from xgboost import XGBClassifier
    S = pd.concat([shots(pd.read_parquet(f)) for f in sorted(glob.glob(os.path.join(folder, '*.parquet')))], ignore_index=True)
    m = XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, min_child_weight=50, subsample=0.8,
                      colsample_bytree=0.8, random_state=0)
    m.fit(S[SHOT_FEATURES].astype(float), S['made'])
    m.save_model(SHOT_MODEL_FILE)
    print(f"  shot model fit on {len(S)} shots -> {SHOT_MODEL_FILE}")


# ---------------------------------------------------------------- pregame values and the margin correction
def _values(t, upto_date=None):
    """Per team: shrunk quality / luck from the given team-games (already limited to earlier games), league-relative."""
    o = t.merge(t[['event_id', 'team_id'] + COUNTS].rename(columns={'team_id': 'opp_id', **{c: 'o_' + c for c in COUNTS}}),
                on='event_id')
    o = o[o['team_id'] != o['opp_id']]
    agg = o.groupby('team_id')[COUNTS + ['o_' + c for c in COUNTS]].sum()
    n = o.groupby('team_id').size()
    L = t[COUNTS].sum()
    l_xppa, l_luck = L['xpts'] / L['fga'], (L['pts'] - L['xpts']) / L['fga']
    v = pd.DataFrame(index=agg.index)
    for side, pre in (('off', ''), ('def', 'o_')):
        F, Pp, X = agg[pre + 'fga'], agg[pre + 'pts'], agg[pre + 'xpts']
        w = K * F / n                                                    # K games at the team's own volume
        v[f'{side}_xppa'] = (X + w * l_xppa) / (F + w) - l_xppa
        v[f'{side}_luck'] = (Pp - X) / (F + w) - l_luck * F / (F + w)
    v['gp'] = n
    return v


def margin_adjust(t, home_ids, away_ids, season_start):
    """Correction (points, home minus away) for today's games from all saved team-games since season_start.
    0 where either team has fewer than MIN_GP games. Returns (adj, luck_diff, q_diff)."""
    t = t[t['game_date'] >= pd.Timestamp(season_start)]
    v = _values(t) if len(t) else pd.DataFrame(columns=['off_xppa', 'def_xppa', 'off_luck', 'def_luck', 'gp'])
    h, a = v.reindex(np.asarray(home_ids, dtype='int64')), v.reindex(np.asarray(away_ids, dtype='int64'))
    q = (h['off_xppa'] - h['def_xppa']).values - (a['off_xppa'] - a['def_xppa']).values
    luck = (h['off_luck'] - h['def_luck']).values - (a['off_luck'] - a['def_luck']).values
    ok = (h['gp'].fillna(0).values >= MIN_GP) & (a['gp'].fillna(0).values >= MIN_GP) & np.isfinite(q) & np.isfinite(luck)
    adj = np.where(ok, C_LUCK * np.nan_to_num(luck) + C_Q * np.nan_to_num(q), 0.0)
    return adj, np.where(ok, luck, np.nan), np.where(ok, q, np.nan)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    if '--train-model' in sys.argv:
        train_model(sys.argv[sys.argv.index('--train-model') + 1])
    elif '--load-cache' in sys.argv:
        load_cache(sys.argv[sys.argv.index('--load-cache') + 1])
    else:
        daily()
