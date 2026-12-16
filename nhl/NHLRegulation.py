"""
Regulation result and puck line chances, plus regulation (3-way) prices from The Odds API (started Dec 9 2026).

Empty-net model: the game model's goals include empty-net goals and goals with the extra attacker, and treating the
two teams' goals as independent misses how often games stay close late (it put ~16% of games tied after 60 minutes;
the real rate is 21-25%). So:
  1. regular-play goals = model goals x SCALE (share of regulation goals that are neither empty-net nor
     extra-attacker goals, ~0.88)  ->  margin B from two independent Poissons;
  2. B -> regulation margin through a transition table learned from every past game (lead by 1 in regular play:
     ~41% end as a 2+ goal win, ~14% get tied and go to OT; lead by 2: ~12% end as a 1-goal win; ...).
Honest backtest (fit on earlier seasons, 2024-25 / 2025-26 / 2026-27): regulation 3-way log loss 1.0342 -> 1.0293,
1.0906 -> 1.0665, 1.0239 -> 1.0156; favorite -1.5 log loss 0.6726 / 0.6225 / 0.6513 (market 0.6683 / 0.6230 / 0.6506);
puck line picks at 6%+ value: +0.3% / +0.2% / +10.4% ROI at closing prices (at 3%+: -2.8% overall).

Regulation prices: The Odds API market h2h_3_way (one credit per game). The whole slate is pulled together at the 9 AM MT
run (REG_PULL_HOUR_MT; user, Dec 16 2026), or earlier if within REG_PULL_HOURS of the day's first puck drop (games not posted yet retry each run; each game once), and kept in nhl_parsed/reg_odds.parquet. The free plan is 500 credits
a month shared with the CBB lines (2 per CBB run), so the pull stops when fewer than CREDIT_FLOOR remain.
"""

import os
import sys
from datetime import timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy.stats import poisson

sys.path.insert(0, os.path.dirname(__file__))
import NHLRatings as R  # noqa: E402

REG_ODDS = os.path.join(R.ROOT, 'reg_odds.parquet')
API = 'https://api.the-odds-api.com/v4/sports/icehockey_nhl'
REG_PULL_HOURS = 4
REG_PULL_HOUR_MT = 9      # the window opens at the 9 AM MT run (user, Dec 16 2026; was 4 h before first puck drop)
MT = ZoneInfo('America/Denver')
CREDIT_FLOOR = 50
BOOKS = ['draftkings', 'fanduel', 'betmgm', 'williamhill_us', 'betrivers', 'fanatics', 'bovada']
NICK = {'ANA': 'Ducks', 'BOS': 'Bruins', 'BUF': 'Sabres', 'CGY': 'Flames', 'CAR': 'Hurricanes', 'CHI': 'Blackhawks',
        'COL': 'Avalanche', 'CBJ': 'Blue Jackets', 'DAL': 'Stars', 'DET': 'Red Wings', 'EDM': 'Oilers', 'FLA': 'Panthers',
        'LAK': 'Kings', 'MIN': 'Wild', 'MTL': 'Canadiens', 'NSH': 'Predators', 'NJD': 'Devils', 'NYI': 'Islanders',
        'NYR': 'Rangers', 'OTT': 'Senators', 'PHI': 'Flyers', 'PIT': 'Penguins', 'SJS': 'Sharks', 'SEA': 'Kraken',
        'STL': 'Blues', 'TBL': 'Lightning', 'TOR': 'Maple Leafs', 'UTA': 'Utah', 'VAN': 'Canucks', 'VGK': 'Golden Knights',
        'WSH': 'Capitals', 'WPG': 'Jets'}
M = np.arange(-10, 11)          # regulation margin (home - away)
K = np.arange(16)


def en_model():
    """(SCALE, transition table T[B, regulation margin]) from every completed game's regulation goals."""
    games = pd.read_parquet(os.path.join(R.ROOT, 'games.parquet')).set_index('game_id')
    s = pd.read_parquet(os.path.join(R.ROOT, 'shots.parquet'), columns=['game_id', 'period_type', 'event', 'situation', 'team_id'])
    g = s[(s['event'] == 'goal') & (s['period_type'] == 'REG') & (s['situation'].str.len() == 4)]
    g = g.join(games[['home_id']], on='game_id')
    home = (g['team_id'] == g['home_id']).values
    away_in, home_in = g['situation'].str[0].values, g['situation'].str[3].values
    empty_net = np.where(home, away_in == '0', home_in == '0')       # scored into an empty net
    extra = np.where(home, home_in == '0', away_in == '0')           # scored with own goalie pulled
    sign = np.where(home, 1, -1)
    g = g.assign(B=np.where(~empty_net & ~extra, sign, 0), Rm=sign, normal=(~empty_net & ~extra).astype(int))
    per = g.groupby('game_id').agg(B=('B', 'sum'), Rm=('Rm', 'sum'), normal=('normal', 'sum'))
    done = games[games['home_score'].notna()].join(per, how='left').fillna({'B': 0, 'Rm': 0, 'normal': 0})
    scale = float(done['normal'].sum() / (done['home_score'] + done['away_score']).sum())
    T = np.zeros((len(M), len(M)))
    for b, r in zip(done['B'].clip(-4, 4).astype(int), done['Rm'].clip(-10, 10).astype(int)):
        T[b + 10, r + 10] += 1
    for i in range(len(M)):
        if T[i].sum() == 0:
            T[i, i] = 1
    return scale, T / T.sum(1, keepdims=True)


def probs(lam_home, lam_away, scale, T):
    """DataFrame of p_reg_home / p_reg_draw / p_reg_away and p_h2 (home wins by 2+) / p_a2 (away wins by 2+)."""
    lh, la = np.asarray(lam_home, float) * scale, np.asarray(lam_away, float) * scale
    J = poisson.pmf(K[None, :], lh[:, None])[:, :, None] * poisson.pmf(K[None, :], la[:, None])[:, None, :]
    D = K[:, None] - K[None, :]
    B = np.stack([(J * (D == m)).sum((1, 2)) for m in M], 1)
    Rd = (B / B.sum(1, keepdims=True)) @ T
    return pd.DataFrame({'p_reg_home': Rd[:, M > 0].sum(1), 'p_reg_draw': Rd[:, M == 0].sum(1),
                         'p_reg_away': Rd[:, M < 0].sum(1), 'p_h2': Rd[:, M >= 2].sum(1), 'p_a2': Rd[:, M <= -2].sum(1)})


def pull_reg_odds(j, now):
    """Regulation prices for all of today's unstarted games once the slate window opens (one credit per game).
    j: today's predictions indexed by game_id with start_utc / home_abbrev / away_abbrev. Never raises."""
    key = os.environ.get('ODDS_API_KEY')
    have = pd.read_parquet(REG_ODDS) if os.path.exists(REG_ODDS) else pd.DataFrame(columns=['game_id'])
    start = pd.to_datetime(j['start_utc'], utc=True)
    now_ts = pd.Timestamp(now)
    # whole slate at once: the window opens at the 9 AM MT run (or within REG_PULL_HOURS of the first puck drop) and
    # stays open for the day (a pull already made today keeps it open after the early games start), so games whose
    # line wasn't posted yet are retried each run
    pulled_today = (pd.to_datetime(have['pulled_utc'], utc=True).dt.tz_convert(MT).dt.date == now_ts.tz_convert(MT).date()).any() \
        if 'pulled_utc' in have and len(have) else False
    upcoming = start > now_ts
    open_now = (now_ts.tz_convert(MT).hour >= REG_PULL_HOUR_MT) or start[upcoming].min() - now_ts <= timedelta(hours=REG_PULL_HOURS)
    if not upcoming.any() or not (pulled_today or open_now):
        return
    due = j[upcoming & ~j.index.isin(have['game_id'])]
    if due.empty:
        return
    if not key:
        print('::warning::ODDS_API_KEY not set; no regulation prices this run')
        return
    try:
        ev = requests.get(f'{API}/events', params={'apiKey': key}, timeout=30)
        ev.raise_for_status()
        left = int(ev.headers.get('x-requests-remaining') or 0)
        rows = []
        for gid, r in due.iterrows():
            if left < CREDIT_FLOOR + 1:
                print(f'::warning::Odds API credits low ({left} left); regulation prices skipped')
                break
            st = pd.Timestamp(r['start_utc'])
            st = st.tz_localize('UTC') if st.tzinfo is None else st
            match = [e for e in ev.json() if NICK.get(r['home_abbrev'], '#') in e['home_team'] and NICK.get(r['away_abbrev'], '#') in e['away_team']
                     and abs(pd.Timestamp(e['commence_time']) - st) <= timedelta(hours=3)]
            if not match:
                print(f"  regulation price: no Odds API event for {r['away_abbrev']} @ {r['home_abbrev']}")
                continue
            e = match[0]
            o = requests.get(f"{API}/events/{e['id']}/odds", params={'apiKey': key, 'regions': 'us', 'markets': 'h2h_3_way',
                                                                      'oddsFormat': 'american'}, timeout=30)
            o.raise_for_status()
            left = int(o.headers.get('x-requests-remaining') or left - 1)
            books = {b['key']: b for b in o.json().get('bookmakers', [])}
            book = next((books[b] for b in BOOKS if b in books), None)
            mk = next((m for m in (book or {}).get('markets', []) if m['key'] == 'h2h_3_way'), None)
            if not mk:
                print(f"  regulation price: none posted yet for {r['away_abbrev']} @ {r['home_abbrev']} (tries again next run)")
                continue
            px = {x['name']: x['price'] for x in mk['outcomes']}
            rows.append({'game_id': gid, 'pulled_utc': now.isoformat(timespec='seconds'), 'reg_book': book['title'],
                         'reg_home': px.get(e['home_team']), 'reg_draw': px.get('Draw'), 'reg_away': px.get(e['away_team'])})
        if rows:
            pd.concat([have, pd.DataFrame(rows)], ignore_index=True).to_parquet(REG_ODDS, index=False)
        print(f'Regulation prices pulled for {len(rows)} game(s); Odds API credits left {left}')
    except Exception as ex:
        print(f'::warning::regulation prices unavailable ({type(ex).__name__}: {ex})')


def load_reg_odds():
    return pd.read_parquet(REG_ODDS).set_index('game_id') if os.path.exists(REG_ODDS) else pd.DataFrame(
        columns=['reg_book', 'reg_home', 'reg_draw', 'reg_away'])
