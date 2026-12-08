"""
NHL predictions for one day's games (started Dec 8 2026). Meant to run later in the day, once starters are confirmed.

    python nhl/NHLPredict.py [YYYY-MM-DD] [--no-update] [--save]   (--save: write to Databricks nhl_predictions)

Steps:
  1. bring the data up to date (NHLPull download from a few days back + parse, then xG for new shots)
  2. the day's unplayed games from the NHL schedule
  3. starting goalies from ESPN (Expected / Confirmed) -> each goalie's current rating
  4. game model (NHLRatings V2: team xG + goals ratings, this-season xG, back-to-backs, league trend, opposing goalie),
     Poisson regression on all completed games since 2022-23
  5. win probability (independent Poisson, regulation ties 50/50) and over/under probability for ESPN's total line
     (spread of misses taken from last season's out-of-sample predictions)
Output: printed table + nhl_parsed/predictions/{date}.parquet. Market lines are shown for comparison only;
they are not model inputs and no picks are made yet.
"""

import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(__file__))
import NHLGoalies as NG  # noqa: E402
import NHLLines as NL  # noqa: E402
import NHLPull as NP  # noqa: E402
import NHLLineup as LU  # noqa: E402
import NHLRatings as R  # noqa: E402

OUT = os.path.join(R.ROOT, 'predictions')
K = np.arange(16)


def update_data():
    g = pd.read_parquet(os.path.join(R.ROOT, 'games.parquet'), columns=['game_date'])
    first = (date.fromisoformat(g['game_date'].max()) - timedelta(days=3)).isoformat()
    NP.download(first)
    NP.parse(merge=True)
    R.update_xg()
    LU.build(merge=True)            # skater lines (needs the new games' xG)


def upcoming(day):
    j = requests.get(f'{NP.API}/schedule/{day}', headers={'User-Agent': 'hobby-nhl-model/0.1'}, timeout=30).json()
    rows = []
    for d in j.get('gameWeek', []):
        if d['date'] != day:
            continue
        for g in d['games']:
            if g.get('gameType') in (2, 3) and g.get('gameState') in ('FUT', 'PRE'):
                rows.append({'game_id': g['id'], 'season': g['season'], 'game_type': g['gameType'], 'game_date': day,
                             'start_utc': g.get('startTimeUTC'), 'home_id': g['homeTeam']['id'], 'away_id': g['awayTeam']['id'],
                             'home_abbrev': g['homeTeam']['abbrev'], 'away_abbrev': g['awayTeam']['abbrev']})
    return pd.DataFrame(rows)


def _probs(lh, la):
    J = NP_pmf(lh)[:, :, None] * NP_pmf(la)[:, None, :]
    win = (J * np.tril(np.ones((16, 16)), -1)).sum((1, 2))
    tie = (J * np.eye(16)).sum((1, 2))
    return win + 0.5 * tie, tie


def NP_pmf(lam):
    from scipy.stats import poisson
    return poisson.pmf(K[None, :], np.asarray(lam)[:, None])


def fit_models(d):
    """Game model on all completed games since 2022-23, plus last season's out-of-sample total misses."""
    from sklearn.linear_model import PoissonRegressor
    done = d[d['gf'].notna() & (d['season'] > 20212022)]
    model = PoissonRegressor(alpha=1e-6, max_iter=2000).fit(done[R.V3], done['gf'])
    prev = R.CURRENT - 10001                                    # 20252026
    tr, te = done[done['season'] < prev], done[done['season'] == prev]
    m2 = PoissonRegressor(alpha=1e-6, max_iter=2000).fit(tr[R.V3], tr['gf'])
    te = te.assign(lam=m2.predict(te[R.V3]))
    h, a = te[te['home'] == 1].set_index('game_id'), te[te['home'] == 0].set_index('game_id')
    j = h[['lam', 'gf']].join(a[['lam', 'gf']], rsuffix='_a', how='inner')
    _, tie = _probs(j['lam'], j['lam_a'])
    games = pd.read_parquet(os.path.join(R.ROOT, 'games.parquet')).set_index('game_id')
    so_per_tie = (games['last_period_type'] == 'SO').mean() / tie.mean()
    settled = games.loc[j.index, 'home_score'] + games.loc[j.index, 'away_score']
    resid = (settled - (j['lam'] + j['lam_a'] + tie * so_per_tie)).values
    return model, resid, so_per_tie


def espn_lines(day):
    """ESPN event per matchup with DraftKings/ESPN BET moneyline + total (display only)."""
    sb = requests.get(NL.SB.format(d=day.replace('-', '')), headers={'User-Agent': 'hobby-nhl-model/0.1'}, timeout=30).json()
    out = {}
    for ev in sb.get('events', []):
        c = ev['competitions'][0]
        t = {x['homeAway']: NL.ABBR.get(x['team']['abbreviation'], x['team']['abbreviation']) for x in c['competitors']}
        it = NL._pick((requests.get(NL.ODDS.format(e=ev['id']), headers={'User-Agent': 'hobby-nhl-model/0.1'},
                                    timeout=30).json() or {}).get('items', []))
        if it:
            out[(t['home'], t['away'])] = {'ml_home': (it.get('homeTeamOdds') or {}).get('moneyLine'),
                                           'ml_away': (it.get('awayTeamOdds') or {}).get('moneyLine'),
                                           'total': it.get('overUnder'), 'over_odds': it.get('overOdds'),
                                           'under_odds': it.get('underOdds'), 'book': (it.get('provider') or {}).get('name')}
    return out


def american(p):
    """Fair American odds for a win probability (no sportsbook cut): 0.583 -> -140, 0.40 -> +150."""
    if p != p:
        return None
    return round(-100 * p / (1 - p)) if p >= 0.5 else round(100 * (1 - p) / p)


def ev(p, price):
    """Expected units won per 1 unit risked at an American price, if our probability p is right."""
    if p != p or price is None or price != price:
        return np.nan
    price = float(price)
    win = 100 / -price if price < 0 else price / 100
    return p * win - (1 - p)


def _fmt(o):
    return '-' if o is None or o != o else f'{int(o):+d}'


def _novig(mh, ma):
    def imp(m):
        return -m / (-m + 100) if m < 0 else 100 / (m + 100)
    if mh is None or ma is None:
        return np.nan
    ph, pa = imp(float(mh)), imp(float(ma))
    return ph / (ph + pa)


TABLE = 'workspace.default.nhl_predictions'
COLS = {  # column -> SQL type
    'game_date': 'STRING', 'game_id': 'BIGINT', 'start_utc': 'STRING', 'away_abbrev': 'STRING', 'home_abbrev': 'STRING',
    'pred_away': 'DOUBLE', 'pred_home': 'DOUBLE', 'p_home': 'DOUBLE', 'model_ml_away': 'BIGINT', 'model_ml_home': 'BIGINT',
    'book': 'STRING', 'ml_away': 'BIGINT', 'ml_home': 'BIGINT', 'mkt_home': 'DOUBLE', 'ev_away': 'DOUBLE', 'ev_home': 'DOUBLE',
    'exp_total': 'DOUBLE', 'total': 'DOUBLE', 'over_odds': 'BIGINT', 'under_odds': 'BIGINT', 'p_over': 'DOUBLE',
    'ev_over': 'DOUBLE', 'ev_under': 'DOUBLE', 'away_goalie': 'STRING', 'away_goalie_status': 'STRING',
    'away_goalie_rating': 'DOUBLE', 'home_goalie': 'STRING', 'home_goalie_status': 'STRING', 'home_goalie_rating': 'DOUBLE',
    'away_b2b': 'BIGINT', 'home_b2b': 'BIGINT', 'away_lineup': 'DOUBLE', 'home_lineup': 'DOUBLE', 'model': 'STRING',
    'run_utc': 'STRING'}


def save_predictions(j):
    """Upsert into nhl_predictions: rows for these (unstarted) games are replaced; started games are never touched."""
    from datetime import datetime, timezone
    from databricks import sql
    from dotenv import load_dotenv
    load_dotenv()
    df = j.reset_index().rename(columns={'lam': 'pred_home', 'lam_a': 'pred_away', 'b2b': 'home_b2b', 'b2b_a': 'away_b2b',
                                         'rel_v_prod': 'home_lineup', 'rel_v_prod_a': 'away_lineup'})
    df['model'] = 'v3'
    df['run_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    df = df[list(COLS)]

    def val(v, t):
        if v is None or (isinstance(v, float) and v != v):
            return None
        return int(float(v)) if t == 'BIGINT' else float(v) if t == 'DOUBLE' else str(v)
    rows = [tuple(val(r[c], t) for c, t in COLS.items()) for _, r in df.iterrows()]
    with sql.connect(server_hostname=os.environ['DATABRICKS_HOST'].replace('https://', ''),
                     http_path=os.environ['DATABRICKS_HTTP_PATH'], access_token=os.environ['DATABRICKS_TOKEN']) as c:
        with c.cursor() as cur:
            cur.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} ({', '.join(f'{k} {t}' for k, t in COLS.items())}) USING DELTA")
            ids = ', '.join(str(int(g)) for g in df['game_id'])
            cur.execute(f'DELETE FROM {TABLE} WHERE game_id IN ({ids})')
            ph = '(' + ', '.join(['?'] * len(COLS)) + ')'
            cur.executemany(f"INSERT INTO {TABLE} ({', '.join(COLS)}) VALUES {ph}", rows)
    print(f'Saved {len(rows)} predictions to {TABLE}')


def predict(day=None, update=True, save=False):
    day = day or date.today().isoformat()
    if update:
        update_data()
    up = upcoming(day)
    if up.empty:
        print(f'No unplayed games on {day}')
        return None
    R.UPCOMING = up[['game_id', 'season', 'game_type', 'game_date', 'home_id', 'away_id']]
    d = R.frame(20)
    R.UPCOMING = None
    st = NG.starters(day.replace('-', ''))
    NG.log(st)
    # opponent's starting goalie rating for each upcoming team row (missing starter -> league average 0)
    abbr = {**dict(zip(up['home_id'], up['home_abbrev'])), **dict(zip(up['away_id'], up['away_abbrev']))}
    g_rate = dict(zip(st['team'], st['rating']))
    rows = d[d['game_id'].isin(up['game_id'])].copy()
    rows['goalie_rating'] = rows['opp_id'].map(abbr).map(g_rate).fillna(0.0)
    # tonight's lineups: each team's last lineup minus players ESPN lists Out / injured reserve
    out_ids, inj = LU.injured_out()
    lf = LU.upcoming_features(up, out_ids)
    rows = LU.attach(rows, lf)
    removed = lf.groupby('team_id')['n_dressed'].first()
    model, resid, so_per_tie = fit_models(d)
    rows['lam'] = model.predict(rows[R.V3])
    h, a = rows[rows['home'] == 1].set_index('game_id'), rows[rows['home'] == 0].set_index('game_id')
    j = up.set_index('game_id').join(h[['lam', 'b2b']]).join(a[['lam', 'b2b']], rsuffix='_a')
    j = j.join(h[['rel_v_prod']]).join(a[['rel_v_prod']], rsuffix='_a')
    j = j.dropna(subset=['lam', 'lam_a'])
    j['p_home'], tie = _probs(j['lam'], j['lam_a'])
    j['exp_total'] = j['lam'] + j['lam_a'] + tie * so_per_tie
    gs = st.set_index('team')
    for side, col in (('home', 'home_abbrev'), ('away', 'away_abbrev')):
        j[f'{side}_goalie'] = j[col].map(gs['goalie'])
        j[f'{side}_goalie_status'] = j[col].map(gs['status'])
        j[f'{side}_goalie_rating'] = j[col].map(gs['rating'])
    lines = espn_lines(day)
    for c in ('ml_home', 'ml_away', 'total', 'over_odds', 'under_odds', 'book'):
        j[c] = [lines.get((hh, aa), {}).get(c) for hh, aa in zip(j['home_abbrev'], j['away_abbrev'])]
    j['mkt_home'] = [_novig(mh, ma) for mh, ma in zip(j['ml_home'], j['ml_away'])]
    v = j['exp_total'].values[:, None] + resid[None, :]
    t = pd.to_numeric(j['total'], errors='coerce').values[:, None]
    over, under = (v > t).mean(1), (v < t).mean(1)
    j['p_over'] = np.where(np.isnan(t[:, 0]), np.nan, over / np.maximum(over + under, 1e-9))
    j['p_under'] = 1 - j['p_over']
    j['model_ml_home'] = j['p_home'].map(american)
    j['model_ml_away'] = (1 - j['p_home']).map(american)
    j['ev_home'] = [ev(p, m) for p, m in zip(j['p_home'], j['ml_home'])]
    j['ev_away'] = [ev(1 - p, m) for p, m in zip(j['p_home'], j['ml_away'])]
    j['ev_over'] = [ev(p, m if m is not None else -110) for p, m in zip(j['p_over'], j['over_odds'])]
    j['ev_under'] = [ev(p, m if m is not None else -110) for p, m in zip(j['p_under'], j['under_odds'])]
    os.makedirs(OUT, exist_ok=True)
    j.reset_index().to_parquet(os.path.join(OUT, f'{day}.parquet'), index=False)
    print(f'\nNHL {day}: {len(j)} games. Model line = our fair odds (no cut); EV = expected units per 1u bet at the Vegas price')
    for gid, r in j.sort_values('start_utc').iterrows():
        b2b = ' [B2B: ' + ', '.join(x for x, f in ((r.away_abbrev, r.b2b_a), (r.home_abbrev, r.b2b)) if f == 1) + ']' if (r.b2b or r.b2b_a) else ''
        print(f'  {r.away_abbrev} {r.lam_a:.1f} @ {r.home_abbrev} {r.lam:.1f}{b2b}   '
              f'(lineup vs recent: {r.away_abbrev} {r.rel_v_prod_a:+.2f}, {r.home_abbrev} {r.rel_v_prod:+.2f})')
        print(f'      ML     model {r.away_abbrev} {_fmt(r.model_ml_away)} / {r.home_abbrev} {_fmt(r.model_ml_home)} | '
              f'{r.book or "Vegas"} {_fmt(r.ml_away)} / {_fmt(r.ml_home)} | EV {r.away_abbrev} {r.ev_away:+.1%}, {r.home_abbrev} {r.ev_home:+.1%}')
        if r.p_over == r.p_over:
            print(f'      Total  model {r.exp_total:.2f}, over {r.total}: {r.p_over:.0%} (model O {_fmt(american(r.p_over))} / U {_fmt(american(r.p_under))}) | '
                  f'Vegas O {_fmt(r.over_odds)} / U {_fmt(r.under_odds)} | EV over {r.ev_over:+.1%}, under {r.ev_under:+.1%}')
        print(f'      Goalies {r.away_goalie} [{r.away_goalie_status}, {r.away_goalie_rating:+.3f}] vs '
              f'{r.home_goalie} [{r.home_goalie_status}, {r.home_goalie_rating:+.3f}]')
    if save:
        save_predictions(j)
    return j


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    predict(args[0] if args else None, update='--no-update' not in sys.argv, save='--save' in sys.argv)
