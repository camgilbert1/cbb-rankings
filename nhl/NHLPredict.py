"""
NHL predictions for one day's games (started Dec 8 2026). Run hourly through the afternoon (PC task triggers the
GitHub workflow); each run re-predicts games that haven't started with the latest goalies, prices and injuries.

    python nhl/NHLPredict.py [YYYY-MM-DD] [--full | --light] [--save]

  --full / --light  force the data update on / off. Default: full update on the first run of the day (new games,
                    xG, skater lines), light runs after that (goalies, prices, injuries only).
  --save            write predictions + locked picks to nhl_parsed (NHLStore.py pushes them to the Databricks volume;
                    no SQL warehouse is used).

Steps:
  1. bring the data up to date (NHLPull download from a few days back + merge, xG for new shots, skater lines)
  2. the day's unplayed games from the NHL schedule
  3. starting goalies from ESPN (Expected / Confirmed) -> each goalie's career rating
  4. game model (NHLRatings.MODEL, v4.3: team xG + goals ratings, this-season xG, back-to-backs, opposing goalie,
     lineup strength incl. power-play / penalty-kill units vs recent lineups), Poisson regression on games since 2022-23
  5. win probability (independent Poisson, regulation ties 50/50) and over/under probability for ESPN's total line
     (calibrated on past seasons' gap between our total and the line; see fit_models)
  6. beta picks: lock at any run with both goalies named (expected or confirmed) once a market clears its value bar (see lock_picks);
     graded once the game is final
Market lines are never model inputs; they're only used to measure value and to grade.
"""

import os
import sys
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(__file__))
import NHLGoalies as NG  # noqa: E402
import NHLLines as NL  # noqa: E402
import NHLPull as NP  # noqa: E402
import NHLLineup as LU  # noqa: E402
import NHLRegulation as NR  # noqa: E402
import NHLPower as NPW  # noqa: E402
import NHLProps as NPR  # noqa: E402
import NHLRatings as R  # noqa: E402
import NHLEdge as NE  # noqa: E402
from NHLStore import MODEL_VERSION  # noqa: E402

OUT = os.path.join(R.ROOT, 'predictions')
ET = ZoneInfo('America/New_York')
K = np.arange(16)


def update_data():
    g = pd.read_parquet(os.path.join(R.ROOT, 'games.parquet'), columns=['game_date'])
    first = (date.fromisoformat(g['game_date'].max()) - timedelta(days=3)).isoformat()
    NP.download(first)
    NP.download_shifts()            # shift charts for the new games (on-ice ratings)
    NP.parse(merge=True)
    R.update_xg()
    LU.build(merge=True)            # skater lines (needs the new games' xG)
    import NHLOnIce
    NHLOnIce.build(merge=True)      # on-ice 5-on-5 xG for / against per skater
    import NHLPlayers
    NHLPlayers.build_stints(merge=True)   # 5-on-5 stints for player impact ratings (v4.7)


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
    """Game model on all completed games since 2022-23, plus the over/under calibration.

    Over/under (Dec 8 2026): P(over) = logistic(a + b x (our total - the line)), learned from out-of-sample
    predictions (each season predicted by a model trained only on earlier seasons) against ESPN's historical lines.
    The old way (our total plus last season's misses) was about 2.5-3x too confident: worse than a coin flip on
    over/under log loss (0.698 vs 0.693). This one scored 0.692 in the honest backtest.

    Win calibration (Dec 10 2026): P(home win) = logistic(a + b x logit(Poisson win chance)), learned from the same
    out-of-sample predictions vs results. The plain Poisson win chance was ~20% too close to 50/50 in all four
    test seasons (favourites: model 57.4%, actual 59.5%), which made most moneyline value plays underdogs (88%).
    Walk-forward (refit monthly): log loss 0.6644 -> 0.6640, better in 3 of 4 seasons (2025-26 worse), favourites
    59.1%, dog share 77%. Moneyline only: puck line / regulation come from NHLRegulation, totals from the O/U fit."""
    from sklearn.linear_model import LogisticRegression, PoissonRegressor
    done = d[d['gf'].notna() & (d['season'] > 20212022)]
    model = PoissonRegressor(alpha=1e-6, max_iter=2000).fit(done[R.MODEL], done['gf'])
    games = pd.read_parquet(os.path.join(R.ROOT, 'games.parquet')).set_index('game_id')
    lines = pd.read_parquet(os.path.join(R.ROOT, 'lines.parquet')).set_index('game_id')[['total']]
    # Dec 17 2026: lines.parquet (ESPN history) is only rebuilt by hand and stopped at 12-06; games after it come from
    # our own predictions_log (DraftKings total at the last run before puck drop), so the O/U fit stays current.
    if os.path.exists(PRED_LOG):
        log = pd.read_parquet(PRED_LOG, columns=['game_id', 'total', 'run_utc', 'start_utc'])
        log = log[pd.to_datetime(log['run_utc'], utc=True) < pd.to_datetime(log['start_utc'], utc=True)]
        log = log.dropna(subset=['total']).sort_values('run_utc').groupby('game_id').tail(1).set_index('game_id')[['total']]
        lines = pd.concat([lines, log[~log.index.isin(lines.index)]])
    parts = []
    for season in sorted(s for s in done['season'].unique() if s >= 20232024):
        tr, te = done[done['season'] < season], done[done['season'] == season]
        m = PoissonRegressor(alpha=1e-6, max_iter=2000).fit(tr[R.MODEL], tr['gf'])
        te = te.assign(lam=m.predict(te[R.MODEL]))
        h, a = te[te['home'] == 1].set_index('game_id'), te[te['home'] == 0].set_index('game_id')
        j = h[['lam']].join(a[['lam']], rsuffix='_a', how='inner')
        win, tie = _probs(j['lam'], j['lam_a'])
        parts.append(j.assign(win=win, tie=tie))
    oos = pd.concat(parts)
    global OOS_LAM
    OOS_LAM = oos[['lam', 'lam_a']].copy()      # out-of-sample expected goals per past game: points props feature (NHLProps)
    wc = oos.join(games[['home_score', 'away_score']], how='inner').dropna(subset=['home_score', 'away_score'])
    x = np.log(wc['win'] / (1 - wc['win'])).values[:, None]
    lw = LogisticRegression(C=1e6).fit(x, (wc['home_score'] > wc['away_score']).astype(int))
    wcal = (float(lw.intercept_[0]), float(lw.coef_[0][0]))
    print(f'Win calibration: {len(wc)} games, P(home) = logistic({wcal[0]:+.3f} + {wcal[1]:.3f} x logit(Poisson win chance))')
    so_per_tie = (games['last_period_type'] == 'SO').mean() / oos['tie'].mean()
    oos['model_total'] = oos['lam'] + oos['lam_a'] + oos['tie'] * so_per_tie
    oos = oos.join(lines, how='inner').join(games[['home_score', 'away_score']], how='inner').dropna(subset=['total'])
    oos['actual'] = oos['home_score'] + oos['away_score']
    oos = oos[oos['actual'] != oos['total']]
    # v4.7 (Dec 2026): + lineup chaos (both lineups' player-impact offense + defense, xG per game above average).
    # Dec 15 2026 backtest: O/U log loss 0.6919 -> 0.6906, better in both test seasons; it beat the market price too.
    oos = oos.join(_chaos(d), how='left').fillna({'chaos': 0.0})
    X = np.column_stack([oos['model_total'] - oos['total'], oos['chaos']])
    lr = LogisticRegression(C=1e6).fit(X, (oos['actual'] > oos['total']).astype(int))
    ou = (float(lr.intercept_[0]), float(lr.coef_[0][0]), float(lr.coef_[0][1]))
    print(f'Over/under calibration: {len(oos)} games, P(over) = logistic({ou[0]:+.3f} {ou[1]:+.3f} x (our total - line) '
          f'{ou[2]:+.3f} x lineup chaos)')
    return model, ou, so_per_tie, wcal


def _chaos(d):
    """Per game: both lineups' player-impact offense + defense (NHLPlayers), from the home team's row."""
    h = d[d['home'] == 1].set_index('game_id')
    cols = [c for c in ('p_off', 'p_def', 'o_p_off', 'o_p_def') if c in h.columns]
    return h[cols].sum(axis=1).rename('chaos').to_frame()


def calibrate_win(p, wcal):
    """Poisson win chance -> calibrated win chance (fit_models' win calibration)."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(wcal[0] + wcal[1] * np.log(p / (1 - p)))))


def espn_lines(day):
    """ESPN event per matchup with DraftKings/ESPN BET moneyline + total (display only)."""
    sb = requests.get(NL.SB.format(d=day.replace('-', '')), headers={'User-Agent': 'hobby-nhl-model/0.1'}, timeout=30).json()
    out = {}
    for ev in sb.get('events', []):
        c = ev['competitions'][0]
        t = {x['homeAway']: NL.ABBR.get(x['team']['abbreviation'], x['team']['abbreviation']) for x in c['competitors']}
        it = NL._pick((requests.get(NL.ODDS.format(e=ev['id']), headers={'User-Agent': 'hobby-nhl-model/0.1'},
                                    timeout=30).json() or {}).get('items', []), NL.LIVE_PREFERRED)
        if it:
            out[(t['home'], t['away'])] = {'ml_home': (it.get('homeTeamOdds') or {}).get('moneyLine'),
                                           'ml_away': (it.get('awayTeamOdds') or {}).get('moneyLine'),
                                           'total': it.get('overUnder'), 'over_odds': it.get('overOdds'),
                                           'under_odds': it.get('underOdds'), 'book': ((it.get('provider') or {}).get('name') or '').replace('Draft Kings', 'DraftKings') or None,
                                           'pl_home': it.get('spread'), 'pl_odds_home': (it.get('homeTeamOdds') or {}).get('spreadOdds'),
                                           'pl_odds_away': (it.get('awayTeamOdds') or {}).get('spreadOdds')}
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


PRED_FILE = os.path.join(R.ROOT, 'predictions.parquet')      # latest prediction per game
PRED_LOG = os.path.join(R.ROOT, 'predictions_log.parquet')    # every run (line movement, goalie changes)
PICKS_FILE = os.path.join(R.ROOT, 'picks.parquet')            # beta picks, one row per game and market
UPDATED = os.path.join(R.ROOT, 'updated.json')                 # ET date of the last full data update

# Beta pick rules (Dec 8 2026). Not official: the backtest still lost 1-3% betting value, so these are tracked to see
# whether live results hold up. A pick locks at any run once both goalies are confirmed and value is 3%+.
# Dec 9 2026: at a game's LAST run before puck drop, ESPN's "Expected" goalie counts too (ESPN sometimes never
# confirms: Kraken's Kokko stayed "Expected" all day Dec 8 and started). Morning "Expected" can be wrong (3 of 20 on
# Dec 8), so earlier runs still wait for Confirmed.
EV_MIN = 0.03              # value of 3%+ at the price shown when the pick locks
EV_MIN_PL = 0.06           # puck line needs 6%+ (Dec 9 2026: backtest +1.2% ROI at 6%, -2.8% at 3%; user chose 6%); on the market blend since Dec 11
EV_MIN_ML = 0.01           # moneyline: 1%+ on the market blend below (v4.6, Dec 15 2026; was 3%, and 6% on our number alone before Dec 11)
# Dec 15 2026 honest backtest (v4.5, 3 seasons): 3% bar 435 bets +5.8%; 1% bar 735 bets +7.4%; the added 1-3% edge bets alone 300, +9.9%, positive every season.
# Market blend for moneyline picks (Dec 10 2026, user approved): P = BLEND_W x our calibrated chance + (1 - BLEND_W) x
# DraftKings' no-vig chance. Decides ML picks only; the model never sees market prices. Walk-forward, 3,709 games:
# blend log loss 0.6628 vs market 0.6639 vs ours 0.6646; ML picks at 3%+ +4.5% ROI, positive in all 4 seasons
# (ours alone at 6%+: +2.5%, one losing season). ~7 ML plays a week; some nights none.
BLEND_W = 0.5
OOS_LAM = pd.DataFrame(columns=['lam', 'lam_a'])   # set by fit_models
EV_MIN_TOT = 0.01          # totals need 1%+ (Dec 17 2026, user: honest 3 seasons 1% 1130 bets +45.3u +4.0%, 3% 641 bets +33.3u +5.2%; 1-2% band +4.8% every season; was 3%)
SIDE_MARKETS = ('ml', 'pl', 'reg')   # one of these per game (Dec 11 2026)
ML_MAX_FAV = -170          # no moneyline pick on a favorite priced worse than -170 (user's limit; -140 Dec 9, -170 Dec 16 2026)
UNITS = 1.0
# Dec 17 2026 (user): picks lock with ESPN's Expected goalies (no wait for Confirmed). A locked pick always stands; if
# a starter changes before puck drop the pick gets a goalie_note (shown on the site) naming the new goalie.
REQUIRE_CONFIRMED = False
RUN_EVERY_MIN = 60         # runs come hourly (PC task, 9:05 AM - 7:05 PM MT)
LAST_RUN_HOUR_MT = 19      # the 7:05 PM MT run is the day's last
MT = ZoneInfo('America/Denver')


def final_run(start_utc, now):
    """True when no later run will come before puck drop: the game starts within RUN_EVERY_MIN minutes, or this is
    the day's last run."""
    start = pd.Timestamp(start_utc)
    start = start.tz_localize('UTC') if start.tzinfo is None else start.tz_convert('UTC')
    return (start - pd.Timestamp(now)).total_seconds() <= RUN_EVERY_MIN * 60 or now.astimezone(MT).hour >= LAST_RUN_HOUR_MT

KEEP = ['game_date', 'game_id', 'start_utc', 'away_abbrev', 'home_abbrev', 'pred_away', 'pred_home', 'p_home',
        'model_ml_away', 'model_ml_home', 'book', 'ml_away', 'ml_home', 'mkt_home', 'ev_away', 'ev_home',
        'p_blend_home', 'ev_bl_home', 'ev_bl_away', 'exp_total',
        'total', 'over_odds', 'under_odds', 'p_over', 'ev_over', 'ev_under', 'away_goalie', 'away_goalie_status',
        'away_goalie_rating', 'home_goalie', 'home_goalie_status', 'home_goalie_rating', 'away_b2b', 'home_b2b',
        'away_lineup', 'home_lineup', 'model', 'run_utc',
        'pl_home', 'pl_odds_home', 'pl_odds_away', 'p_pl_home', 'ev_pl_home', 'ev_pl_away',
        'p_pl_home_raw', 'mkt_pl_home', 'p_reg_home', 'p_reg_draw', 'p_reg_away', 'p_reg_home_bl', 'p_reg_away_bl', 'reg_book', 'reg_home', 'reg_draw', 'reg_away', 'ev_reg_home', 'ev_reg_away',
        'reg_watch']


def _num(df, cols):
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


def save_predictions(j, now):
    """predictions.parquet keeps the latest run per game (games that started keep their last pre-game numbers);
    predictions_log.parquet keeps every run."""
    df = j.reset_index().rename(columns={'lam': 'pred_home', 'lam_a': 'pred_away', 'b2b': 'home_b2b', 'b2b_a': 'away_b2b',
                                         'rel_v_prod': 'home_lineup', 'rel_v_prod_a': 'away_lineup'})
    df['model'] = MODEL_VERSION
    df['run_utc'] = now.isoformat(timespec='seconds')
    df = _num(df.reindex(columns=KEEP).copy(), ['ml_away', 'ml_home', 'total', 'over_odds', 'under_odds', 'pl_home', 'pl_odds_home',
                                                'pl_odds_away', 'reg_home', 'reg_draw', 'reg_away'])
    old = pd.read_parquet(PRED_FILE) if os.path.exists(PRED_FILE) else pd.DataFrame(columns=KEEP)
    pd.concat([old[~old['game_id'].isin(df['game_id'])], df], ignore_index=True).to_parquet(PRED_FILE, index=False)
    log = pd.read_parquet(PRED_LOG) if os.path.exists(PRED_LOG) else pd.DataFrame(columns=KEEP)
    pd.concat([log, df], ignore_index=True).to_parquet(PRED_LOG, index=False)
    print(f'Saved {len(df)} predictions ({PRED_FILE})')


def good_til(prob, ev_min=EV_MIN):
    """Worst American price that still has ev_min value at our win probability ("good til"). A +130 pick may be
    good til +124; a -140 pick good til -150. Rounded so the shown price itself still clears the bar."""
    import math
    w = (ev_min + 1 - prob) / prob             # profit per unit needed
    return math.ceil(100 * w) if w >= 1 else -math.floor(100 / w)


def _favorite(r):
    """'home' / 'away' = the moneyline favorite (lower price), None without both moneylines or on a pick'em."""
    mh, ma = r.get('ml_home'), r.get('ml_away')
    if mh is None or ma is None or mh != mh or ma != ma or float(mh) == float(ma):
        return None
    return 'home' if float(mh) < float(ma) else 'away'


def pregame_ids(day):
    """Game ids the NHL still lists as not started (FUT / PRE) right now; None if the check fails (then nothing
    extra is blocked: j already holds only games that were pre-game when this run started)."""
    try:
        sch = requests.get(f'{NP.API}/schedule/{day}', headers={'User-Agent': 'hobby-nhl-model/0.1'}, timeout=30).json()
        return {g['id'] for d in sch.get('gameWeek', []) if d['date'] == day for g in d['games'] if g.get('gameState') in ('FUT', 'PRE')}
    except Exception as e:
        print(f'::warning::pre-game check failed ({type(e).__name__}: {e})')
        return None


def lock_picks(j, now, live=None):
    """Beta picks lock at any run with both starting goalies named (ESPN Expected or Confirmed; goalies_confirmed
    records which; Dec 17 2026); a pick stands if a starter changes later, with a goalie_note: each market locks the
    first time its best side shows EV_MIN value or more, and never changes after that. Markets without value are
    checked again on later runs until puck drop (only unstarted games are in j). No pick is a fine outcome."""
    picks = pd.read_parquet(PICKS_FILE) if os.path.exists(PICKS_FILE) else pd.DataFrame()
    if len(picks) and 'away_goalie' in picks:
        # Dec 17 2026 (user): picks stand when a starter changes; ungraded picks of games still pre-game get a note
        # naming the new goalie (cleared if ESPN flips back to the goalie we locked with)
        if 'goalie_note' not in picks:
            picks['goalie_note'] = None
        picks['goalie_note'] = picks['goalie_note'].astype(object)
        cur_g = {gid: r for gid, r in j.iterrows() if live is None or gid in live}
        upd = False
        for ix, p in picks.iterrows():
            r = cur_g.get(p['game_id'])
            if r is None or p['result'] == p['result'] and p['result'] is not None or p['away_goalie'] is None:
                continue
            ch = [f"{p[f'{sd}_abbrev']} {r[f'{sd}_goalie']} {str(r[f'{sd}_goalie_status']).lower()} (locked with {p[f'{sd}_goalie']})"
                  for sd in ('away', 'home') if r[f'{sd}_goalie'] != p[f'{sd}_goalie']]
            note = 'Goalie change: ' + '; '.join(ch) if ch else None
            old = picks.at[ix, 'goalie_note']
            if note != (old if isinstance(old, str) else None):
                picks.at[ix, 'goalie_note'] = note
                upd = True
                print(f"   {p['away_abbrev']} @ {p['home_abbrev']} {p['label']}: {note or 'goalie change cleared'}")
        if upd:
            picks.to_parquet(PICKS_FILE, index=False)
    if len(picks):   # only the current model version's picks block a market (older versions are history)
        ver = picks['model_version'].fillna('v4.1') if 'model_version' in picks else pd.Series('v4.1', index=picks.index)
        cur = picks[ver == MODEL_VERSION]
        done = set(zip(cur['game_id'], cur['market']))
    else:
        done = set()
    new = []
    for gid, r in j.iterrows():
        # never lock a game that has gone live: its state is re-read from the NHL right before locking (dynamic; the
        # listed start time isn't puck drop, which usually comes 7-10 minutes later)
        if live is not None and gid not in live:
            continue
        confirmed = r['away_goalie_status'] == 'Confirmed' and r['home_goalie_status'] == 'Confirmed'
        if REQUIRE_CONFIRMED and not confirmed and not final_run(r['start_utc'], now):
            continue
        # Dec 11 2026 review: even at the last run, both starters must be named Confirmed or Expected AND matched to
        # our goalie ratings (an unmatched goalie silently rates as league average) -- otherwise no pick
        ok = lambda sd: r.get(f'{sd}_goalie_status') in ('Confirmed', 'Expected') and r.get(f'{sd}_goalie_id') == r.get(f'{sd}_goalie_id') \
            and r.get(f'{sd}_goalie_id') is not None  # noqa: E731
        if not (ok('away') and ok('home')):
            continue
        base = {'game_id': gid, 'game_date': r['game_date'], 'start_utc': r['start_utc'], 'away_abbrev': r['away_abbrev'],
                'home_abbrev': r['home_abbrev'], 'locked_utc': now.isoformat(timespec='seconds'),
                'away_goalie': r['away_goalie'], 'home_goalie': r['home_goalie'], 'goalies_confirmed': confirmed,
                'result': None, 'units_won': None, 'model_version': MODEL_VERSION}
        price = lambda v: v if v is not None and v == v else None  # noqa: E731  (no made-up -110: missing price = no pick)
        ml = [o for o in (('away', r['away_abbrev'], r['ml_away'], 1 - r['p_blend_home'], r['ev_bl_away']),
                          ('home', r['home_abbrev'], r['ml_home'], r['p_blend_home'], r['ev_bl_home']))
              if o[2] is not None and o[2] == o[2] and float(o[2]) >= ML_MAX_FAV]
        pl, reg = [], []
        if r.get('pl_home') == r.get('pl_home') and r.get('pl_home') is not None:
            pl = [('home', f"{r['home_abbrev']} {float(r['pl_home']):+.1f}", r['pl_odds_home'], r['p_pl_home'], r['ev_pl_home']),
                  ('away', f"{r['away_abbrev']} {-float(r['pl_home']):+.1f}", r['pl_odds_away'], 1 - r['p_pl_home'], r['ev_pl_away'])]
        fav = _favorite(r)
        if fav and r.get('reg_home') == r.get('reg_home') and r.get('reg_home') is not None:
            # regulation picks only on the moneyline favorite (a better price than laying a big moneyline)
            reg = [o for o in (('home', f"{r['home_abbrev']} Reg ML", r['reg_home'], r.get('p_reg_home_bl', r['p_reg_home']), r['ev_reg_home']),
                               ('away', f"{r['away_abbrev']} Reg ML", r['reg_away'], r.get('p_reg_away_bl', r['p_reg_away']), r['ev_reg_away'])) if o[0] == fav]
        tot = [('over', f'Over {r["total"]}', price(r['over_odds']), r['p_over'], r['ev_over']),
               ('under', f'Under {r["total"]}', price(r['under_odds']), r['p_under'], r['ev_under'])]
        # Dec 11 2026 (user): ONE side bet per game across moneyline / puck line / regulation (they're the same bet on
        # a team: LAK ML + LAK -1.5 + LAK Reg all locked together). The best Kelly score wins; once any of the
        # three is locked for the game, the others stay off. Totals are a separate bet.
        best = {}
        for market, opts in (('ml', ml), ('total', tot), ('pl', pl), ('reg', reg)):
            opts = [o for o in opts if o[4] == o[4] and o[2] is not None and o[2] == o[2]]
            if opts:
                o = max(opts, key=lambda o: o[4])
                if o[4] >= {'pl': EV_MIN_PL, 'ml': EV_MIN_ML, 'total': EV_MIN_TOT}.get(market, EV_MIN):
                    best[market] = o
        side_done = any((gid, m) in done for m in SIDE_MARKETS)
        sides = [m for m in SIDE_MARKETS if m in best]
        # pick by Kelly score = value / net payout (user, Dec 11 2026): weighs value AND how likely it is, so a long shot
        # needs much more value to beat a likely moneyline (LAK: ML 7.9 vs -1.5 4.8 vs Reg 4.6 -> ML)
        kelly = lambda m: best[m][4] / ((float(best[m][2]) / 100) if float(best[m][2]) > 0 else (100 / -float(best[m][2])))  # noqa: E731
        keep = [] if side_done or not sides else [max(sides, key=kelly)]
        for market in [m for m in ('ml', 'total', 'pl', 'reg') if m in best and (m == 'total' or m in keep)]:
            if (gid, market) in done:
                continue
            side, label, pr, prob, value = best[market]
            bar = {'pl': EV_MIN_PL, 'ml': EV_MIN_ML, 'total': EV_MIN_TOT}.get(market, EV_MIN)
            if value >= bar:
                til = good_til(float(prob), bar) if market in ('ml', 'pl', 'reg') else None
                if market == 'ml' and til is not None and til < ML_MAX_FAV:
                    til = ML_MAX_FAV
                line = r['total'] if market == 'total' else (float(r['pl_home']) * (1 if side == 'home' else -1) if market == 'pl' else None)
                new.append({**base, 'market': market, 'side': side,
                            'label': f'{label} ML {int(pr):+d}' if market == 'ml' else f'{label} {int(pr):+d}',
                            'price': float(pr), 'line': line, 'prob': float(prob), 'ev': float(value), 'units': UNITS,
                            'good_til': til})
    if new:
        picks = pd.concat([picks, pd.DataFrame(new)], ignore_index=True)
        picks.to_parquet(PICKS_FILE, index=False)
    print(f'Beta picks locked this run: {len(new)}')
    for x in new:
        print(f"   {x['away_abbrev']} @ {x['home_abbrev']}: {x['label']} (value {x['ev']:+.1%})")


def grade_picks():
    """Grade locked picks whose games are final in games.parquet (moneyline includes OT / shootout; totals use the
    final score, as books settle them; a total landing on the line is a push)."""
    if not os.path.exists(PICKS_FILE):
        return
    picks = pd.read_parquet(PICKS_FILE)
    g = pd.read_parquet(os.path.join(R.ROOT, 'games.parquet'), columns=['game_id', 'home_score', 'away_score', 'last_period_type']).set_index('game_id')
    todo = picks['result'].isna() & (picks['market'] != 'none') & picks['game_id'].isin(g.index)
    if not todo.any():
        return
    for i in picks.index[todo]:
        p = picks.loc[i]
        hs, as_ = g.loc[p['game_id'], 'home_score'], g.loc[p['game_id'], 'away_score']
        if p['market'] == 'ml':
            won = (hs > as_) if p['side'] == 'home' else (as_ > hs)
            res = 'W' if won else 'L'
        elif p['market'] == 'reg':       # regulation moneyline: overtime / shootout = loss
            won = g.loc[p['game_id'], 'last_period_type'] == 'REG' and ((hs > as_) if p['side'] == 'home' else (as_ > hs))
            res = 'W' if won else 'L'
        elif p['market'] == 'pl':        # puck line: final score incl. OT / shootout, as books settle it
            mg = (hs - as_) if p['side'] == 'home' else (as_ - hs)
            res = 'W' if mg + p['line'] > 0 else 'L'
        else:
            tot = hs + as_
            res = 'P' if tot == p['line'] else ('W' if (tot > p['line']) == (p['side'] == 'over') else 'L')
        price = p['price']
        win = 100 / -price if price < 0 else price / 100
        picks.loc[i, 'result'] = res
        picks.loc[i, 'units_won'] = p['units'] * (win if res == 'W' else -1.0 if res == 'L' else 0.0)
    picks.to_parquet(PICKS_FILE, index=False)
    print(f'Graded {int(todo.sum())} beta picks')


def _full_update_needed(today):
    import json
    try:
        return json.load(open(UPDATED)).get('date') != today
    except Exception:
        return True


def predict(day=None, update=None, save=False):
    import json
    now = datetime.now(timezone.utc)
    today_et = now.astimezone(ET).date().isoformat()
    day = day or today_et
    if update is None:
        update = _full_update_needed(today_et)
    print(f'NHL run {now.astimezone(ET):%Y-%m-%d %H:%M} ET: {"full update" if update else "light run (goalies, prices, injuries)"}')
    if update:
        update_data()
        if save:
            json.dump({'date': today_et, 'utc': now.isoformat(timespec='seconds')}, open(UPDATED, 'w'))
    if save:
        try:
            NE.snapshot()                                     # daily EDGE team stats for a later test (never blocks predictions)
        except Exception as e:
            print(f'::warning::EDGE snapshot failed: {type(e).__name__}: {e}')
        grade_picks()
        try:
            NPR.grade()                                       # shots-on-goal props (never blocks predictions)
        except Exception as e:
            print(f'::warning::props grading failed: {type(e).__name__}: {e}')
    up = upcoming(day)
    if up.empty:
        print(f'No unplayed games on {day}')
        return None
    R.UPCOMING = up[['game_id', 'season', 'game_type', 'game_date', 'home_id', 'away_id']]
    d = R.frame(R.HALFLIFE)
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
    if save:
        try:
            LU.log_injuries(inj, now)                         # for a later returning-players test (never blocks predictions)
        except Exception as e:
            print(f'::warning::injury log failed: {type(e).__name__}: {e}')
    lf = LU.upcoming_features(up, out_ids)
    rows = LU.attach(rows, lf)
    removed = lf.groupby('team_id')['n_dressed'].first()
    model, ou, so_per_tie, wcal = fit_models(d)
    if save and (update or not os.path.exists(NPW.POWER)):    # power ratings page: once a day (NHLPower)
        try:
            NPW.build(model, out_ids)
        except Exception as e:                                # never blocks predictions
            print(f'::warning::power ratings failed: {type(e).__name__}: {e}')
    rows['lam'] = model.predict(rows[R.MODEL])
    h, a = rows[rows['home'] == 1].set_index('game_id'), rows[rows['home'] == 0].set_index('game_id')
    j = up.set_index('game_id').join(h[['lam', 'b2b']]).join(a[['lam', 'b2b']], rsuffix='_a')
    j = j.join(h[['rel_v_prod']]).join(a[['rel_v_prod']], rsuffix='_a')
    j = j.dropna(subset=['lam', 'lam_a'])
    j['p_home_raw'], tie = _probs(j['lam'], j['lam_a'])
    j['p_home'] = calibrate_win(j['p_home_raw'], wcal)        # win calibration (moneyline); see fit_models
    j['exp_total'] = j['lam'] + j['lam_a'] + tie * so_per_tie
    gs = st.set_index('team')
    for side, col in (('home', 'home_abbrev'), ('away', 'away_abbrev')):
        j[f'{side}_goalie'] = j[col].map(gs['goalie'])
        j[f'{side}_goalie_status'] = j[col].map(gs['status'])
        j[f'{side}_goalie_rating'] = j[col].map(gs['rating'])
        j[f'{side}_goalie_id'] = j[col].map(gs['goalie_id'])        # None = ESPN's goalie not matched to ours (rating 0)
    lines = espn_lines(day)
    for c in ('ml_home', 'ml_away', 'total', 'over_odds', 'under_odds', 'book'):
        j[c] = [lines.get((hh, aa), {}).get(c) for hh, aa in zip(j['home_abbrev'], j['away_abbrev'])]
    j['mkt_home'] = [_novig(mh, ma) for mh, ma in zip(j['ml_home'], j['ml_away'])]
    gap = j['exp_total'] - pd.to_numeric(j['total'], errors='coerce')
    j['chaos'] = _chaos(rows)['chaos'].reindex(j.index).fillna(0.0)
    j['p_over'] = 1 / (1 + np.exp(-(ou[0] + ou[1] * gap + ou[2] * j['chaos'])))          # NaN when there's no line
    j['p_under'] = 1 - j['p_over']
    # puck line and regulation (NHLRegulation empty-net model)
    try:
        scale, T = NR.en_model()
        pr = NR.probs(j['lam'], j['lam_a'], scale, T)
        for c in pr.columns:
            j[c] = pr[c].values
    except Exception as ex:
        print(f'::warning::puck line / regulation chances unavailable ({type(ex).__name__}: {ex})')
        for c in ('p_reg_home', 'p_reg_draw', 'p_reg_away', 'p_h2', 'p_a2'):
            j[c] = np.nan
    for c in ('pl_home', 'pl_odds_home', 'pl_odds_away'):
        j[c] = pd.to_numeric(pd.Series([lines.get((hh, aa), {}).get(c) for hh, aa in zip(j['home_abbrev'], j['away_abbrev'])],
                                       index=j.index), errors='coerce')
    j['p_pl_home_raw'] = np.where(j['pl_home'] < 0, j['p_h2'], np.where(j['pl_home'] > 0, 1 - j['p_a2'], np.nan))
    # Dec 11 2026 (user chose): puck line uses the same 50/50 market blend as the moneyline (our chance x DraftKings
    # no-vig puck line chance). Raw fired on 18-39% of games at 6%+, -1.3% ROI over 3 seasons; blended 1-6% of games,
    # +3.4%, and log loss better than raw every season. Decides PL picks / site value only; the model never sees prices.
    j['mkt_pl_home'] = [_novig(h, a) for h, a in zip(j['pl_odds_home'], j['pl_odds_away'])]
    j['p_pl_home'] = BLEND_W * j['p_pl_home_raw'] + (1 - BLEND_W) * pd.to_numeric(j['mkt_pl_home'], errors='coerce')
    j['ev_pl_home'] = [ev(p, m) for p, m in zip(j['p_pl_home'], j['pl_odds_home'])]
    j['ev_pl_away'] = [ev(1 - p, m) for p, m in zip(j['p_pl_home'], j['pl_odds_away'])]
    if save:
        NR.pull_reg_odds(j, now)
    ro = NR.load_reg_odds()
    for c in ('reg_book', 'reg_home', 'reg_draw', 'reg_away'):
        j[c] = j.index.map(ro[c]) if c in ro and len(ro) else np.nan
    for c in ('reg_home', 'reg_draw', 'reg_away'):
        j[c] = pd.to_numeric(j[c], errors='coerce')
    # Dec 11 2026 (user): regulation on the same 50/50 market blend as ML / puck line (our 3-way chance x DraftKings'
    # no-vig 3-way), so the one-bet-per-game rule compares like with like. p_reg_* stay our own (site's 60-min line).
    def _nv3(h, d, a):
        if not all(x == x and x is not None for x in (h, d, a)):
            return (np.nan, np.nan)
        i = [(-m / (-m + 100) if m < 0 else 100 / (m + 100)) for m in (float(h), float(d), float(a))]
        return (i[0] / sum(i), i[2] / sum(i))
    mk3 = [_nv3(h, d, a) for h, d, a in zip(j['reg_home'], j['reg_draw'], j['reg_away'])]
    j['p_reg_home_bl'] = BLEND_W * j['p_reg_home'] + (1 - BLEND_W) * pd.Series([x[0] for x in mk3], index=j.index)
    j['p_reg_away_bl'] = BLEND_W * j['p_reg_away'] + (1 - BLEND_W) * pd.Series([x[1] for x in mk3], index=j.index)
    j['ev_reg_home'] = [ev(p, m) for p, m in zip(j['p_reg_home_bl'], j['reg_home'])]
    j['ev_reg_away'] = [ev(p, m) for p, m in zip(j['p_reg_away_bl'], j['reg_away'])]
    j['model_ml_home'] = j['p_home'].map(american)
    j['model_ml_away'] = (1 - j['p_home']).map(american)
    j['ev_home'] = [ev(p, m) for p, m in zip(j['p_home'], j['ml_home'])]
    j['ev_away'] = [ev(1 - p, m) for p, m in zip(j['p_home'], j['ml_away'])]
    # market blend: decides moneyline picks (see BLEND_W); our own number stays in p_home / ev_home / ev_away
    j['p_blend_home'] = np.where(j['mkt_home'].notna(), BLEND_W * j['p_home'] + (1 - BLEND_W) * j['mkt_home'], j['p_home'])
    j['ev_bl_home'] = [ev(p, m) for p, m in zip(j['p_blend_home'], j['ml_home'])]
    j['ev_bl_away'] = [ev(1 - p, m) for p, m in zip(j['p_blend_home'], j['ml_away'])]
    # before the real regulation price: "Watching" the favorite's regulation line when the model already likes that
    # favorite on the moneyline (any price; the -140 cap doesn't apply here). No estimated value is shown.
    def _watch(r):
        fav = _favorite(r)
        if not fav or r['reg_home'] == r['reg_home']:
            return None
        return fav if (r['ev_home'] if fav == 'home' else r['ev_away']) > 0 else None
    j['reg_watch'] = [_watch(r) for _, r in j.iterrows()]
    # totals value (Dec 11 2026 review): a missing price is no value (was a made-up -110); on a whole-number line a
    # push refunds the stake, so the over / under chances (fit without pushes) are scaled by 1 - P(exact total)
    from scipy.stats import poisson
    ln = pd.to_numeric(j['total'], errors='coerce')
    j['p_push'] = np.where((ln % 1 == 0), poisson.pmf(ln.fillna(0), j['exp_total']), 0.0)
    def _ev_tot(p, m, pp):
        if m is None or m != m or p != p:
            return np.nan
        b = float(m) / 100 if float(m) > 0 else 100 / -float(m)
        return p * (1 - pp) * b - (1 - p) * (1 - pp)
    j['ev_over'] = [_ev_tot(p, m, pp) for p, m, pp in zip(j['p_over'], j['over_odds'], j['p_push'])]
    j['ev_under'] = [_ev_tot(p, m, pp) for p, m, pp in zip(j['p_under'], j['under_odds'], j['p_push'])]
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
        save_predictions(j, now)
        live = pregame_ids(day)                           # games still pre-game right now (re-checked at lock time)
        lock_picks(j, now, live)
        try:
            lam = pd.concat([OOS_LAM[~OOS_LAM.index.isin(j.index)], j[['lam', 'lam_a']]])
            NPR.run(day, up, out_ids, now, lam, pregame_ids(day))               # shots + points props: lines, projections, beta plays
        except Exception as e:                                # never blocks predictions
            print(f'::warning::props failed: {type(e).__name__}: {e}')
    return j


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    upd = True if '--full' in sys.argv else False if ('--light' in sys.argv or '--no-update' in sys.argv) else None
    predict(args[0] if args else None, update=upd, save='--save' in sys.argv)
