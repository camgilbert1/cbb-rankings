"""
Shots-on-goal player props (beta, started Dec 10 2026): our projection vs DraftKings' lines.

    python nhl/NHLProps.py [YYYY-MM-DD]     print tonight's projections vs lines (no files written)

Called from NHLPredict.py --save on every run (after the game predictions; a failure here never blocks them):
    run()    projections for tonight's skaters + DraftKings shots-on-goal over/unders from ESPN's odds feed (free,
             no Odds API credits) -> props.parquet (tonight, for the site), props_log.parquet (every line, latest
             prices until puck drop, graded later) and props_picks.parquet (beta plays)
    grade()  fills results from box scores once games are final (a player who doesn't dress = void)

Model (backtested on 2025-26 and 2026-27 with monthly refits; calibrated within ~1 point on over 1.5 / 2.5):
    expected shots = expected minutes x shot rate, Poisson regression on
      the player's decayed shots/60 and attempts/60 (half-life 40 games, shrunk toward his position average),
      season-to-date shot and attempt rates, the opponent's shots allowed, his team's shot rate, power-play minutes
      x how often the opponent is shorthanded, home, playoffs, back-to-backs (both teams), last game's minutes
    expected minutes = its own regression (recent minutes, last game, teammates at his position missing, PP time)
    over/under chances from a negative binomial (a Poisson with slightly fatter tails, fitted on the same data)
Tested and dropped: arena scorer bias, opponent attempts allowed, game script, defensemen x opponent.

Beta plays (Dec 11 2026): the side with 5%+ value at DraftKings' price on a 50/50 blend of our chance and DraftKings'
no-vig chance locks at any run until the game starts (first lock per
player per game stands). Lineups: each team's last lineup minus ESPN's Out / IR list, plus anyone DraftKings posts a
line for who isn't listed out.
"""

import os
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
from scipy import optimize, special, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import NHLLines as NL  # noqa: E402

ROOT = os.path.join(os.environ.get('LOCALAPPDATA', '.'), 'HoopPenguin', 'nhl_parsed')
PROPS = os.path.join(ROOT, 'props.parquet')
PROPS_LOG = os.path.join(ROOT, 'props_log.parquet')
PROPS_PICKS = os.path.join(ROOT, 'props_picks.parquet')
ATHLETES = os.path.join(ROOT, 'espn_athletes.parquet')      # ESPN athlete id -> name cache (saves ~150 calls a run)
UA = {'User-Agent': 'hobby-nhl-model/0.1'}
PROPBETS = 'https://sports.core.api.espn.com/v2/sports/hockey/leagues/nhl/events/{e}/competitions/{e}/odds/100/propBets'
PROPS_VERSION = 'sog2'      # stamped on every play; the site's props record covers this version only
                            # (sog2 Dec 11 2026: blend rule below; sog1 = 60%+ / value rules, Dec 10)
PTS_VERSION = 'pts2'        # points props: own version and record (pts1 Dec 11 2026; pts2 Dec 12: team goals vs fixed 3.0)
BLEND_W = 0.5               # Dec 11 2026 (user, after Sushi Bet showed 2 plays to our 15-40): a play locks when its value
EV_MIN_BLEND = 0.05         # at DraftKings' price on P = 50% ours + 50% DraftKings no-vig is 5%+ (as ML / puck line).
                            # Every price-based rule leans under: DraftKings prices overs high (its shots lines ran ~4%
                            # above actual shots while ours matched). Milestone ladders (alt overs) are the next step.
SV_VERSION = 'sv1'          # goalie saves props (Dec 11 2026): own version and record
VERSION = {'sog': PROPS_VERSION, 'pts': PTS_VERSION, 'sv': SV_VERSION}
# ESPN propBets type names: (over/under market, milestone ladder used to tell the over price from the under)
MARKETS = {'sog': ('Total Shots on Goal', 'Shots on Goal Milestones'), 'pts': ('Total Points', 'Points Milestones'),
           'sv': ('Total Saves', 'Goalkeeper Saves Milestones')}
EV_MIN = 0.06               # kept for display / history; no longer gates picks
PROB_MIN = 0.60             # Dec 10 2026 (user): props pick on the projection, not the price: our side 60%+
                            # backtest (prop-line players, 2 seasons): said 60-65% -> hit 63.0%, 65-70% -> 66.2%
LOCK_HOURS = None           # None = plays lock at any run (user, Dec 11 2026 evening: value can show up any time of day;
                            # the 4h-before-first-puck-drop window from that morning is off). A number turns it back on.
H, K, HT = 40, 150, 10     # player decay (games), shrinkage (minutes), minutes decay (games)
FE = ['l_r', 'l_opp', 'l_tm', 'home', 'po', 'l_a', 'e_pp', 'pp_x_pen', 'b2b', 'opp_b2b', 'l_toichg', 'l_miss', 'l_ssn', 'l_ssn_a']
FP = ['l_off', 'l_rp', 'l_ix', 'l_xf', 'l_ssn_p', 'l_lam', 'e_pp', 'pp_x_pen', 'pp_q', 'home', 'b2b', 'opp_b2b', 'l_toichg', 'l_miss']
TF = ['l_e10', 'l_e40', 'l_last', 'l_miss', 'e_pp', 'D', 'b2b', 'po', 'few_games']


def plain(x):
    return unicodedata.normalize('NFKD', x or '').encode('ascii', 'ignore').decode().lower().replace('.', '').strip()


# ---------------------------------------------------------------- features + model

def _dsum(df, key, cols, half):
    """Decayed sums of each key's earlier rows (current row excluded) + the decayed count."""
    lam = 0.5 ** (1 / half)
    out = {c: np.zeros(len(df)) for c in cols + ['_n']}
    X = df[cols].values.astype(float)
    for _, idx in df.groupby(key).indices.items():
        acc = np.zeros(len(cols) + 1)
        for i in idx:
            for k, c in enumerate(cols):
                out[c][i] = acc[k]
            out['_n'][i] = acc[-1]
            acc *= lam
            acc[:-1] += X[i]
            acc[-1] += 1
    return pd.DataFrame(out, index=df.index)


def _history():
    g = pd.read_parquet(os.path.join(ROOT, 'games.parquet'))
    g = g[g['game_type'].isin([2, 3])]
    s = pd.read_parquet(os.path.join(ROOT, 'skaters.parquet'))
    s = s.merge(g[['game_id', 'season', 'game_type', 'game_date', 'start_utc', 'home_id', 'away_id']], on='game_id')
    sh = pd.read_parquet(os.path.join(ROOT, 'shots.parquet'), columns=['game_id', 'shooter_id', 'period_type'])
    att = sh[sh['period_type'] != 'SO'].groupby(['game_id', 'shooter_id']).size().rename('att').reset_index()
    s = s.merge(att.rename(columns={'shooter_id': 'player_id'}), on=['game_id', 'player_id'], how='left').fillna({'att': 0})
    oi = pd.read_parquet(os.path.join(ROOT, 'onice.parquet'), columns=['game_id', 'player_id', 'toi_pp', 'tm_toi_pk', 'toi5', 'xgf5', 'xgf_pp'])
    s = s.merge(oi, on=['game_id', 'player_id'], how='left')
    oc = ['toi_pp', 'tm_toi_pk', 'toi5', 'xgf5', 'xgf_pp']
    s[oc] = s[oc].fillna(0)
    return s


def _tonight(s, up, out_players, extra):
    """Each team's last lineup minus players listed out, plus extra (team_id, player_id) pairs DraftKings has lines for."""
    rows = []
    last_row = s.sort_values('start_utc').groupby('player_id').tail(1).set_index('player_id')
    for _, g in up.iterrows():
        for team in (g['home_id'], g['away_id']):
            last = s[s['team_id'] == team]['game_id'].max()
            ids = set(s[(s['team_id'] == team) & (s['game_id'] == last)]['player_id'])
            ids |= {p for t, p in extra if t == team}
            for p in ids - set(out_players):
                r = last_row.loc[p]
                rows.append({'game_id': g['game_id'], 'team_id': team, 'player_id': p, 'name': r['name'], 'pos': r['pos'],
                             'season': g['season'], 'game_type': g['game_type'], 'game_date': g['game_date'],
                             'start_utc': g['start_utc'], 'home_id': g['home_id'], 'away_id': g['away_id']})
    return pd.DataFrame(rows)


def _features(s, lam=None):
    """lam: game_id -> lam (home) / lam_a (away), our game model's expected goals (out of sample for past games);
    needed for the points model (teams we expect to score more give their players more points)."""
    s = s.copy()
    s['home'] = (s['team_id'] == s['home_id']).astype(int)
    s['opp'] = np.where(s['home'] == 1, s['away_id'], s['home_id'])
    for c in ('sog', 'att', 'toi_pp', 'tm_toi_pk', 'goals', 'assists', 'ixg', 'toi5', 'xgf5', 'xgf_pp'):
        s[c] = s[c].fillna(0)
    s = s.sort_values(['start_utc', 'game_id']).reset_index(drop=True)
    s['toi0'] = s['toi'].fillna(0)
    hist = s[s['toi'].notna()]
    d = _dsum(s, 'player_id', ['sog', 'toi0', 'att', 'toi_pp'], H)
    t = _dsum(s, 'player_id', ['toi0', 'toi_pp'], HT)
    for c, col in (('r_sog', 'sog'), ('r_att', 'att')):
        pr = hist.groupby('pos')[col].sum() / hist.groupby('pos')['toi'].sum()
        s[c] = (d[col] + s['pos'].map(pr) * K) / (d['toi0'] + K) * 60
    pos_toi = hist.groupby('pos')['toi'].mean()
    n3 = np.maximum(t['_n'], 3)
    s['e_toi'] = (t['toi0'] + s['pos'].map(pos_toi) * (n3 - t['_n'])) / n3
    s['e_pp'] = t['toi_pp'] / n3
    s['last_toi'] = s.groupby('player_id')['toi'].shift().fillna(s['pos'].map(pos_toi))
    d40 = _dsum(s, 'player_id', ['toi0'], 40)
    s['e_toi40'] = np.where(d40['_n'] > 0, d40['toi0'] / np.maximum(d40['_n'], 1e-9), s['pos'].map(pos_toi))
    s['few_games'] = (t['_n'] < 5).astype(int)
    for c in ('sog', 'toi0', 'att'):      # season to date, before this game
        s['c_' + c] = s.groupby(['player_id', 'season'])[c].cumsum() - s[c]
    s['l_ssn'] = np.log(((s['c_sog'] + s['r_sog'] / 60 * 60) / (s['c_toi0'] + 60) * 60) / s['r_sog'])
    s['l_ssn_a'] = np.log(((s['c_att'] + s['r_att'] / 60 * 60) / (s['c_toi0'] + 60) * 60) / s['r_att'])

    tg = s.groupby(['game_id', 'team_id', 'opp', 'start_utc', 'game_date'], as_index=False).agg(
        sog=('sog', 'sum'), pk=('tm_toi_pk', 'max'))
    tg = tg.merge(tg[['game_id', 'team_id', 'sog']].rename(columns={'team_id': 'opp', 'sog': 'sa'}), on=['game_id', 'opp'])
    tg = tg.sort_values(['start_utc', 'game_id']).reset_index(drop=True)
    done = tg['game_id'].isin(hist['game_id'])
    lg = tg['sog'].where(done).shift().rolling(1000, min_periods=200).mean().ffill().bfill()   # rolling league average
    lgp = tg['pk'].where(done).shift().rolling(1000, min_periods=200).mean().ffill().bfill()
    f = _dsum(tg, 'team_id', ['sog', 'sa', 'pk'], 20)
    tg['tm_sf'] = (f['sog'] + lg * 5) / (f['_n'] + 5) / lg
    tg['own_sa'] = (f['sa'] + lg * 5) / (f['_n'] + 5) / lg
    tg['own_pen'] = (f['pk'] + lgp * 5) / (f['_n'] + 5) / lgp
    tg['b2b'] = (tg.groupby('team_id')['game_date'].transform(lambda x: pd.to_datetime(x).diff().dt.days) == 1).astype(int)
    oc = tg[['game_id', 'team_id', 'own_sa', 'own_pen', 'b2b']].rename(
        columns={'team_id': 'opp', 'own_sa': 'opp_sa', 'own_pen': 'opp_pen', 'b2b': 'opp_b2b'})
    s = s.merge(tg[['game_id', 'team_id', 'tm_sf', 'b2b']], on=['game_id', 'team_id']).merge(oc, on=['game_id', 'opp'])

    # teammates missing vs the team's previous game, same position (their minutes, per skater dressed at it)
    tgo = s[['game_id', 'team_id', 'start_utc']].drop_duplicates().sort_values(['start_utc', 'game_id'])
    tgo['next_gid'] = tgo.groupby('team_id')['game_id'].shift(-1)
    prev = s[['game_id', 'team_id', 'player_id', 'pos', 'toi0']].merge(tgo[['game_id', 'team_id', 'next_gid']], on=['game_id', 'team_id'])
    prev = prev.dropna(subset=['next_gid']).assign(next_gid=lambda x: x['next_gid'].astype('int64'))
    prev = prev.merge(s[['game_id', 'player_id']].assign(here=1).rename(columns={'game_id': 'next_gid'}),
                      on=['next_gid', 'player_id'], how='left')
    miss = (prev[prev['here'].isna()].groupby(['next_gid', 'team_id', 'pos'])['toi0'].sum().rename('miss_toi')
            .reset_index().rename(columns={'next_gid': 'game_id'}))
    s = s.merge(miss, on=['game_id', 'team_id', 'pos'], how='left').fillna({'miss_toi': 0})
    s['n_pos'] = s.groupby(['game_id', 'team_id', 'pos'])['player_id'].transform('size')

    s['l_r'], s['l_a'] = np.log(s['r_sog']), np.log(s['r_att'])
    s['l_opp'], s['l_tm'] = np.log(s['opp_sa']), np.log(s['tm_sf'])
    s['po'] = (s['game_type'] == 3).astype(int)
    s['pp_x_pen'] = s['e_pp'] * np.log(s['opp_pen'])
    s['l_toichg'] = np.log(s['last_toi'].clip(3) / s['e_toi'])
    s['D'] = (s['pos'] == 'D').astype(int)
    s['l_e10'], s['l_e40'], s['l_last'] = np.log(s['e_toi']), np.log(s['e_toi40']), np.log(s['last_toi'].clip(3))
    s['l_miss'] = np.log1p(s['miss_toi'] / s['n_pos'] / s['e_toi'])

    # points (Dec 11 2026): decayed points / individual xG / on-ice 5v5 xGF rates (shrunk to the position average),
    # season-to-date points, on-ice power-play xGF, and our game model's expected goals for his team tonight
    s['pts'] = s['goals'] + s['assists']
    d = _dsum(s, 'player_id', ['pts', 'ixg', 'toi0', 'xgf5', 'toi5', 'xgf_pp', 'toi_pp'], H)
    hist = s[s['toi'].notna()]
    for c, num, den in (('r_pts', 'pts', 'toi0'), ('r_ixg', 'ixg', 'toi0'), ('r_xgf5', 'xgf5', 'toi5')):
        pr = hist.groupby('pos')[num].sum() / hist.groupby('pos')[den].sum()
        s[c] = (d[num] + s['pos'].map(pr) * K) / (d[den] + K) * 60
    s['c_pts'] = s.groupby(['player_id', 'season'])['pts'].cumsum() - s['pts']
    s['l_ssn_p'] = np.log(((s['c_pts'] + s['r_pts']) / (s['c_toi0'] + 60) * 60) / s['r_pts'])
    s['r_ppx'] = (d['xgf_pp'] + 0.1 * 20) / (d['toi_pp'] + 20) * 60
    s['l_rp'], s['l_ix'], s['l_xf'] = np.log(s['r_pts']), np.log(s['r_ixg']), np.log(s['r_xgf5'])
    s['pp_q'] = s['e_pp'] * np.log(s['r_ppx'] / s['r_ppx'].median())
    if lam is not None:
        s = s.merge(lam[['lam', 'lam_a']], left_on='game_id', right_index=True, how='left')
        s['tm_lam'] = np.where(s['home'] == 1, s['lam'], s['lam_a'])
        # pts2 (Dec 12 2026): vs a fixed 3.0 goals, not the season mean, so league-wide scoring changes reach the
        # projections. The season-mean version ran 2.9% low out of sample (4.8% this season, scoring up); this one
        # 0.1% high, log loss better both seasons on over 0.5 and 1.5 (walk-forward, monthly refits, Oct 2025 - Dec 2026)
        s['l_lam'] = np.log(s['tm_lam'] / 3.0)
        s = s.drop(columns=['lam', 'lam_a'])
    else:
        s['l_lam'] = np.nan
    return s


def nb_ll(y, mu, a):
    r = 1 / a
    return (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
            + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))


def p_over(mu, line, a):
    r = 1 / a
    return 1 - stats.nbinom.cdf(np.floor(line), r, r / (r + mu))


# ---------------------------------------------------------------- goalie saves (Dec 11 2026)
# expected saves = Poisson regression on: league shots level, own team's shots allowed and the opponent's shots for
# (decayed, shrunk), our game model's expected goals both ways, the goalie's decayed save % (shrunk, 1500 shots),
# home, back-to-backs. Chances over a line come from the training residuals (empirical): pulled starters give saves
# a long low tail that a negative binomial gets wrong (it was ~4 points too low on overs). Walk-forward 3 seasons:
# calibrated (said 57.5% -> 57.1%, 62.5% -> 61.7%), log loss 0.689 vs coin flip 0.693 (saves are hard to call).
SV_FE = ['l_lg', 'l_sa', 'l_osf', 'l_ol', 'l_wl', 'l_sv', 'home', 'b2b', 'o_b2b']
KSV = 1500
SV_RES = None      # training residuals (saves - mu) / sqrt(mu), set by saves_predict


def saves_predict(tonight, lam):
    """tonight: rows game_id, team_id, goalie_id, home_id, away_id, season, start_utc, game_date (the goalie DraftKings
    has a saves line for). lam: game_id -> lam / lam_a (out of sample for past games). Returns tonight with exp_sv."""
    global SV_RES
    g = pd.read_parquet(os.path.join(ROOT, 'games.parquet'))
    g = g[g['game_type'].isin([2, 3])]
    gl = pd.read_parquet(os.path.join(ROOT, 'goalies.parquet'))
    gl = gl.merge(g[['game_id', 'season', 'start_utc', 'game_date', 'home_id', 'away_id']], on='game_id')
    gl = gl[~gl['game_id'].isin(tonight['game_id'])]
    tm = gl.groupby(['game_id', 'team_id'], as_index=False).agg(sa=('shots_against', 'sum'))
    tn = tonight[['game_id', 'team_id']].drop_duplicates()
    games = pd.concat([g[['game_id', 'start_utc', 'game_date', 'season', 'home_id', 'away_id']],
                       tonight[['game_id', 'start_utc', 'game_date', 'season', 'home_id', 'away_id']]]).drop_duplicates('game_id')
    both = pd.concat([tm, *[tonight[['game_id', 'home_id']].rename(columns={'home_id': 'team_id'}),
                            tonight[['game_id', 'away_id']].rename(columns={'away_id': 'team_id'})]]).drop_duplicates(['game_id', 'team_id'])
    tm = both.merge(games, on='game_id')
    tm['opp'] = np.where(tm['team_id'] == tm['home_id'], tm['away_id'], tm['home_id'])
    tm = tm.merge(tm[['game_id', 'team_id', 'sa']].rename(columns={'team_id': 'opp', 'sa': 'sf'}), on=['game_id', 'opp'])
    tm = tm.sort_values(['start_utc', 'game_id']).reset_index(drop=True)
    lg = tm['sa'].shift().rolling(1000, min_periods=200).mean().ffill().bfill()
    f = _dsum(tm.fillna({'sa': 0, 'sf': 0}), 'team_id', ['sa', 'sf'], 20)
    tm['r_sa'] = (f['sa'] + lg * 5) / (f['_n'] + 5) / lg
    tm['r_sf'] = (f['sf'] + lg * 5) / (f['_n'] + 5) / lg
    tm['lg'] = lg
    tm['b2b'] = (tm.groupby('team_id')['game_date'].transform(lambda x: pd.to_datetime(x).diff().dt.days) == 1).astype(int)
    tm = tm.merge(tm[['game_id', 'team_id', 'r_sf', 'b2b']].rename(columns={'team_id': 'opp', 'r_sf': 'o_sf', 'b2b': 'o_b2b'}),
                  on=['game_id', 'opp'])
    st = gl[gl['starter'] == True][['game_id', 'team_id', 'goalie_id', 'saves', 'shots_against', 'start_utc', 'season']]  # noqa: E712
    st = pd.concat([st, tonight[['game_id', 'team_id', 'goalie_id', 'start_utc', 'season']]], ignore_index=True)
    st = st.sort_values(['start_utc', 'game_id']).reset_index(drop=True)
    lsv = (st['saves'].shift().rolling(3000, min_periods=500).sum() / st['shots_against'].shift().rolling(3000, min_periods=500).sum()).ffill().bfill()
    d = _dsum(st.fillna({'saves': 0, 'shots_against': 0}), 'goalie_id', ['saves', 'shots_against'], 60)
    sv = (d['saves'] + lsv * KSV) / (d['shots_against'] + KSV)
    st['l_sv'] = np.log(sv / (1 - sv)) - np.log(lsv / (1 - lsv))
    st = st.merge(tm[['game_id', 'team_id', 'home_id', 'r_sa', 'o_sf', 'lg', 'b2b', 'o_b2b']], on=['game_id', 'team_id'])
    st = st.merge(lam[['lam', 'lam_a']], left_on='game_id', right_index=True, how='inner')
    st['home'] = (st['team_id'] == st['home_id']).astype(int)
    own, opp = np.where(st['home'] == 1, st['lam'], st['lam_a']), np.where(st['home'] == 1, st['lam_a'], st['lam'])
    st['l_ol'] = np.log(opp / pd.Series(opp).groupby(st['season'].values).transform('mean').values)
    st['l_wl'] = np.log(own / pd.Series(own).groupby(st['season'].values).transform('mean').values)
    st['l_sa'], st['l_osf'], st['l_lg'] = np.log(st['r_sa']), np.log(st['o_sf']), np.log(st['lg'] / 30)
    tr, new = st[st['saves'].notna()], st[st['saves'].isna()]
    X = np.column_stack([np.ones(len(tr))] + [tr[c].values for c in SV_FE])
    y = tr['saves'].values.astype(float)
    b = _poisson(X, y, np.zeros(len(y)))
    mu = np.exp(X @ b)
    SV_RES = (y - mu) / np.sqrt(mu)
    new = new.assign(exp_sv=np.exp(np.column_stack([np.ones(len(new))] + [new[c].values for c in SV_FE]) @ b))
    return tonight.merge(new[['game_id', 'goalie_id', 'exp_sv']], on=['game_id', 'goalie_id'], how='left')


def p_over_sv(mu, line):
    """P(saves > line) from the training residuals."""
    return float((mu + SV_RES * np.sqrt(mu) > line).mean()) if SV_RES is not None and mu == mu else np.nan


def _fit_mean(p, line, a):
    """Mean whose chance of going over `line` is p (negative binomial with spread a); NaN if it can't be found."""
    try:
        return optimize.brentq(lambda mu: p_over(mu, line, max(a, 1e-4)) - p, 1e-3, 20)
    except ValueError:
        return np.nan


def _fit_predict(s):
    """Minutes model (all history) -> offset; Poisson shots model (2022-23 on) + negative-binomial spread."""
    hist, new = s[s['toi'].notna()], s[s['toi'].isna()]
    Xt = lambda df: np.column_stack([np.ones(len(df))] + [df[c].values for c in TF])   # noqa: E731
    tr = hist[hist['toi'] > 3]
    bt = np.linalg.lstsq(Xt(tr), np.log(tr['toi'].values), rcond=None)[0]
    off_h, off_n = Xt(hist) @ bt + np.log(1 / 60), Xt(new) @ bt + np.log(1 / 60)
    out = new[['game_id', 'team_id', 'player_id', 'name', 'pos']].copy()
    out['exp_toi'] = np.exp(off_n) * 60
    # points also get the minutes as a free feature: points grow faster than minutes (top line / PP); backtest +0.31,
    # log loss better all 3 seasons and less under-projection of the top players
    hist, new = hist.assign(l_off=off_h), new.assign(l_off=off_n)
    alpha = {}
    # shots: 2022-23 on; points: games with our game model's expected goals (2023-24 on, out of sample)
    for mk, y_col, F, k in (('sog', 'sog', FE, (hist['season'] >= 20222023).values),
                            ('pts', 'pts', FP, hist['l_lam'].notna().values)):
        if not k.any():
            out['exp_' + mk], alpha[mk] = np.nan, np.nan
            continue
        X = np.column_stack([np.ones(len(hist))] + [hist[c].values for c in F])[k]
        y, off = hist[y_col].values[k].astype(float), off_h[k]
        b = _poisson(X, y, off)
        mu = np.exp(X @ b + off)
        alpha[mk] = float(optimize.minimize_scalar(lambda a: -nb_ll(y, mu, a).mean(), bounds=(1e-4, 2), method='bounded').x)
        Xn = np.column_stack([np.ones(len(new))] + [new[c].values for c in F])
        out['exp_' + mk] = np.exp(Xn @ b + off_n)
    return out, alpha


def _poisson(X, y, off):
    b = np.zeros(X.shape[1])
    b[0] = np.log(y.mean() / np.exp(off).mean())
    for _ in range(60):
        mu = np.exp(X @ b + off)
        nb = np.linalg.solve(X.T @ (X * mu[:, None]) + 1e-6 * np.eye(len(b)), X.T @ (y - mu)) + b
        done = np.abs(nb - b).max() < 1e-9
        b = nb
        if done:
            break
    return b


# ---------------------------------------------------------------- DraftKings lines (ESPN)

def _american(x):
    return int(str(x).replace('EVEN', '100'))


def _imp(a):
    return 100 / (a + 100) if a > 0 else -a / (-a + 100)


def ev(p, price):
    return p * (price / 100 if price > 0 else 100 / -price) - (1 - p)


def _athletes(refs):
    """ESPN athlete ref -> (first, last, full), cached in espn_athletes.parquet; new ones fetched in parallel."""
    cache = pd.read_parquet(ATHLETES) if os.path.exists(ATHLETES) else pd.DataFrame(columns=['espn_id', 'first', 'last', 'full'])
    have = {str(r['espn_id']): (r['first'], r['last'], r['full']) for _, r in cache.iterrows()}
    ids = {ref: ref.split('/athletes/')[1].split('?')[0] for ref in refs}
    need = [ref for ref, i in ids.items() if i not in have]

    def get(ref):
        try:
            a = requests.get(ref.replace('http:', 'https:'), headers=UA, timeout=30).json()
            return ids[ref], (a.get('firstName') or '', a.get('lastName') or '', a.get('fullName') or '')
        except Exception:
            return ids[ref], None
    with ThreadPoolExecutor(8) as ex:
        for i, v in ex.map(get, need):
            if v:
                have[i] = v
    if need:
        pd.DataFrame([{'espn_id': i, 'first': v[0], 'last': v[1], 'full': v[2]} for i, v in have.items()]).to_parquet(ATHLETES, index=False)
    return {ref: (i, *have[i]) for ref, i in ids.items() if i in have}


def espn_sog(day):
    """DraftKings shots-on-goal and points over/unders from ESPN (market 'sog' / 'pts'), one row per player per market.
    ESPN doesn't label the two prices; they come
    over-then-under, checked against the player's milestone ladder (over L = (L+0.5)+ shots) when it's there."""
    sb = requests.get(NL.SB.format(d=day.replace('-', '')), headers=UA, timeout=30).json()
    raw = []
    for evn in sb.get('events', []):
        c = evn['competitions'][0]
        t = {x['homeAway']: NL.ABBR.get(x['team']['abbreviation'], x['team']['abbreviation']) for x in c['competitors']}
        r = requests.get(PROPBETS.format(e=evn['id']), params={'limit': 1000}, headers=UA, timeout=30)
        if r.status_code != 200:
            continue
        it = r.json().get('items', [])
        for mk, (tot_name, ms_name) in MARKETS.items():
            ms = {}
            for x in it:
                if (x.get('type') or {}).get('name') == ms_name:
                    ms[(x['athlete']['$ref'], ((x.get('current') or {}).get('target') or {}).get('value'))] = _american(x['odds']['american']['value'])
            by = {}
            for x in it:
                if (x.get('type') or {}).get('name') == tot_name:
                    by.setdefault((x['athlete']['$ref'], float(x['odds']['total']['value'])), []).append(x)
            for (aref, line), xs in by.items():
                if len(xs) != 2:
                    continue
                o, u = (_american(x['odds']['american']['value']) for x in xs)
                oo, uo = (_american(x['odds']['american'].get('open', x['odds']['american']['value'])) for x in xs)
                m = ms.get((aref, line + 0.5))
                checked = m is not None
                if m is not None and abs(_imp(u) - _imp(m)) < abs(_imp(o) - _imp(m)):
                    o, u, oo, uo = u, o, uo, oo
                elif m is None:
                    # Dec 11 2026: no exact rung (saves ladders go by 2s): check the order against the two rungs around
                    # the line instead (lower N+ more likely, higher N+ less likely).
                    tgt = line + 0.5
                    rs = {n: p for (ar, n), p in ms.items() if ar == aref and n is not None}
                    lo = max((n for n in rs if n < tgt), default=None)
                    hi = min((n for n in rs if n > tgt), default=None)
                    if lo is not None and hi is not None:
                        # expected over chance = straight line between the two rungs at the line; the price clearly
                        # closer to it (by 2+ points) is the over
                        w = (tgt - lo) / (hi - lo)
                        exp_o = _imp(rs[lo]) + w * (_imp(rs[hi]) - _imp(rs[lo]))
                        do, du = abs(_imp(o) - exp_o), abs(_imp(u) - exp_o)
                        if du + 0.02 <= do:
                            o, u, oo, uo = u, o, uo, oo
                        checked = abs(do - du) >= 0.02
                raw.append({'market': mk, 'kind': 'main', 'aref': aref, 'home_abbrev': t['home'], 'away_abbrev': t['away'], 'line': line,
                            'over': o, 'under': u, 'over_open': oo, 'under_open': uo, 'checked': checked,
                            'updated': xs[0].get('lastUpdated')})
            # milestone ladder (Dec 11 2026): "N+ shots / points" yes-only prices = an over N - 0.5 with no under side
            for (aref, n), price in ms.items():
                if n is None or n < 1:
                    continue
                raw.append({'market': mk, 'kind': 'ladder', 'aref': aref, 'home_abbrev': t['home'], 'away_abbrev': t['away'],
                            'line': float(n) - 0.5, 'over': price, 'under': np.nan, 'over_open': np.nan, 'under_open': np.nan,
                            'checked': True, 'updated': None})
    if not raw:
        return pd.DataFrame()
    df = pd.DataFrame(raw)
    ath = _athletes(df['aref'].unique())
    df = df[df['aref'].isin(ath)]
    df['espn_id'] = df['aref'].map(lambda a: ath[a][0])
    df['player'] = df['aref'].map(lambda a: ath[a][3])
    df['key'] = df['aref'].map(lambda a: plain(f'{ath[a][1][:1]}. {ath[a][2]}'))
    # a player with two posted main lines keeps the one nearest even money; ladder rungs equal to that line are the
    # same bet as its over and are dropped
    df['gap'] = (df['over'].map(_imp) - 0.5).abs()
    main = df[df['kind'] == 'main'].sort_values('gap').drop_duplicates(['market', 'home_abbrev', 'away_abbrev', 'espn_id'])
    lad = df[df['kind'] == 'ladder'].merge(main[['market', 'home_abbrev', 'away_abbrev', 'espn_id', 'line']].rename(columns={'line': 'main_line'}),
                                           on=['market', 'home_abbrev', 'away_abbrev', 'espn_id'], how='left')
    lad = lad[lad['line'] != lad['main_line']].drop(columns=['main_line']).drop_duplicates(['market', 'home_abbrev', 'away_abbrev', 'espn_id', 'line'])
    return pd.concat([main, lad], ignore_index=True).drop(columns=['aref', 'gap'])


# ---------------------------------------------------------------- run / lock / grade

def slate(day, up, out_players, lam=None):
    """Tonight's lines (shots 'sog' and points 'pts') joined to our projections (no files written). lam: see _features
    (without it points stay unprojected)."""
    lines = espn_sog(day)
    if lines.empty:
        return lines
    # Dec 12 2026 (user): goalie saves = his main line vs our projection only; no saves ladder rungs
    lines = lines[~((lines['market'] == 'sv') & (lines['kind'] == 'ladder'))]
    s = _history()
    lines = lines.merge(up[['game_id', 'home_abbrev', 'away_abbrev', 'home_id', 'away_id', 'game_date', 'start_utc', 'season']],
                        on=['home_abbrev', 'away_abbrev'])
    recent = s[s['season'] == s['season'].max()].sort_values('start_utc').groupby('player_id').tail(1)
    recent = recent.assign(key=recent['name'].map(plain))[['player_id', 'team_id', 'key']]
    m = lines[lines['market'] != 'sv'].drop_duplicates(['game_id', 'espn_id']).merge(recent, on='key')
    m = m[(m['team_id'] == m['home_id']) | (m['team_id'] == m['away_id'])]
    m = m.drop_duplicates(['game_id', 'espn_id'], keep=False)          # ambiguous names stay unprojected
    lines = lines.merge(m[['game_id', 'espn_id', 'player_id', 'team_id']], on=['game_id', 'espn_id'], how='left')
    extra = set(zip(m['team_id'], m['player_id']))
    tn = _tonight(s, up, out_players, extra)
    pred, a = _fit_predict(_features(pd.concat([s, tn], ignore_index=True), lam))
    g = pd.read_parquet(os.path.join(ROOT, 'games.parquet'), columns=['home_id', 'home_abbrev', 'away_id', 'away_abbrev'])
    abbr = {**dict(zip(g['home_id'], g['home_abbrev'])), **dict(zip(g['away_id'], g['away_abbrev']))}
    j = lines.merge(pred[['game_id', 'player_id', 'pos', 'exp_toi', 'exp_sog', 'exp_pts']], on=['game_id', 'player_id'], how='left')
    j = _attach_saves(j, lam)
    pts, sv = j['market'] == 'pts', j['market'] == 'sv'
    j['exp'] = np.where(pts, j['exp_pts'], np.where(sv, j['exp_sv'], j['exp_sog']))   # this row's projection
    j.loc[pts | sv, 'exp_sog'] = np.nan
    j = j.drop(columns=['exp_pts', 'exp_sv'])
    j['team'] = j['team_id'].map(abbr)
    a = {**a, 'sv': 0.044}                     # saves spread, only for ladder rungs' DraftKings fair chance
    j['alpha'] = j['market'].map(a)
    j['p_over'] = [(p_over_sv(mu, ln) if mk == 'sv' else p_over(mu, ln, al)) if mu == mu else np.nan
                   for mu, ln, al, mk in zip(j['exp'], j['line'], j['alpha'], j['market'])]
    o, u = j['over'].map(_imp), j['under'].map(_imp)
    j['mkt_over'] = o / (o + u)
    # ladder rungs have no under price to take the juice out: DraftKings' fair chance for "N+" comes from its main
    # over/under instead (the mean that makes its no-vig over chance come out, same spread as ours)
    if 'kind' in j and (j['kind'] == 'ladder').any():
        mn = j[j['kind'] == 'main'].set_index(['market', 'game_id', 'espn_id'])
        for i in j.index[j['kind'] == 'ladder']:
            k = (j.at[i, 'market'], j.at[i, 'game_id'], j.at[i, 'espn_id'])
            if k not in mn.index or not mn.loc[k, 'mkt_over'] == mn.loc[k, 'mkt_over']:
                continue
            al = a.get(j.at[i, 'market'], 0.05)
            mu = _fit_mean(float(mn.loc[k, 'mkt_over']), float(mn.loc[k, 'line']), al)
            j.at[i, 'mkt_over'] = p_over(mu, j.at[i, 'line'], al) if mu == mu else np.nan
    j['ev_over'] = [ev(p, x) if p == p else np.nan for p, x in zip(j['p_over'], j['over'])]
    j['ev_under'] = [ev(1 - p, x) if p == p else np.nan for p, x in zip(j['p_over'], j['under'])]
    j['p_blend_over'] = BLEND_W * j['p_over'] + (1 - BLEND_W) * j['mkt_over']     # picks: 50/50 with DraftKings
    j['ev_bl_over'] = [ev(p, x) if p == p else np.nan for p, x in zip(j['p_blend_over'], j['over'])]
    j['ev_bl_under'] = [ev(1 - p, x) if p == p else np.nan for p, x in zip(j['p_blend_over'], j['under'])]
    for mk, name in (('sog', 'shots'), ('pts', 'points'), ('sv', 'goalie saves')):
        jm = j[j['market'] == mk]
        print(f'props: {len(jm)} DraftKings {name} lines, {int(jm["exp"].notna().sum())} projected (spread alpha {a.get(mk, np.nan):.3f})')
    return j.drop(columns=['home_id', 'away_id', 'key', 'season'], errors='ignore')


def _attach_saves(j, lam):
    """Goalie saves rows: match DraftKings' goalie to our goalie id (initial + last name, on one of the two teams),
    then project his saves (saves_predict). Never raises: saves stay unprojected if anything is missing."""
    j = j.assign(exp_sv=np.nan)
    sv = j['market'] == 'sv'
    if not sv.any() or lam is None:
        return j
    try:
        gl = pd.read_parquet(os.path.join(ROOT, 'goalies.parquet'), columns=['game_id', 'team_id', 'goalie_id', 'name'])
        last = gl.sort_values('game_id').groupby('goalie_id').tail(1)
        last = last.assign(key=last['name'].map(plain))[['goalie_id', 'team_id', 'key']]
        r = j[sv][['game_id', 'espn_id', 'key', 'home_id', 'away_id', 'season', 'start_utc', 'game_date']] if 'season' in j else None
        if r is None:
            g = pd.read_parquet(os.path.join(ROOT, 'games.parquet'), columns=['game_id', 'season'])
            r = j[sv][['game_id', 'espn_id', 'key', 'home_id', 'away_id', 'start_utc', 'game_date']].merge(g, on='game_id', how='left')
            r['season'] = r['season'].fillna(g['season'].max())
        mm = r.drop_duplicates(['game_id', 'espn_id']).merge(last, on='key')
        mm = mm[(mm['team_id'] == mm['home_id']) | (mm['team_id'] == mm['away_id'])].drop_duplicates(['game_id', 'espn_id'], keep=False)
        pr = saves_predict(mm[['game_id', 'team_id', 'goalie_id', 'home_id', 'away_id', 'season', 'start_utc', 'game_date']].drop_duplicates(), lam)
        mm = mm.merge(pr[['game_id', 'goalie_id', 'exp_sv']], on=['game_id', 'goalie_id'], how='left')
        j = j.drop(columns=['exp_sv']).merge(mm[['game_id', 'espn_id', 'goalie_id', 'team_id', 'exp_sv']].rename(columns={'team_id': 'g_team'}),
                                             on=['game_id', 'espn_id'], how='left')
        g_rows = j['market'] == 'sv'
        j.loc[g_rows, 'player_id'] = j.loc[g_rows, 'goalie_id']
        j.loc[g_rows, 'team_id'] = j.loc[g_rows, 'g_team']
        j.loc[g_rows, 'pos'] = 'G'
        j.loc[~g_rows, 'exp_sv'] = np.nan
        return j.drop(columns=['goalie_id', 'g_team'])
    except Exception as e:
        print(f'::warning::goalie saves projections failed: {type(e).__name__}: {e}')
        return j


def run(day, up, out_players, now=None, lam=None, live=None):
    now = now or datetime.now(timezone.utc)
    j = slate(day, up, out_players, lam)
    if j.empty:
        print('props: no DraftKings props lines on ESPN yet')
        return
    j['run_utc'] = now.isoformat(timespec='seconds')
    cur = set(j['game_id'])
    # site file: today's slate; games that have started keep their last pregame row
    old = pd.read_parquet(PROPS) if os.path.exists(PROPS) else pd.DataFrame()
    keep = old[(old['game_date'] == day) & ~old['game_id'].isin(cur)] if len(old) else old
    pd.concat([keep, j], ignore_index=True).to_parquet(PROPS, index=False)
    # log: every line, latest pregame prices (graded later)
    lg = pd.read_parquet(PROPS_LOG) if os.path.exists(PROPS_LOG) else pd.DataFrame()
    lg = lg[~lg['game_id'].isin(cur)] if len(lg) else lg
    pd.concat([lg, j], ignore_index=True).to_parquet(PROPS_LOG, index=False)
    first = pd.to_datetime(pd.concat([keep, j], ignore_index=True)['start_utc'], utc=True).min()   # day's first puck drop
    lock(j, now, first, live)


def lock(j, now, first_drop=None, live=None):
    """live: game ids the NHL still lists as pre-game at lock time (NHLPredict.pregame_ids); games no longer in it
    are skipped. Without it, the listed start time is the cutoff."""
    # Dec 11 2026 (user): plays lock from the first run within LOCK_HOURS of the day's first puck drop (same window as
    # regulation prices), so late scratches / line changes are known. Projections still show on the site before that.
    if LOCK_HOURS is not None and first_drop is not None and pd.Timestamp(now) < first_drop - pd.Timedelta(hours=LOCK_HOURS):
        opens = (first_drop - pd.Timedelta(hours=LOCK_HOURS)).tz_convert('America/Denver')
        print(f'props: plays lock from {opens:%I:%M %p} MT ({LOCK_HOURS}h before first puck drop); projections only this run')
        return
    picks = pd.read_parquet(PROPS_PICKS) if os.path.exists(PROPS_PICKS) else pd.DataFrame(columns=['game_id', 'espn_id', 'market'])
    pmk = picks['market'].fillna('sog') if 'market' in picks else pd.Series('sog', index=picks.index)   # older rows = shots
    have = set(zip(picks['game_id'], picks['espn_id'], pmk))
    new = []
    # best side of each row (ladder rungs have only an over); best rows first, so each player gets at most ONE play per
    # market: the main line or one ladder rung, whichever has the most value
    j = j.assign(_side=np.where(j['ev_bl_under'].fillna(-9) > j['ev_bl_over'].fillna(-9), 'under', 'over'))
    j = j.assign(_ev=np.where(j['_side'] == 'over', j['ev_bl_over'], j['ev_bl_under'])).sort_values('_ev', ascending=False)
    for _, r in j.iterrows():
        started = (r['game_id'] not in live) if live is not None else pd.Timestamp(r['start_utc']) <= pd.Timestamp(now)
        if r['exp'] != r['exp'] or (r['game_id'], r['espn_id'], r['market']) in have or started:
            continue
        # Dec 11 2026 (user): the side whose value on the 50/50 blend (ours x DraftKings no-vig) is EV_MIN_BLEND+,
        # like the moneyline / puck line (replaces "our side 60%+, any price", which locked 15-40 a night)
        side, e = r['_side'], r['_ev']
        if not e >= EV_MIN_BLEND:
            continue
        # over/under order not confirmed against the ladder: only lock when the two prices are close (a swap then
        # can't create fake value). Dec 11 2026 review.
        if r.get('kind', 'main') == 'main' and not r.get('checked', True) and abs(_imp(r['over']) - _imp(r['under'])) >= 0.03:
            continue
        have.add((r['game_id'], r['espn_id'], r['market']))
        price = int(r[side])
        new.append({'game_id': r['game_id'], 'game_date': r['game_date'], 'start_utc': r['start_utc'],
                    'away_abbrev': r['away_abbrev'], 'home_abbrev': r['home_abbrev'], 'espn_id': r['espn_id'],
                    'player_id': r['player_id'], 'player': r['player'], 'team': r['team'], 'market': r['market'],
                    'kind': r.get('kind', 'main'), 'line': r['line'],
                    'side': side, 'price': price, 'prob': r['p_over'] if side == 'over' else 1 - r['p_over'],
                    'p_blend': r['p_blend_over'] if side == 'over' else 1 - r['p_blend_over'],
                    'exp_sog': r['exp_sog'], 'exp': r['exp'], 'ev': e, 'units': 1.0, 'locked_utc': now.isoformat(timespec='seconds'),
                    'version': VERSION[r['market']], 'sog': np.nan, 'pts': np.nan, 'stat': np.nan, 'result': None, 'units_won': np.nan})
    if new:
        pd.concat([picks, pd.DataFrame(new)], ignore_index=True).to_parquet(PROPS_PICKS, index=False)
    print(f'props: {len(new)} beta plays locked this run')
    for x in new:
        print(f"   [{x['market']}{' ladder' if x['kind'] == 'ladder' else ''}] {x['player']} ({x['team']}) {x['side']} {x['line']} {x['price']:+d}: proj {x['exp']:.2f}, {x['prob']:.0%}, value {x['ev']:+.1%}")


def grade():
    """Results for finished games from the box scores: shots ('sog'), goals + assists ('pts') or a starting goalie's
    saves ('sv'; a goalie who doesn't start is void, one pulled mid-game counts as books settle it). A skater who
    didn't dress is void. Rows from before the market column are shots. 'stat' = the graded number."""
    g = pd.read_parquet(os.path.join(ROOT, 'games.parquet'), columns=['game_id'])
    sk = pd.read_parquet(os.path.join(ROOT, 'skaters.parquet'), columns=['game_id', 'player_id', 'sog', 'goals', 'assists'])
    gk = pd.read_parquet(os.path.join(ROOT, 'goalies.parquet'), columns=['game_id', 'goalie_id', 'starter', 'saves'])
    gk = gk[gk['starter'] == True].set_index(['game_id', 'goalie_id'])['saves']   # noqa: E712
    final = set(g['game_id'])
    sk = sk.set_index(['game_id', 'player_id'])
    stat = {'sog': sk['sog'], 'pts': sk['goals'].fillna(0) + sk['assists'].fillna(0), 'sv': gk}
    for path in (PROPS_PICKS, PROPS_LOG):
        if not os.path.exists(path):
            continue
        df = pd.read_parquet(path)
        mk = df['market'].fillna('sog') if 'market' in df else pd.Series('sog', index=df.index)
        for c in ('sog', 'pts', 'stat'):
            if c not in df:
                df[c] = np.nan
        df['stat'] = df['stat'].fillna(df['sog'].where(mk == 'sog')).fillna(df['pts'].where(mk == 'pts'))   # older rows
        todo = df['stat'].isna() & df['game_id'].isin(final) & df['player_id'].notna()
        if path == PROPS_PICKS:
            todo &= df['result'].isna()
        n = 0
        for i in df.index[todo]:
            key, m = (df.at[i, 'game_id'], int(df.at[i, 'player_id'])), mk[i]
            here = key in stat[m].index
            if here:
                v = stat[m].loc[key]
                v = v.iloc[0] if hasattr(v, 'iloc') else v
                if v != v:              # missing box-score number: leave this row for a later run, don't stop grading
                    continue
                x = int(v)
                df.at[i, 'stat'] = x
                if m != 'sv':
                    sg = sk['sog'].loc[key]
                    sg = sg.iloc[0] if hasattr(sg, 'iloc') else sg
                    df.at[i, 'sog'], df.at[i, 'pts'] = (int(sg) if sg == sg else np.nan), int(stat['pts'].loc[key] if not hasattr(stat['pts'].loc[key], 'iloc') else stat['pts'].loc[key].iloc[0])
            if path == PROPS_PICKS:
                if not here:
                    df.at[i, 'result'], df.at[i, 'units_won'] = 'V', 0.0
                else:
                    won = (x > df.at[i, 'line']) == (df.at[i, 'side'] == 'over')
                    p = df.at[i, 'price']
                    df.at[i, 'result'] = 'W' if won else 'L'
                    df.at[i, 'units_won'] = df.at[i, 'units'] * ((100 / -p if p < 0 else p / 100) if won else -1.0)
                n += 1
            elif here:
                n += 1
        if n:
            df.to_parquet(path, index=False)
            print(f'props: graded {n} rows in {os.path.basename(path)}')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    import NHLLineup as LU
    import NHLPredict as NP
    day = sys.argv[1] if len(sys.argv) > 1 else datetime.now(timezone.utc).astimezone(NP.ET).date().isoformat()
    out, _ = LU.injured_out()
    j = slate(day, NP.upcoming(day), out)
    if len(j):
        cols = ['away_abbrev', 'home_abbrev', 'player', 'team', 'line', 'over', 'under', 'exp_sog', 'p_over', 'mkt_over', 'ev_over', 'ev_under']
        print(j.sort_values(['start_utc', 'game_id'])[cols].round(3).to_string())
