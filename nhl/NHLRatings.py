"""
NHL team and goalie ratings from our own xG (started Dec 8 2026), plus a first honest test of how well they predict goals.

    python nhl/NHLRatings.py xg        out-of-sample xG for every shot -> nhl_parsed/shot_xg.parquet
    python nhl/NHLRatings.py backtest  pregame ratings -> Poisson goals model, tested on later seasons

xG per shot comes from a model trained on OTHER seasons only (earlier seasons; 2021-22 uses the later ones, it's warm-up).
Ratings use only games before the one being predicted:
  team:   exponentially weighted xG for / against per game (all situations, empty-net shots excluded), plus goals
  goalie: goals saved above expected (xG faced - goals allowed), decayed and shrunk, per xG faced
The game's actual starting goalie is used (in live use that's the confirmed / projected starter).
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import NHLxG as X  # noqa: E402

ROOT = X.ROOT
SEASONS = [20212022, 20222023, 20232024, 20242025, 20252026, 20262027]
CURRENT = SEASONS[-1]
# Games not played yet (set by NHLPredict.py): columns game_id, season, game_type, game_date, home_id, away_id.
# They get pregame ratings like any other game; their own stats stay empty.
UPCOMING = None
# Rating memory for the game model (v4.4, Dec 14 2026): 40-game half-life instead of 20. Honest walk-forward, 4 seasons:
# goal deviance better every season (1.0658 -> 1.0635), win log loss same, total RMSE 2.313 -> 2.309, O/U same.
HALFLIFE = 40


def update_xg():
    """Score shots from games missing in shot_xg.parquet with the current season's model (trained on all earlier
    seasons, saved once to nhl_parsed/xg_model_{season}.json). Fast daily path; build_xg() redoes everything."""
    import xgboost as xgb
    path = os.path.join(ROOT, 'shot_xg.parquet')
    old = pd.read_parquet(path)
    s = X.features(X.load())
    new = s[~s['game_id'].isin(old['game_id'])]
    if new.empty:
        print('xG: no new games')
        return
    seasons = sorted(new['season'].unique())
    parts = [old]
    for season in seasons:
        mp = os.path.join(ROOT, f'xg_model_{season}.json')
        m = xgb.XGBClassifier()
        if os.path.exists(mp):
            m.load_model(mp)
        else:
            m = X.fit(s[s['season'] < season])
            m.save_model(mp)
        te = new[new['season'] == season]
        parts.append(te[['game_id', 'event_id', 'team_id', 'goalie_id', 'empty_net', 'event', 'period_type']]
                     .assign(xg=m.predict_proba(te[X.FEATURES])[:, 1]))
    pd.concat(parts, ignore_index=True).to_parquet(path, index=False)
    print(f'xG: scored {len(new)} shots from {new["game_id"].nunique()} new games')


def build_xg():
    s = X.features(X.load())
    out = []
    for season in SEASONS:
        train = [x for x in SEASONS if x < season] or [x for x in SEASONS if x > season and x != 20262027]
        te = s[s['season'] == season]
        p = X.fit(s[s['season'].isin(train)]).predict_proba(te[X.FEATURES])[:, 1]
        out.append(te[['game_id', 'event_id', 'team_id', 'goalie_id', 'empty_net', 'event', 'period_type']].assign(xg=p))
        print(f'{season}: {len(te)} shots, xG {p.sum():.0f} vs goals {te["goal"].sum()}', flush=True)
    pd.concat(out).to_parquet(os.path.join(ROOT, 'shot_xg.parquet'), index=False)


# Shooter talent (Dec 17 2026): the xG model only sees where / how a shot was taken, not who took it. Some players
# finish above their xG year after year (player goals - xG, season to season correlation ~0.3; Boston's lineup +2 sd,
# Pastrnak +55 goals over xG 2021-26). Each shot's xG is multiplied by 1 + (goals - xG) / (xG + SHOOTER_K) over the
# shooter's earlier games (half-life SHOOTER_HL of his games; nothing from this game or later). Honest walk-forward,
# 4 seasons: goal deviance 1.0758/1.1069/1.0283/1.0299 -> 1.0757/1.1065/1.0267/1.0296 (better every season),
# raw win log loss 0.6556/0.6577/0.6782/0.6460 -> 0.6546/0.6575/0.6773/0.6463. Model ratings only; the power page's
# xG differential column stays plain xG (team_games(shooter_adj=False)).
SHOOTER_K = 30.0
SHOOTER_HL = 300
_SHOOTER_CACHE = {}


def _shooter_xg(s):
    """Shooter-talent-adjusted xG per (game_id, team_id) from non-empty-net shots s (shot_xg rows)."""
    key = (len(s), float(s['xg'].sum()))
    if key in _SHOOTER_CACHE:
        return _SHOOTER_CACHE[key]
    sh = pd.read_parquet(os.path.join(ROOT, 'shots.parquet'), columns=['game_id', 'event_id', 'shooter_id'])
    g = pd.read_parquet(os.path.join(ROOT, 'games.parquet'), columns=['game_id', 'game_date'])
    x = s.merge(sh, on=['game_id', 'event_id'], how='left').merge(g, on='game_id')
    x['goal'] = (x['event'] == 'goal').astype(float)
    sg = (x.groupby(['shooter_id', 'game_id', 'game_date']).agg(g=('goal', 'sum'), xg=('xg', 'sum')).reset_index()
          .sort_values(['game_date', 'game_id']).reset_index(drop=True))
    a = 1 - 0.5 ** (1 / SHOOTER_HL)
    G, Xp = np.zeros(len(sg)), np.zeros(len(sg))
    for _, idx in sg.groupby('shooter_id').indices.items():
        ag = ax = 0.0
        for i, gv, xv in zip(idx, sg['g'].values[idx], sg['xg'].values[idx]):
            G[i], Xp[i] = ag, ax                       # before this game
            ag, ax = ag * (1 - a) + gv, ax * (1 - a) + xv
    sg['m'] = 1 + (G - Xp) / (Xp + SHOOTER_K)
    x = x.merge(sg[['shooter_id', 'game_id', 'm']], on=['shooter_id', 'game_id'], how='left').fillna({'m': 1.0})
    out = x.assign(xg=x['xg'] * x['m']).groupby(['game_id', 'team_id'])['xg'].sum().rename('xgf').reset_index()
    _SHOOTER_CACHE.clear()
    _SHOOTER_CACHE[key] = out
    return out


def team_games(shooter_adj=True):
    """One row per team per game: xgf, xga (no empty-net shots; shooter-talent adjusted unless shooter_adj=False),
    gf, ga (no shootout), opponent, home, date."""
    g = pd.read_parquet(os.path.join(ROOT, 'games.parquet'))
    if UPCOMING is not None:
        g = pd.concat([g, UPCOMING[~UPCOMING['game_id'].isin(g['game_id'])]], ignore_index=True)
    s = pd.read_parquet(os.path.join(ROOT, 'shot_xg.parquet'))
    s = s[s['empty_net'] == 0]
    x = _shooter_xg(s) if shooter_adj else s.groupby(['game_id', 'team_id'])['xg'].sum().rename('xgf').reset_index()
    sh = pd.read_parquet(os.path.join(ROOT, 'shots.parquet'), columns=['game_id', 'team_id', 'event', 'period_type'])
    goals = (sh[(sh['event'] == 'goal') & (sh['period_type'] != 'SO')]
             .groupby(['game_id', 'team_id']).size().rename('gf').reset_index())
    rows = []
    for side, opp in (('home', 'away'), ('away', 'home')):
        r = g[['game_id', 'season', 'game_type', 'game_date', f'{side}_id', f'{opp}_id']].rename(
            columns={f'{side}_id': 'team_id', f'{opp}_id': 'opp_id'})
        r['home'] = int(side == 'home')
        rows.append(r)
    t = pd.concat(rows)
    t = t.merge(x, on=['game_id', 'team_id'], how='left').merge(goals, on=['game_id', 'team_id'], how='left')
    opp = t[['game_id', 'team_id', 'xgf', 'gf']].rename(columns={'team_id': 'opp_id', 'xgf': 'xga', 'gf': 'ga'})
    t = t.merge(opp, on=['game_id', 'opp_id']).fillna({'xgf': 0, 'xga': 0, 'gf': 0, 'ga': 0})
    if UPCOMING is not None:
        t.loc[t['game_id'].isin(UPCOMING['game_id']), ['xgf', 'xga', 'gf', 'ga']] = np.nan
    return t.sort_values(['game_date', 'game_id']).reset_index(drop=True)


def _ewm_pre(df, key, cols, halflife):
    """Exponentially weighted mean over each key's earlier games (this game excluded)."""
    df = df.sort_values(['game_date', 'game_id'])
    out = df.groupby(key)[cols].transform(lambda c: c.shift(1).ewm(halflife=halflife, min_periods=1).mean())
    return out.loc[df.index]


def goalie_ratings(halflife=100000, k=60.0):
    """Pregame goalie rating per (game, goalie): decayed (xG faced - goals) / (decayed xG faced + k)."""
    # Career memory (no decay), shrunk with k=60 xG: beat the 40-game half-life in all 3 test seasons (Dec 8 2026,
    # win log loss 0.6682 -> 0.6678). Goalie results swing a lot game to game; the long track record predicts better.
    s = pd.read_parquet(os.path.join(ROOT, 'shot_xg.parquet'))
    s = s[(s['empty_net'] == 0) & s['goalie_id'].notna() & (s['period_type'] != 'SO')]
    s['ga'] = (s['event'] == 'goal').astype(int)
    gg = s.groupby(['game_id', 'goalie_id']).agg(xg=('xg', 'sum'), ga=('ga', 'sum')).reset_index()
    g = pd.read_parquet(os.path.join(ROOT, 'games.parquet'), columns=['game_id', 'game_date'])
    gg = gg.merge(g, on='game_id').sort_values(['game_date', 'game_id'])
    gg['sv'] = gg['xg'] - gg['ga']
    alpha = 1 - 0.5 ** (1 / halflife)
    def dec(c):  # decayed running sum of earlier games
        v, acc = np.zeros(len(c)), 0.0
        for i, x in enumerate(c.values):
            v[i] = acc
            acc = acc * (1 - alpha) + x
        return pd.Series(v, index=c.index)
    gg['sv_pre'] = gg.groupby('goalie_id')['sv'].transform(dec)
    gg['xg_pre'] = gg.groupby('goalie_id')['xg'].transform(dec)
    gg['goalie_rating'] = gg['sv_pre'] / (gg['xg_pre'] + k)
    gg['goalie_xg_pre'] = gg['xg_pre']
    return gg[['game_id', 'goalie_id', 'goalie_rating', 'goalie_xg_pre']]


def frame(halflife=20):
    t = team_games()
    pre = _ewm_pre(t, 'team_id', ['xgf', 'xga', 'gf', 'ga'], halflife)
    t[['r_xgf', 'r_xga', 'r_gf', 'r_ga']] = pre
    t['n_prev'] = t.groupby('team_id').cumcount()
    o = t[['game_id', 'team_id', 'r_xgf', 'r_xga', 'r_gf', 'r_ga']].rename(columns={
        'team_id': 'opp_id', 'r_xgf': 'o_xgf', 'r_xga': 'o_xga', 'r_gf': 'o_gf', 'r_ga': 'o_ga'})
    t = t.merge(o, on=['game_id', 'opp_id'])
    # opponent's starting goalie
    gl = pd.read_parquet(os.path.join(ROOT, 'goalies.parquet'))
    st = gl[gl['starter']][['game_id', 'team_id', 'goalie_id']].rename(columns={'team_id': 'opp_id', 'goalie_id': 'opp_goalie'})
    t = t.merge(st, on=['game_id', 'opp_id'], how='left')
    gr = goalie_ratings().rename(columns={'goalie_id': 'opp_goalie'})
    t = t.merge(gr, on=['game_id', 'opp_goalie'], how='left').fillna({'goalie_rating': 0.0, 'goalie_xg_pre': 0.0})
    t = t.dropna(subset=['r_xgf', 'r_xga', 'r_gf', 'r_ga', 'o_xgf', 'o_xga', 'o_gf', 'o_ga'])
    t = t[t['n_prev'] >= 5].reset_index(drop=True)
    t = add_extras(t, halflife)
    import NHLLineup as LU
    return LU.attach(t, LU.team_features())


def add_extras(t, halflife=20, fade=10):
    """Back-to-backs, a this-season-only xG rating faded in over the first games, and the league scoring trend."""
    tg = team_games()
    tg['gd'] = pd.to_datetime(tg['game_date'])
    tg['b2b'] = (tg.groupby('team_id')['gd'].diff().dt.days == 1).astype(int)
    tg['key'] = tg['team_id'].astype(str) + '_' + tg['season'].astype(str)
    tg[['s_xgf', 's_xga']] = _ewm_pre(tg, 'key', ['xgf', 'xga'], halflife)
    tg['ns'] = tg.groupby('key').cumcount()
    v = tg[['game_id', 'team_id', 'b2b', 's_xgf', 's_xga', 'ns']]
    t = t.merge(v, on=['game_id', 'team_id']).merge(
        v.rename(columns={'team_id': 'opp_id', 'b2b': 'o_b2b', 's_xgf': 'os_xgf', 's_xga': 'os_xga', 'ns': 'o_ns'}),
        on=['game_id', 'opp_id'])
    lgm = t.groupby('season')['gf'].transform('mean')
    for c, n in (('s_xgf', 'ns'), ('os_xga', 'o_ns')):
        w = t[n] / (t[n] + fade)
        t[f'l_{c}'] = np.log(t[c].fillna(lgm).clip(lower=0.5)) * w
        t[f'w_{c}'] = w
    # league goals per team-game over the previous 40 game dates (strictly earlier)
    day = tg.groupby('game_date')['gf'].agg(['sum', 'count']).sort_index()
    rate = day['sum'].rolling(40, min_periods=5).sum().shift(1) / day['count'].rolling(40, min_periods=5).sum().shift(1)
    t['lg_trend'] = np.log(t['game_date'].map(rate)).fillna(np.log(3.0))
    for c in ('r_xgf', 'r_xga', 'r_gf', 'r_ga', 'o_xgf', 'o_xga', 'o_gf', 'o_ga'):
        t[f'l_{c}'] = np.log(t[c].clip(lower=0.5))
    return close_form(t, halflife)


FORM_HL = 5     # short-term form memory, in games (v4.5)


def close_form(t, halflife):
    """v4.5 (Dec 15 2026): close-game xG share and short-term form, from games before this one.
    cl_share: log(xG for / xG against) counting only shots taken with the score within 1 in periods 1-2 or tied in the
              3rd / OT (removes shots a trailing team piles up), same memory as the other ratings.
    f_xgd:    xG for minus against over about the last 5 games (half-life FORM_HL).
    Honest walk-forward, 4 seasons: goal deviance 1.0650 -> 1.0627 (better every season), win log loss 0.6668 -> 0.6661
    (better all 3 seasons), total RMSE 2.311 -> 2.305; coefficients the same sign every season."""
    g = pd.read_parquet(os.path.join(ROOT, 'games.parquet'), columns=['game_id', 'home_id'])
    sh = pd.read_parquet(os.path.join(ROOT, 'shots.parquet'),
                         columns=['game_id', 'event_id', 'sort_order', 'period', 'period_type', 'event', 'team_id'])
    sh = sh[sh['period_type'] != 'SO'].sort_values(['game_id', 'sort_order']).merge(g, on='game_id')
    home = sh['team_id'] == sh['home_id']
    hg = ((sh['event'] == 'goal') & home).astype(int)
    ag = ((sh['event'] == 'goal') & ~home).astype(int)
    hs = hg.groupby(sh['game_id']).cumsum() - hg                   # score before the shot
    as_ = ag.groupby(sh['game_id']).cumsum() - ag
    lead = np.where(home, hs - as_, as_ - hs)                       # shooting team's lead
    sh = sh[((np.abs(lead) <= 1) & (sh['period'] <= 2)) | ((lead == 0) & (sh['period'] >= 3))]
    xg = pd.read_parquet(os.path.join(ROOT, 'shot_xg.parquet'), columns=['game_id', 'event_id', 'xg', 'empty_net'])
    sh = sh.merge(xg[xg['empty_net'] == 0], on=['game_id', 'event_id'])
    cf = sh.groupby(['game_id', 'team_id'])['xg'].sum().rename('cxf').reset_index()
    tg = team_games()
    tg = tg.merge(cf, on=['game_id', 'team_id'], how='left').merge(
        cf.rename(columns={'team_id': 'opp_id', 'cxf': 'cxa'}), on=['game_id', 'opp_id'], how='left')
    tg[['cxf', 'cxa']] = tg[['cxf', 'cxa']].fillna(0)
    if UPCOMING is not None:
        tg.loc[tg['game_id'].isin(UPCOMING['game_id']), ['cxf', 'cxa']] = np.nan
    tg['xgd'] = tg['xgf'] - tg['xga']
    tg[['r_cxf', 'r_cxa']] = _ewm_pre(tg, 'team_id', ['cxf', 'cxa'], halflife).values
    tg['f_xgd'] = _ewm_pre(tg, 'team_id', ['xgd'], FORM_HL).values[:, 0]
    tg['cl_share'] = np.log(tg['r_cxf'].clip(lower=0.05) / tg['r_cxa'].clip(lower=0.05))
    v = tg[['game_id', 'team_id', 'cl_share', 'f_xgd']]
    t = t.merge(v, on=['game_id', 'team_id'], how='left').merge(
        v.rename(columns={'team_id': 'opp_id', 'cl_share': 'o_cl_share', 'f_xgd': 'o_f_xgd'}), on=['game_id', 'opp_id'], how='left')
    return t.fillna({'cl_share': 0.0, 'o_cl_share': 0.0, 'f_xgd': 0.0, 'o_f_xgd': 0.0})


V1 = ['home', 'l_r_xgf', 'l_o_xga', 'l_r_gf', 'l_o_ga', 'goalie_rating']
V2 = V1 + ['b2b', 'o_b2b', 'l_s_xgf', 'l_os_xga', 'w_s_xgf', 'w_os_xga', 'lg_trend']
# v3 (Dec 8 2026): + lineup strength vs the team's recent lineups (NHLLineup: own xG + assists, takeaways - giveaways)
V3 = V2 + ['rel_v_prod', 'o_rel_v_prod', 'rel_v_tg', 'o_rel_v_tg']
# v4 (Dec 8 2026): + on-ice lineup strength from shift charts (NHLOnIce / NHLLineup v_on)
V4 = V3 + ['rel_v_on', 'o_rel_v_on']
# v4.2 (Dec 8 2026): no league-trend input. Its coefficient was about -1 (it bet against recent league scoring), which
# made totals run low this season; without it over/under log loss improved in all 3 test seasons and the bias vanished.
V5 = V4 + ['rel_v_pp', 'o_rel_v_pk']
# v4.3 (Dec 8 2026): + special-teams lineup (own power-play units, opponent's penalty-kill units; NHLLineup / NHLOnIce).
MODEL = [c for c in V5 if c != 'lg_trend']
# v4.5 (Dec 15 2026): + close-game xG share and short-term form (close_form).
MODEL = MODEL + ['cl_share', 'o_cl_share', 'f_xgd', 'o_f_xgd']
# v4.7 (Dec 2026): + player impact: own lineup offense and the opponent lineup's defense (NHLPlayers / NHLLineup).
MODEL = MODEL + ['p_off', 'o_p_def']


def _metrics(name, d, lam):
    from scipy.stats import poisson
    y = d['gf'].values
    rmse = np.sqrt(np.mean((y - lam) ** 2))
    dev = 2 * np.mean(np.where(y > 0, y * np.log(np.maximum(y, 1) / lam), 0) - (y - lam))
    # home win probability: independent Poisson, ties split 50/50 (OT / shootout)
    h = d.assign(lam=lam)
    hh, aa = h[h['home'] == 1].set_index('game_id'), h[h['home'] == 0].set_index('game_id')
    j = hh[['lam', 'gf']].join(aa[['lam', 'gf']], rsuffix='_a', how='inner')
    k = np.arange(15)
    ph, pa = poisson.pmf(k[None, :], j['lam'].values[:, None]), poisson.pmf(k[None, :], j['lam_a'].values[:, None])
    joint = ph[:, :, None] * pa[:, None, :]
    win = np.tril(np.ones((15, 15)), -1)
    p_home = (joint * win).sum((1, 2)) + 0.5 * (joint * np.eye(15)).sum((1, 2))
    g = pd.read_parquet(os.path.join(ROOT, 'games.parquet'), columns=['game_id', 'home_score', 'away_score']).set_index('game_id')
    hw = (g.loc[j.index, 'home_score'] > g.loc[j.index, 'away_score']).astype(int).values
    p_home = np.clip(p_home, 1e-4, 1 - 1e-4)
    ll = -np.mean(hw * np.log(p_home) + (1 - hw) * np.log(1 - p_home))
    print(f'  {name:<26} goals RMSE {rmse:.4f}  Poisson dev {dev:.4f}  win logloss {ll:.4f}  ({len(j)} games)', flush=True)


def backtest():
    from sklearn.linear_model import PoissonRegressor
    d = frame(20)
    sets = {'goals only': ['home', 'l_r_gf', 'l_o_ga'], 'v1: xG + goals + goalie': V1,
            'v2: + b2b, season xG, trend': V2, 'v3: + lineup strength': V3, 'v4: + on-ice lineup': V4, 'v4.2: no league trend (live)': MODEL}
    for season in (20242025, 20252026, 20262027):
        tr, te = d[(d['season'] < season) & (d['season'] > 20212022)], d[d['season'] == season]
        print(f' test {season}')
        base = tr.groupby('home')['gf'].mean()
        _metrics('league avg (home/away)', te, te['home'].map(base).values)
        for name, cols in sets.items():
            m = PoissonRegressor(alpha=1e-6, max_iter=2000).fit(tr[cols], tr['gf'])
            _metrics(name, te, m.predict(te[cols]))
    m = PoissonRegressor(alpha=1e-6, max_iter=2000).fit(d[d['season'] > 20212022][MODEL], d[d['season'] > 20212022]['gf'])
    base = d['gf'].mean()
    for c in ('b2b', 'o_b2b', 'home', 'rel_v_prod', 'o_rel_v_prod', 'rel_v_on', 'o_rel_v_on'):
        print(f'  effect of {c}: {base * (np.exp(m.coef_[MODEL.index(c)]) - 1):+.3f} goals for the team')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    {'xg': build_xg, 'backtest': backtest}.get(sys.argv[1] if len(sys.argv) > 1 else '', lambda: print(__doc__))()
