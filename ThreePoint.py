"""
Three-point features for v3's totals (added Dec 2 2026).

For each team before each game (this season's games on earlier dates only, from the box-score feed's
team_game_stats), shrunk toward the league's season-to-date average with K league-average games:
    o3par / d3par = share of shots that are threes, taken / allowed
    o3pp  / d3pp  = 3P%, made / allowed
Matchup features:
    exp_h_3par, exp_a_3par = home (away) offense 3PA rate + opponent's allowed rate - league rate; exp_3par_sum
    {home,away}_{o,d}3pp_dev = 3P% made / allowed minus league 3P% (hot or cold shooting, mostly luck)

Used by the box total model, the 1H direct total models and the KenPom total correction (ModelV3.fit_kp_fix).
Honest backtest (train 2 seasons; test 2025-26 / 2024-25), full-game total RMSE:
    current 17.307 / 16.587 -> + 3pt in box and 1H models 17.296 / 16.566
    -> + KenPom correction with 3pt (ridge) 17.158 / 16.479   (correction without 3pt: 17.206 / 16.515)
    1H total RMSE 10.286 / 9.908 -> 10.264 / 9.879.
Missing data -> NaN (XGBoost handles it; the KenPom correction is skipped for that game).
"""

import numpy as np
import pandas as pd

K = 5
STATS = ['fg_att', 'fg3_att', 'fg3_made', 'opponent_fg_att', 'opponent_fg3_att', 'opponent_fg3_made']
TEAM_COLS = ['o3par', 'd3par', 'o3pp', 'd3pp']
FEATURES = ['exp_h_3par', 'exp_a_3par', 'exp_3par_sum',
            'home_o3pp_dev', 'away_o3pp_dev', 'home_d3pp_dev', 'away_d3pp_dev']


def _load(path):
    t = pd.read_parquet(path)
    t = t.dropna(subset=STATS)
    t = t[t['fg_att'] > 0].copy()
    t['game_date'] = pd.to_datetime(t['game_date'])
    return t.sort_values(['team_id', 'game_date', 'game_id'])


def _shrunk(tot, lg, lg_games):
    """Team rates from summed stats `tot` (DataFrame or Series), shrunk with K league-average games."""
    per = lambda c: lg[c] / lg_games
    lg_3par, lg_3pp = lg['fg3_att'] / lg['fg_att'], lg['fg3_made'] / lg['fg3_att']
    sh = lambda num, den, rate, lgden: (tot[num] + K * rate * lgden) / (tot[den] + K * lgden)
    return {'o3par': sh('fg3_att', 'fg_att', lg_3par, per('fg_att')),
            'd3par': sh('opponent_fg3_att', 'opponent_fg_att', lg_3par, per('fg_att')),
            'o3pp': sh('fg3_made', 'fg3_att', lg_3pp, per('fg3_att')),
            'd3pp': sh('opponent_fg3_made', 'opponent_fg3_att', lg_3pp, per('fg3_att')),
            'lg3par': lg_3par, 'lg3pp': lg_3pp}


def team_values(path):
    """Per (game_id, team_id): the team's values before that game (earlier dates only)."""
    t = _load(path)
    daily = t.groupby(['team_id', 'game_date'])[STATS].sum().groupby(level=0).cumsum()
    daily = daily.groupby(level=0).shift(1).fillna(0)
    lg = t.groupby('game_date')[STATS].sum().cumsum().shift(1)
    lgn = t.groupby('game_date').size().cumsum().shift(1)
    x = t[['game_id', 'team_id', 'game_date']].merge(daily.reset_index(), on=['team_id', 'game_date'], how='left')
    L = lg.reindex(x['game_date']).reset_index(drop=True)
    Ln = lgn.reindex(x['game_date']).reset_index(drop=True)
    v = _shrunk(x, L, Ln)
    for c, s in v.items():
        x[c] = np.asarray(s, dtype=float)
    return x[['game_id', 'team_id'] + TEAM_COLS + ['lg3par', 'lg3pp']].drop_duplicates(['game_id', 'team_id'])


def upcoming_values(path):
    """{team_id: values for the team's next game} from all of this season's games so far, plus league values."""
    t = _load(path)
    tot = t.groupby('team_id')[STATS].sum()
    lg, lgn = t[STATS].sum(), float(len(t))
    v = _shrunk(tot, lg, lgn)
    out = pd.DataFrame({c: v[c] for c in TEAM_COLS})
    out['lg3par'], out['lg3pp'] = float(v['lg3par']), float(v['lg3pp'])
    return out


def _matchup(m):
    m['exp_h_3par'] = m['home_o3par'] + m['away_d3par'] - m['lg3par']
    m['exp_a_3par'] = m['away_o3par'] + m['home_d3par'] - m['lg3par']
    m['exp_3par_sum'] = m['exp_h_3par'] + m['exp_a_3par']
    for s in ('home', 'away'):
        m[f'{s}_o3pp_dev'] = m[f'{s}_o3pp'] - m['lg3pp']
        m[f'{s}_d3pp_dev'] = m[f'{s}_d3pp'] - m['lg3pp']
    return m.drop(columns=[f'{s}_{c}' for s in ('home', 'away') for c in TEAM_COLS] + ['lg3par', 'lg3pp'])


def attach(m, paths):
    """Add FEATURES to a v3 training frame (needs game_id, home_team_id, away_team_id). paths: {season: path}."""
    v = pd.concat([team_values(p) for p in paths.values()]).drop_duplicates(['game_id', 'team_id'])
    m = m.drop(columns=[c for c in FEATURES if c in m.columns]).copy()
    m['_row'] = np.arange(len(m))
    for side in ('home', 'away'):
        cols = {c: f'{side}_{c}' for c in TEAM_COLS}
        part = v.rename(columns={**cols, 'team_id': f'{side}_team_id'})
        if side == 'away':
            part = part.drop(columns=['lg3par', 'lg3pp'])
        m = m.merge(part, on=['game_id', f'{side}_team_id'], how='left')
    return _matchup(m).sort_values('_row').drop(columns='_row').reset_index(drop=True)


def attach_upcoming(X, path):
    """Add FEATURES to today's rows (home_id / away_id = ESPN team ids)."""
    up = upcoming_values(path)
    X = X.copy()
    for side in ('home', 'away'):
        ids = pd.to_numeric(X[f'{side}_id'], errors='coerce')
        for c in TEAM_COLS:
            X[f'{side}_{c}'] = ids.map(up[c]).values
    X['lg3par'], X['lg3pp'] = up['lg3par'].iloc[0], up['lg3pp'].iloc[0]
    return _matchup(X)


def blank(X):
    """FEATURES as NaN (data unavailable)."""
    X = X.copy()
    for c in FEATURES:
        X[c] = np.nan
    return X
