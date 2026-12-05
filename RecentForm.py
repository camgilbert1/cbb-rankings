"""
Recent-form features for v3's total (added Dec 5 2026), used by the KenPom total correction (ModelV3.fit_kp_fix).

For each team before each game (this season's earlier games only, from the box-score feed's team_game_stats):
the average of its last N games minus its season-to-date average (both strictly before the game; 3+ games needed),
for pace (possessions per 40 minutes), points scored per 100 possessions, points allowed per 100 possessions and
game points per 40 minutes. Missing (fewer than 3 games, or data unavailable) = 0, i.e. "no change in form".

    h_pace_dev, a_pace_dev, h_oe_dev, a_oe_dev, h_de_dev, a_de_dev, pace_dev_sum, pts_dev_sum

Honest backtest (train 2 seasons; test 2025-26 / 2024-25), full-game total RMSE, N = 5 in the KenPom correction:
    17.156 / 16.492 -> 17.149 / 16.464 (pooled 16.827 -> 16.810). N = 8 and adding it to the box total model were worse.
"""

import numpy as np
import pandas as pd

N = 5
MIN_GAMES = 3
STATS = ['pace', 'oe', 'de', 'pts']
FEATURES = ['h_pace_dev', 'a_pace_dev', 'h_oe_dev', 'a_oe_dev', 'h_de_dev', 'a_de_dev', 'pace_dev_sum', 'pts_dev_sum']


def _load(path):
    t = pd.read_parquet(path).dropna(subset=['possessions', 'score', 'opponent_score', 'minutes'])
    t = t[(t['possessions'] > 0) & (t['minutes'] > 0)].copy()
    t['game_date'] = pd.to_datetime(t['game_date'])
    t['pace'] = t['possessions'] * 200 / t['minutes']          # team minutes: 200 in regulation
    t['oe'] = 100 * t['score'] / t['possessions']
    t['de'] = 100 * t['opponent_score'] / t['possessions']
    t['pts'] = (t['score'] + t['opponent_score']) * 200 / t['minutes']
    return t.sort_values(['team_id', 'game_date', 'game_id'])


def team_values(path):
    """Per (game_id, team_id): last-N minus season-to-date averages, from games before this one."""
    t, out = _load(path), []
    for tid, g in t.groupby('team_id', sort=False):
        s = g[STATS]
        rec = s.shift(1).rolling(N, min_periods=MIN_GAMES).mean()
        sea = s.shift(1).expanding(min_periods=MIN_GAMES).mean()
        d = (rec - sea).add_suffix('_dev')
        d['game_id'], d['team_id'] = g['game_id'].values, tid
        out.append(d)
    return pd.concat(out).drop_duplicates(['game_id', 'team_id'])


def upcoming_values(path):
    """{team_id: deviations for the team's next game} from all of this season's games so far."""
    t, rows = _load(path), {}
    for tid, g in t.groupby('team_id', sort=False):
        if len(g) < MIN_GAMES:
            continue
        rows[tid] = (g[STATS].tail(N).mean() - g[STATS].mean()).add_suffix('_dev')
    return pd.DataFrame(rows).T


def _matchup(m):
    m['pace_dev_sum'] = m['h_pace_dev'] + m['a_pace_dev']
    m['pts_dev_sum'] = m['h_pts_dev'] + m['a_pts_dev']
    m = m.drop(columns=['h_pts_dev', 'a_pts_dev'])
    m[FEATURES] = m[FEATURES].fillna(0.0)
    return m


def attach(m, paths):
    """Add FEATURES to a v3 training frame (needs game_id, home_team_id, away_team_id). paths: {season: path}."""
    v = pd.concat([team_values(p) for p in paths.values()]).drop_duplicates(['game_id', 'team_id'])
    m = m.drop(columns=[c for c in FEATURES if c in m.columns]).copy()
    m['_row'] = np.arange(len(m))
    for side, p in (('home', 'h'), ('away', 'a')):
        part = v.rename(columns={f'{c}_dev': f'{p}_{c}_dev' for c in STATS}).rename(columns={'team_id': f'{side}_team_id'})
        m = m.merge(part, on=['game_id', f'{side}_team_id'], how='left')
    return _matchup(m).sort_values('_row').drop(columns='_row').reset_index(drop=True)


def attach_upcoming(X, path):
    """Add FEATURES to today's rows (home_id / away_id = ESPN team ids)."""
    up = upcoming_values(path)
    X = X.copy()
    for side, p in (('home', 'h'), ('away', 'a')):
        ids = pd.to_numeric(X[f'{side}_id'], errors='coerce')
        for c in STATS:
            X[f'{p}_{c}_dev'] = ids.map(up[f'{c}_dev']).values if len(up) else np.nan
    return _matchup(X)


def blank(X):
    """FEATURES as 0 (data unavailable: no change in form)."""
    X = X.copy()
    for c in FEATURES:
        X[c] = 0.0
    return X
