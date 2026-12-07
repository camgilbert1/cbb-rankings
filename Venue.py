"""
Venue scoring effect for v3's total (added Dec 7 2026), used by the KenPom total correction (ModelV3.fit_kp_fix).

Some gyms run high or low. For each game: the average amount earlier games at the same venue (home gyms and
neutral sites alike) beat the pregame total estimate, shrunk toward 0 for venues with few games:

    venue_tot = sum(residuals before this date) / (n + K),  residual = actual total - mean(KenPom formula, box total est)

Only games on earlier dates count, so it never sees the game it predicts. Venue names come from the box-score
feed's games files (training) and ESPN's scoreboard (today's games); they match. Unknown venue = 0.

Honest backtest (train 2 seasons; test 2025-26 / 2024-25), full-game total RMSE, K = 25 in the KenPom correction:
    17.138 / 16.458 -> 17.111 / 16.440 (pooled 16.801 -> 16.779). K = 10 / 50 gave the same; netting out the home
    team's own road-game residual didn't help.
"""

import numpy as np
import pandas as pd

K = 25
FEATURES = ['venue_tot']


def _residuals(df):
    """actual total - pregame estimate (average of the KenPom formula and the box-score estimate)."""
    est = df[['kp_total_est', 'box_total_est']].mean(axis=1)
    return df['total'] - est


def attach(df, games):
    """Add venue_tot to a v3 training frame (needs game_id, game_date, total, kp_total_est, box_total_est).
    games: box-score feed games rows (game_id, venue) for the training seasons."""
    v = games[['game_id', 'venue']].copy()
    v['game_id'] = pd.to_numeric(v['game_id'], errors='coerce')
    v = v.dropna(subset=['game_id', 'venue']).drop_duplicates('game_id')
    d = df.drop(columns=[c for c in FEATURES + ['venue'] if c in df.columns]).copy()
    d['_row'] = np.arange(len(d))
    d['_gid'] = pd.to_numeric(d['game_id'], errors='coerce')
    d = d.merge(v.rename(columns={'game_id': '_gid'}), on='_gid', how='left')
    d['_gd'] = pd.to_datetime(d['game_date'])
    x = pd.DataFrame({'venue': d['venue'], '_gd': d['_gd'], 'r': _residuals(d)})
    day = (x.dropna(subset=['venue', 'r']).groupby(['venue', '_gd'])['r'].agg(['sum', 'count'])
           .reset_index().sort_values(['venue', '_gd']))
    day['cs'] = day.groupby('venue')['sum'].cumsum() - day['sum']        # strictly earlier dates
    day['cn'] = day.groupby('venue')['count'].cumsum() - day['count']
    day['venue_tot'] = day['cs'] / (day['cn'] + K)
    d = d.merge(day[['venue', '_gd', 'venue_tot']], on=['venue', '_gd'], how='left')
    d['venue_tot'] = d['venue_tot'].fillna(0.0)
    return d.sort_values('_row').drop(columns=['_row', '_gid', '_gd']).reset_index(drop=True)


def upcoming_values(df):
    """{venue: shrunk mean residual over all games so far} from an attached training frame."""
    x = pd.DataFrame({'venue': df['venue'], 'r': _residuals(df)}).dropna()
    g = x.groupby('venue')['r'].agg(['sum', 'count'])
    return (g['sum'] / (g['count'] + K)).to_dict()


def attach_upcoming(X, values):
    """Add venue_tot to today's rows (column 'venue' = ESPN venue name; missing -> 0)."""
    X = X.copy()
    X['venue_tot'] = X['venue'].map(values).fillna(0.0).astype(float) if 'venue' in X.columns else 0.0
    return X


def blank(X):
    """venue_tot = 0 (data unavailable: no venue effect)."""
    X = X.copy()
    X['venue_tot'] = 0.0
    return X
