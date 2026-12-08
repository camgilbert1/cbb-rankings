"""
Our own NHL expected-goals (xG) model (started Dec 8 2026). Input: nhl_parsed/shots.parquet + games.parquet (NHLPull.py).

    python nhl/NHLxG.py backtest     train on earlier seasons, score later seasons (honest)

Shots modeled: unblocked attempts (shot on goal, missed, goal); shootouts and penalty shots dropped.
Rink coordinates are flipped so every shot attacks the net at (+89, 0). The attacking direction is taken from where
that team's shots land in that period (median x), which is sturdier than the feed's defending-side field.
"""

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.environ.get('LOCALAPPDATA', '.'), 'HoopPenguin', 'nhl_parsed')
UNBLOCKED = ('shot-on-goal', 'missed-shot', 'goal')
SHOT_TYPES = ['wrist', 'snap', 'slap', 'tip-in', 'backhand', 'deflected', 'wrap-around']
PREV_TYPES = ['faceoff', 'shot-on-goal', 'hit', 'blocked-shot', 'missed-shot', 'giveaway', 'takeaway', 'goal']
FEATURES = (['dist', 'angle', 'xn', 'yabs', 'own_sk', 'opp_sk', 'empty_net', 'score_diff', 'is_home', 'ot', 'period_secs',
             'prev_gap', 'prev_same_team', 'prev_dist', 'prev_speed', 'prev_xn', 'rebound', 'rush', 'angle_change']
            + [f'st_{t}' for t in SHOT_TYPES] + [f'pe_{t}' for t in PREV_TYPES])


def load():
    s = pd.read_parquet(os.path.join(ROOT, 'shots.parquet'))
    g = pd.read_parquet(os.path.join(ROOT, 'games.parquet'))
    return s.merge(g[['game_id', 'season', 'game_type', 'home_id', 'away_id']], on='game_id')


def features(s):
    """Unblocked shots with model features and the target 'goal'."""
    s = s[(s['period_type'] != 'SO') & s['situation'].notna()].copy()
    sit = s['situation'].astype(str).str.zfill(4)
    s = s[~sit.isin(['1010', '0101'])]                                   # penalty shots
    sit = s['situation'].astype(str).str.zfill(4)
    s = s.sort_values(['game_id', 'sort_order'])

    # running score before each event (goals only), from the shooter's side
    home_goal = ((s['event'] == 'goal') & (s['team_id'] == s['home_id'])).astype(int)
    away_goal = ((s['event'] == 'goal') & (s['team_id'] != s['home_id'])).astype(int)
    hs = home_goal.groupby(s['game_id']).cumsum() - home_goal
    as_ = away_goal.groupby(s['game_id']).cumsum() - away_goal

    s = s[s['event'].isin(UNBLOCKED) & s['x'].notna()].copy()
    hs, as_, sit = hs.loc[s.index], as_.loc[s.index], sit.loc[s.index]
    home = s['team_id'] == s['home_id']
    s['is_home'] = home.astype(int)
    s['score_diff'] = np.where(home, hs - as_, as_ - hs).clip(-3, 3)
    away_g, away_sk, home_sk, home_g = (sit.str[i].astype(int) for i in range(4))
    s['own_sk'] = np.where(home, home_sk, away_sk)
    s['opp_sk'] = np.where(home, away_sk, home_sk)
    s['empty_net'] = np.where(home, away_g == 0, home_g == 0).astype(int)
    s['ot'] = (s['period_type'] == 'OT').astype(int)
    s['period_secs'] = s['secs']

    # attack direction per game / period / team from the median x of that team's shots
    med = s.groupby(['game_id', 'period', 'team_id'])['x'].transform('median')
    flip = np.where(med >= 0, 1, -1)
    s['xn'] = s['x'] * flip
    yn = s['y'] * flip
    s['yabs'] = yn.abs()
    dx = 89 - s['xn']
    s['dist'] = np.hypot(dx, yn)
    s['angle'] = np.degrees(np.arctan2(yn.abs(), dx))                    # >90 = from behind the net

    # previous play (blocked shots are owned by the blocking team, so flip ownership there)
    pe = s['prev_event']
    prev_owner_same = s['prev_team_id'] == s['team_id']
    s['prev_same_team'] = np.where(pe == 'blocked-shot', ~prev_owner_same, prev_owner_same).astype(float)
    s.loc[pe.isna(), 'prev_same_team'] = np.nan
    px, py = s['prev_x'] * flip, s['prev_y'] * flip
    s['prev_xn'] = px
    s['prev_dist'] = np.hypot(s['xn'] - px, yn - py)
    s['prev_speed'] = s['prev_dist'] / s['prev_gap'].clip(lower=1)
    shot_prev = pe.isin(['shot-on-goal', 'missed-shot', 'blocked-shot'])
    s['rebound'] = (shot_prev & (s['prev_same_team'] == 1) & (s['prev_gap'] <= 3)).astype(int)
    s['rush'] = ((px < 25) & (s['prev_gap'] <= 4)).astype(int)            # prior play outside the offensive zone
    prev_angle = np.degrees(np.arctan2(py, 89 - px))
    s['angle_change'] = np.where(s['rebound'] == 1, (np.degrees(np.arctan2(yn, dx)) - prev_angle).abs(), 0.0)

    for t in SHOT_TYPES:
        s[f'st_{t}'] = (s['shot_type'] == t).astype(int)
    for t in PREV_TYPES:
        s[f'pe_{t}'] = (pe == t).astype(int)
    s['goal'] = (s['event'] == 'goal').astype(int)
    return s


def fit(train):
    import xgboost as xgb
    m = xgb.XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=20, eval_metric='logloss', n_jobs=4)
    m.fit(train[FEATURES], train['goal'])
    return m


def _report(name, y, p):
    from sklearn.metrics import log_loss, roc_auc_score
    print(f'  {name:<22} logloss {log_loss(y, p):.4f}  AUC {roc_auc_score(y, p):.4f}  '
          f'xG {p.sum():8.0f} vs goals {y.sum():6d} ({p.sum() / y.sum():.3f})', flush=True)


def backtest():
    from sklearn.linear_model import LogisticRegression
    s = features(load())
    print(f'{len(s)} unblocked shots, goal rate {s["goal"].mean():.4f}')
    tests = [(20242025, [20212022, 20222023, 20232024]),
             (20252026, [20212022, 20222023, 20232024, 20242025]),
             (20262027, [20212022, 20222023, 20232024, 20242025, 20252026])]
    for season, train_seasons in tests:
        tr, te = s[s['season'].isin(train_seasons)], s[s['season'] == season]
        y = te['goal'].values
        print(f'Test {season} (train {train_seasons[0]}..{train_seasons[-1]}), {len(te)} shots')
        _report('league avg rate', y, np.full(len(te), tr['goal'].mean()))
        base = ['dist', 'angle'] + [f'st_{t}' for t in SHOT_TYPES]
        lr = LogisticRegression(max_iter=2000).fit(tr[base], tr['goal'])
        _report('logistic dist/angle/type', y, lr.predict_proba(te[base])[:, 1])
        _report('xgboost full', y, fit(tr).predict_proba(te[FEATURES])[:, 1])


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    {'backtest': backtest}.get(sys.argv[1] if len(sys.argv) > 1 else '', lambda: print(__doc__))()
