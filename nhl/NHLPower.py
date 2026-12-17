"""
NHL power ratings (started Dec 10 2026): each team's expected goals for minus against per game, against a
league-average team on neutral ice, from the live game model (same fitted Poisson model and inputs that price games).

    goals for     = model goals with the team's own attack inputs and league-average opponent inputs
    goals against = model goals with league-average attack inputs and the team's defence-side inputs + its usual goalie
    rating        = goals for - goals against      (neutral ice: home = 0.5; no back-to-backs)

Inputs are each team's CURRENT state: a made-up slate for tomorrow (every team home once and away once) is run through
the same feature builder as real games (NHLRatings.frame + today's lineups and injuries); only the team's own side of
those rows is used, never the made-up opponent. Usual goalie = average rating of the team's last 10 starters.
Also stored: record, this-season goal and expected-goal (xG) differential per game. Our backtests found chances (xG)
predict future games better than past goals (Dec 10 2026: adding more weight on results changed log loss by <0.0003),
so the rating leans on xG; the site shows goal differential beside it.

Written to nhl_parsed/power.parquet by NHLPredict at the first (full-update) run of each day.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import NHLRatings as R  # noqa: E402
import NHLLineup as LU  # noqa: E402

POWER = os.path.join(R.ROOT, 'power.parquet')
OWN = ['l_r_xgf', 'l_r_gf', 'l_s_xgf', 'w_s_xgf', 'rel_v_prod', 'rel_v_tg', 'rel_v_on', 'rel_v_pp', 'cl_share', 'f_xgd', 'p_off']
OPP = ['l_o_xga', 'l_o_ga', 'l_os_xga', 'w_os_xga', 'o_rel_v_prod', 'o_rel_v_tg', 'o_rel_v_on', 'o_rel_v_pk', 'goalie_rating', 'o_cl_share', 'o_f_xgd', 'o_p_def']


def build(model, out_players=()):
    """Compute and save today's power ratings with the fitted game model. Returns the table."""
    coef = dict(zip(R.MODEL, model.coef_))
    missing = [c for c in R.MODEL if c not in OWN + OPP + ['home', 'b2b', 'o_b2b']]
    if missing:
        raise ValueError(f'power ratings: model inputs not mapped to a side: {missing}')
    G = pd.read_parquet(os.path.join(R.ROOT, 'games.parquet'))
    season = G['season'].max()
    cur = G[(G['season'] == season) & (G['game_type'] == 2)]
    teams = sorted(set(cur['home_id']) | set(cur['away_id']))
    abbr = {**dict(zip(G['home_id'], G['home_abbrev'])), **dict(zip(G['away_id'], G['away_abbrev']))}
    day = (pd.Timestamp(cur['game_date'].max()) + pd.Timedelta(days=1)).date().isoformat()
    up = pd.DataFrame([{'game_id': 9_000_000_000 + i, 'season': season, 'game_type': 2, 'game_date': day,
                        'home_id': h, 'away_id': teams[(i + 1) % len(teams)]} for i, h in enumerate(teams)])
    R.UPCOMING = up
    try:
        d = R.frame(R.HALFLIFE)          # same ratings as the game model (NHLPredict)
    finally:
        R.UPCOMING = None
    rows = LU.attach(d[d['game_id'].isin(up['game_id'])].copy(), LU.upcoming_features(up, out_players))
    # usual goalie: average pre-game rating of the team's last 10 starters this season
    gl = pd.read_parquet(os.path.join(R.ROOT, 'goalies.parquet'))
    gl = gl[gl['starter'] & gl['game_id'].isin(cur['game_id'])]
    gl = gl.merge(R.goalie_ratings()[['game_id', 'goalie_id', 'goalie_rating']], on=['game_id', 'goalie_id'], how='left')
    last10 = gl.sort_values('game_id').groupby('team_id').tail(10)
    g_rate = last10.groupby('team_id')['goalie_rating'].mean().fillna(0.0)
    g_name = last10.groupby('team_id')['name'].agg(lambda s: s.value_counts().index[0])
    own = rows.groupby('team_id')[OWN[:]].mean()
    opp = rows.groupby('opp_id')[[c for c in OPP if c != 'goalie_rating']].mean()
    opp['goalie_rating'] = g_rate.reindex(opp.index).fillna(0.0)
    avg_own, avg_opp = own.mean(), opp.mean()

    def goals(o, p):
        return float(np.exp(model.intercept_ + coef['home'] * 0.5 + sum(coef[c] * o[c] for c in OWN) + sum(coef[c] * p[c] for c in OPP)))

    tg = R.team_games(shooter_adj=False)          # site shows plain xG differential
    tg = tg[tg['game_id'].isin(cur['game_id']) & tg['gf'].notna()]
    per = tg.groupby('team_id').agg(gf_pg=('gf', 'mean'), ga_pg=('ga', 'mean'), xgf_pg=('xgf', 'mean'), xga_pg=('xga', 'mean'))
    rec = {}
    for g in cur[cur['home_score'].notna()].itertuples():
        ot = g.last_period_type in ('OT', 'SO')
        for tid, me, them in ((g.home_id, g.home_score, g.away_score), (g.away_id, g.away_score, g.home_score)):
            r = rec.setdefault(tid, [0, 0, 0])
            r[0 if me > them else 2 if ot else 1] += 1
    out = []
    for t in teams:
        if t not in own.index or t not in opp.index:
            continue
        gf, ga = goals(own.loc[t], avg_opp), goals(avg_own, opp.loc[t])
        w, l, otl = rec.get(t, [0, 0, 0])
        p = per.loc[t] if t in per.index else None
        out.append({'team_id': int(t), 'abbr': abbr[t], 'rating': gf - ga, 'gf': gf, 'ga': ga,
                    'goalie': g_name.get(t), 'goalie_rating': float(g_rate.get(t, 0.0)), 'w': w, 'l': l, 'otl': otl, 'pts': 2 * w + otl,
                    'gd': None if p is None else float(p.gf_pg - p.ga_pg), 'xgd': None if p is None else float(p.xgf_pg - p.xga_pg),
                    'as_of': str(cur.loc[cur['home_score'].notna(), 'game_date'].max())})
    df = pd.DataFrame(out).sort_values('rating', ascending=False).reset_index(drop=True)
    df.to_parquet(POWER, index=False)
    print(f'  power ratings: {len(df)} teams (top {df.abbr.iloc[0]} {df.rating.iloc[0]:+.2f}, bottom {df.abbr.iloc[-1]} {df.rating.iloc[-1]:+.2f})')
    return df
