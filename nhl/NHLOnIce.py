"""
On-ice player numbers from NHL shift charts (started Dec 8 2026): who was on the ice for every shot.

    python nhl/NHLOnIce.py build     shift charts + shots -> nhl_parsed/onice.parquet (one row per skater per game)

Per skater per game, at 5-on-5 only (both goalies in, five skaters each, so power plays don't distort it):
    toi5   minutes on the ice
    xgf5   our xG for his team while he was on the ice      xga5   xG against while he was on the ice
    tm_toi5 / tm_xgf5 / tm_xga5   the team's 5-on-5 totals that game (for on-ice vs off-ice comparisons)
A shot counts for a player if his shift started before the shot and ended at or after it (same period).
Special teams (added Dec 8 2026, model v4.3): power play = both goalies in and more skaters than the opponent.
    toi_pp / xgf_pp   his power-play minutes and his team's xG while he was on the ice for them
    toi_pk / xga_pk   his penalty-kill minutes and the xG against while he was on the ice
    tm_toi_pp / tm_xgf_pp / tm_toi_pk / tm_xga_pk   the team's totals that game
Goalies are identified from the box scores and left out.
"""

import glob
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.environ.get('LOCALAPPDATA', '.'), 'HoopPenguin')
RAW = os.path.join(ROOT, 'nhl_raw')
PARSED = os.path.join(ROOT, 'nhl_parsed')


def _secs(t):
    m, s = (t or '0:0').split(':')
    return int(m) * 60 + int(s)


def build(merge=False):
    """merge=True: only the shift charts present replace their games in the existing onice.parquet."""
    sys.path.insert(0, os.path.dirname(__file__))
    import NHLxG as X
    games = pd.read_parquet(os.path.join(PARSED, 'games.parquet'), columns=['game_id', 'home_id', 'away_id'])
    goalie_ids = set(pd.read_parquet(os.path.join(PARSED, 'goalies.parquet'))['goalie_id'])
    sx = pd.read_parquet(os.path.join(PARSED, 'shot_xg.parquet'))
    f = X.features(X.load())[['game_id', 'event_id', 'own_sk', 'opp_sk', 'empty_net', 'period', 'secs']]
    sh = sx.merge(f, on=['game_id', 'event_id', 'empty_net'])
    sh = sh[(sh['empty_net'] == 0) & (sh['period_type'] != 'SO')]
    st_by_game = dict(tuple(sh.groupby('game_id')))     # all strengths, for power plays (state from the shift charts)
    sh = sh[(sh['own_sk'] == 5) & (sh['opp_sk'] == 5)]
    sh_by_game = dict(tuple(sh.groupby('game_id')))
    out = []
    files = sorted(glob.glob(os.path.join(RAW, '*_shifts.json.gz')))
    for n, fpath in enumerate(files, 1):
        gid = int(os.path.basename(fpath).split('_')[0])
        with gzip.open(fpath, 'rt', encoding='utf-8') as fh:
            data = json.load(fh)
        rows = [(d['playerId'], d['teamId'], d['period'], _secs(d['startTime']), _secs(d['endTime']))
                for d in data if d.get('typeCode') == 517 and d.get('startTime') and d.get('endTime')]
        if not rows:
            continue
        sf = pd.DataFrame(rows, columns=['player_id', 'team_id', 'period', 'start', 'end'])
        sf = sf[(sf['end'] > sf['start']) & (sf['period'] <= 4)]
        skaters = sf[~sf['player_id'].isin(goalie_ids)]
        goalies = sf[sf['player_id'].isin(goalie_ids)]
        teams = sorted(sf['team_id'].unique())
        if len(teams) != 2:
            continue
        # per second of each period: skaters on ice per team, goalie in net per team
        nper = int(sf['period'].max())
        T = 1200 * nper + 1
        cnt = {t: np.zeros(T, int) for t in teams}
        gin = {t: np.zeros(T, bool) for t in teams}
        for frame, arr, is_g in ((skaters, cnt, False), (goalies, gin, True)):
            for t, p, a, b in frame[['team_id', 'period', 'start', 'end']].itertuples(index=False):
                lo, hi = (p - 1) * 1200 + a, (p - 1) * 1200 + b
                if is_g:
                    arr[t][lo:hi] = True
                else:
                    arr[t][lo:hi] += 1
        five = (cnt[teams[0]] == 5) & (cnt[teams[1]] == 5) & gin[teams[0]] & gin[teams[1]]
        cum = np.concatenate([[0], np.cumsum(five)])
        lo = (skaters['period'].values - 1) * 1200 + skaters['start'].values
        hi = (skaters['period'].values - 1) * 1200 + skaters['end'].values
        skaters = skaters.assign(toi5=(cum[hi] - cum[lo]) / 60.0, lo=lo, hi=hi)
        g_sh = sh_by_game.get(gid)
        xgf = np.zeros(len(skaters)); xga = np.zeros(len(skaters))
        tm = {t: [five.sum() / 60.0, 0.0, 0.0] for t in teams}
        if g_sh is not None:
            st = ((g_sh['period'].values - 1) * 1200 + g_sh['secs'].values)
            for t_shot, team, x in zip(st, g_sh['team_id'].values, g_sh['xg'].values):
                on = (skaters['lo'].values < t_shot) & (skaters['hi'].values >= t_shot)
                mine = skaters['team_id'].values == team
                xgf[on & mine] += x
                xga[on & ~mine] += x
                if team in tm:
                    tm[team][1] += x
                    for o in teams:
                        if o != team:
                            tm[o][2] += x
        skaters = skaters.assign(xgf5=xgf, xga5=xga)
        # special teams
        A, B = teams
        opp = {A: B, B: A}
        both = gin[A] & gin[B]
        pp = {A: both & (cnt[A] > cnt[B]) & (cnt[B] >= 3), B: both & (cnt[B] > cnt[A]) & (cnt[A] >= 3)}
        cpp = {t: np.concatenate([[0], np.cumsum(pp[t])]) for t in teams}
        tmv, lov, hiv = skaters['team_id'].values, skaters['lo'].values, skaters['hi'].values
        toi_pp = np.array([cpp[t][h] - cpp[t][l] for t, l, h in zip(tmv, lov, hiv)]) / 60.0
        toi_pk = np.array([cpp[opp[t]][h] - cpp[opp[t]][l] for t, l, h in zip(tmv, lov, hiv)]) / 60.0
        xgf_pp = np.zeros(len(skaters)); xga_pk = np.zeros(len(skaters)); txpp = {A: 0.0, B: 0.0}
        g_st = st_by_game.get(gid)
        if g_st is not None:
            for t_shot, team, x in zip((g_st['period'].values - 1) * 1200 + g_st['secs'].values, g_st['team_id'].values, g_st['xg'].values):
                if team not in pp or t_shot >= T or not pp[team][t_shot]:
                    continue
                on = (lov < t_shot) & (hiv >= t_shot)
                xgf_pp[on & (tmv == team)] += x
                xga_pk[on & (tmv != team)] += x
                txpp[team] += x
        skaters = skaters.assign(toi_pp=toi_pp, xgf_pp=xgf_pp, toi_pk=toi_pk, xga_pk=xga_pk)
        agg = skaters.groupby(['player_id', 'team_id'])[['toi5', 'xgf5', 'xga5', 'toi_pp', 'xgf_pp', 'toi_pk', 'xga_pk']].sum().reset_index()
        agg['game_id'] = gid
        agg['tm_toi5'] = agg['team_id'].map(lambda t: tm[t][0])
        agg['tm_xgf5'] = agg['team_id'].map(lambda t: tm[t][1])
        agg['tm_xga5'] = agg['team_id'].map(lambda t: tm[t][2])
        agg['tm_toi_pp'] = agg['team_id'].map({t: pp[t].sum() / 60.0 for t in teams})
        agg['tm_xgf_pp'] = agg['team_id'].map(txpp)
        agg['tm_toi_pk'] = agg['team_id'].map({t: pp[opp[t]].sum() / 60.0 for t in teams})
        agg['tm_xga_pk'] = agg['team_id'].map({t: txpp[opp[t]] for t in teams})
        out.append(agg)
        if n % 1000 == 0:
            print(f'  {n}/{len(files)}', flush=True)
    o = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    path = os.path.join(PARSED, 'onice.parquet')
    if merge and os.path.exists(path):
        old = pd.read_parquet(path)
        o = pd.concat([old[~old['game_id'].isin(o['game_id'])], o], ignore_index=True) if len(o) else old
    o.to_parquet(path, index=False)
    print(f'onice: {len(o)} rows from {o["game_id"].nunique()} games')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    {'build': build}.get(sys.argv[1] if len(sys.argv) > 1 else '', lambda: print(__doc__))()
