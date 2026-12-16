"""
Player impact ratings from 5-on-5 shift data (model v4.7, Dec 2026).

    python nhl/NHLPlayers.py stints     shift charts in nhl_raw -> nhl_parsed/stints.parquet (new games only)
    python nhl/NHLPlayers.py ratings    refresh the monthly ratings cache and print the current top players

Stints: stretches of a game where the same 10 skaters are on the ice at 5-on-5 (both goalies in), with the
duration and our xG for each side. Ratings: ridge regression of xG per 60 on who was on the ice (RAPM), so each
skater gets an offense number (xG/60 his team adds) and a defense number (xG/60 his team allows), separated from
teammates and opponents. Last 3 years of stints, weighted by duration and a 2-year half-life, ridge alpha 60000
(in seconds of ice time), pulled toward average.

Honest history: games in month M use ratings fit only on stints before the first day of M (cached in
player_ratings.parquet). Tonight's games use a fit on every stint so far.

Game inputs (NHLLineup): lineup offense = sum over dressed skaters of offense x his expected 5-on-5 minutes / 60
(p_off, xG per game above average), lineup defense likewise (p_def). Model: own p_off and the opponent's p_def.
Over/under: lineup chaos = both teams' p_off + p_def.
Dec 15 2026 walk-forward backtest: goal deviance 1.0622 -> 1.0601 (better in all 4 seasons), win log loss
0.6660 -> 0.6650 (all 3); with chaos in the over/under calibration, O/U log loss 0.6919 -> 0.6906 (both seasons).
"""

import glob
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import NHLRatings as R  # noqa: E402

PARSED = R.ROOT
RAW = os.path.join(os.path.dirname(PARSED), 'nhl_raw')
STINTS = os.path.join(PARSED, 'stints.parquet')
RATINGS = os.path.join(PARSED, 'player_ratings.parquet')
ALPHA = 60000.0
HALFLIFE_DAYS = 730.0
WINDOW_DAYS = 3 * 365
TOI_HL = 10                 # expected 5-on-5 minutes: decayed average over his recent games
FIRST_MONTH = '2022-10-01'
HC, AC = [f'h{i}' for i in range(5)], [f'a{i}' for i in range(5)]


def _secs(t):
    m, s = (t or '0:0').split(':')
    return int(m) * 60 + int(s)


def build_stints(merge=True):
    """Stints for every shift chart in nhl_raw not yet in stints.parquet (merge=False rebuilds from scratch)."""
    import NHLxG as X
    old = pd.read_parquet(STINTS) if merge and os.path.exists(STINTS) else None
    have = set(old['game_id']) if old is not None else set()
    games = pd.read_parquet(os.path.join(PARSED, 'games.parquet'), columns=['game_id', 'home_id', 'away_id']).set_index('game_id')
    files = [f for f in sorted(glob.glob(os.path.join(RAW, '*_shifts.json.gz')))
             if int(os.path.basename(f).split('_')[0]) not in have and int(os.path.basename(f).split('_')[0]) in games.index]
    if not files:
        print('Stints: no new games')
        return
    goalie_ids = set(pd.read_parquet(os.path.join(PARSED, 'goalies.parquet'))['goalie_id'])
    sx = pd.read_parquet(os.path.join(PARSED, 'shot_xg.parquet'))
    f = X.features(X.load())[['game_id', 'event_id', 'own_sk', 'opp_sk', 'empty_net', 'period', 'secs']]
    sh = sx.merge(f, on=['game_id', 'event_id', 'empty_net'])
    sh = sh[(sh['empty_net'] == 0) & (sh['period_type'] != 'SO') & (sh['own_sk'] == 5) & (sh['opp_sk'] == 5)]
    sh = sh.assign(t=(sh['period'] - 1) * 1200 + sh['secs'])
    by_game = dict(tuple(sh.groupby('game_id')))
    out = []
    for fp in files:
        gid = int(os.path.basename(fp).split('_')[0])
        hid, aid = games.loc[gid, 'home_id'], games.loc[gid, 'away_id']
        with gzip.open(fp, 'rt', encoding='utf-8') as fh:
            data = json.load(fh)
        rows = [(d['playerId'], d['teamId'], d['period'], _secs(d['startTime']), _secs(d['endTime'])) for d in data
                if d.get('typeCode') == 517 and d.get('startTime') and d.get('endTime')]
        if not rows:
            continue
        sf = pd.DataFrame(rows, columns=['pid', 'tid', 'per', 'a', 'b'])
        sf = sf[(sf['b'] > sf['a']) & (sf['per'] <= 4) & sf['tid'].isin([hid, aid])]
        sf = sf.assign(lo=(sf['per'] - 1) * 1200 + sf['a'], hi=(sf['per'] - 1) * 1200 + sf['b'])
        isg = sf['pid'].isin(goalie_ids)
        sk, gk = sf[~isg], sf[isg]
        cuts = np.unique(np.concatenate([sf['lo'].values, sf['hi'].values]))
        gs = by_game.get(gid)
        st, stt, sxg = (gs['t'].values, gs['team_id'].values, gs['xg'].values) if gs is not None else (np.array([]),) * 3
        sklo, skhi, skp, skt = sk['lo'].values, sk['hi'].values, sk['pid'].values, sk['tid'].values
        glo, ghi, gt = gk['lo'].values, gk['hi'].values, gk['tid'].values
        for a, b in zip(cuts[:-1], cuts[1:]):
            on = (sklo <= a) & (skhi >= b)
            hp, ap = skp[on & (skt == hid)], skp[on & (skt == aid)]
            if len(hp) != 5 or len(ap) != 5:
                continue
            if len(set(gt[(glo <= a) & (ghi >= b)])) != 2:       # both goalies in
                continue
            m = (st > a) & (st <= b)
            out.append((gid, b - a, float(sxg[m & (stt == hid)].sum()), float(sxg[m & (stt == aid)].sum()), *sorted(hp), *sorted(ap)))
    new = pd.DataFrame(out, columns=['game_id', 'dur', 'xg_h', 'xg_a'] + HC + AC)
    S = pd.concat([old, new], ignore_index=True) if old is not None else new
    S.to_parquet(STINTS, index=False)
    print(f'Stints: {new["game_id"].nunique()} new games, {len(new)} stints ({len(S)} saved)')


def _load_stints():
    S = pd.read_parquet(STINTS)
    g = pd.read_parquet(os.path.join(PARSED, 'games.parquet'), columns=['game_id', 'game_date'])
    S = S.merge(g, on='game_id')
    S = S[S['dur'] >= 1].reset_index(drop=True)
    S['gd'] = pd.to_datetime(S['game_date'])
    return S


def _fit(S, asof):
    """Ratings from stints before `asof` (Timestamp). Returns player_id, off, deff."""
    import scipy.sparse as sp
    from sklearn.linear_model import Ridge
    S = S[(S['gd'] < asof) & (S['gd'] >= asof - pd.Timedelta(days=WINDOW_DAYS))]
    pl = np.unique(S[HC + AC].values.ravel())
    idx = pd.Series(np.arange(len(pl)), index=pl)
    n, k = len(pl), len(S)
    H, A = idx.reindex(S[HC].values.ravel()).values.reshape(k, 5), idx.reindex(S[AC].values.ravel()).values.reshape(k, 5)
    r = np.repeat(np.arange(k), 5)
    shape = (k, 2 * n + 1)
    Xh = sp.csr_matrix((np.ones(10 * k), (np.concatenate([r, r]), np.concatenate([H.ravel(), n + A.ravel()]))), shape=shape)
    Xh = Xh + sp.csr_matrix((np.ones(k), (np.arange(k), np.full(k, 2 * n))), shape=shape)     # home-offense flag
    Xa = sp.csr_matrix((np.ones(10 * k), (np.concatenate([r, r]), np.concatenate([A.ravel(), n + H.ravel()]))), shape=shape)
    dur = S['dur'].values
    age = (np.datetime64(asof) - S['gd'].values) / np.timedelta64(1, 'D')
    w = dur * 0.5 ** (age / HALFLIFE_DAYS)
    y = np.concatenate([S['xg_h'].values, S['xg_a'].values]) / np.concatenate([dur, dur]) * 3600
    c = Ridge(alpha=ALPHA, solver='sparse_cg', max_iter=300, tol=1e-4).fit(
        sp.vstack([Xh, Xa]).tocsr(), y, sample_weight=np.concatenate([w, w])).coef_
    return pd.DataFrame({'player_id': pl, 'off': c[:n], 'deff': c[n:2 * n]})


def monthly_ratings():
    """Cached ratings per month (valid_from = first day of the month, fit on earlier stints). Fits missing months."""
    if not os.path.exists(STINTS):
        return None
    old = pd.read_parquet(RATINGS) if os.path.exists(RATINGS) else pd.DataFrame(columns=['valid_from', 'player_id', 'off', 'deff'])
    now = pd.Timestamp.now(tz='UTC').tz_localize(None).normalize()
    months = pd.date_range(FIRST_MONTH, now, freq='MS')
    done = set(pd.to_datetime(old['valid_from'])) if len(old) else set()
    todo = [m for m in months if m not in done]
    if todo:
        S = _load_stints()
        new = [_fit(S, m).assign(valid_from=m) for m in todo]
        old = pd.concat([old] + new, ignore_index=True) if len(old) else pd.concat(new, ignore_index=True)
        old['valid_from'] = pd.to_datetime(old['valid_from'])
        old.to_parquet(RATINGS, index=False)
        print(f'Player ratings: fit {len(todo)} month(s)')
    old['valid_from'] = pd.to_datetime(old['valid_from'])
    return old


def _toi(include_current=False):
    o = pd.read_parquet(os.path.join(PARSED, 'onice.parquet'), columns=['game_id', 'player_id', 'toi5'])
    g = pd.read_parquet(os.path.join(PARSED, 'games.parquet'), columns=['game_id', 'game_date'])
    o = o.merge(g, on='game_id').sort_values(['game_date', 'game_id'])
    sh = (lambda c: c.ewm(halflife=TOI_HL, min_periods=1).mean()) if include_current else \
         (lambda c: c.shift(1).ewm(halflife=TOI_HL, min_periods=1).mean())
    o['toi_pre'] = o.groupby('player_id')['toi5'].transform(sh)
    return o


def game_values(s):
    """s: skaters (game_id, team_id, player_id, pos, game_date). Per (game_id, team_id): p_off, p_def, using the
    ratings valid that month and each skater's expected 5-on-5 minutes before the game."""
    rt = monthly_ratings()
    if rt is None:
        return pd.DataFrame(columns=['game_id', 'team_id', 'p_off', 'p_def'])
    o = _toi()
    z = s[['game_id', 'team_id', 'player_id', 'pos', 'game_date']].merge(o[['game_id', 'player_id', 'toi_pre']], on=['game_id', 'player_id'], how='left')
    z['toi_pre'] = z['toi_pre'].fillna(pd.Series(np.where(z['pos'] == 'D', 16.0, 11.0), index=z.index))
    z['valid_from'] = pd.to_datetime(z['game_date']).dt.to_period('M').dt.to_timestamp()
    z = z.merge(rt, on=['valid_from', 'player_id'], how='left')
    covered = z.groupby(['game_id', 'team_id'])['off'].transform(lambda c: c.notna().any())
    z[['off', 'deff']] = z[['off', 'deff']].fillna(0.0)
    z['p_off'], z['p_def'] = z['off'] * z['toi_pre'] / 60, z['deff'] * z['toi_pre'] / 60
    out = z[covered].groupby(['game_id', 'team_id'])[['p_off', 'p_def']].sum().reset_index()
    return out


def current_values(s):
    """Per player: (p_off, p_def) contribution tonight, from a fit on every stint so far and his minutes so far."""
    if not os.path.exists(STINTS):
        return pd.DataFrame(columns=['p_off', 'p_def'])
    rt = _fit(_load_stints(), pd.Timestamp.now(tz='UTC').tz_localize(None).normalize() + pd.Timedelta(days=1)).set_index('player_id')
    o = _toi(include_current=True).groupby('player_id')['toi_pre'].last()
    last = s.groupby('player_id').tail(1).set_index('player_id')
    toi = o.reindex(last.index)
    toi = toi.fillna(pd.Series(np.where(last['pos'] == 'D', 16.0, 11.0), index=last.index))
    off, deff = rt['off'].reindex(last.index).fillna(0.0), rt['deff'].reindex(last.index).fillna(0.0)
    return pd.DataFrame({'p_off': off * toi / 60, 'p_def': deff * toi / 60})


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'stints':
        build_stints(merge=True)
    elif cmd == 'ratings':
        rt = monthly_ratings()
        print(rt.groupby('valid_from').size().tail(3))
    else:
        print(__doc__)
