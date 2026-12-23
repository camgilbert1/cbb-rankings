"""
Lineup strength for NHL games (started Dec 8 2026): who actually dressed, valued from past box scores.

    python nhl/NHLLineup.py build     raw box scores -> nhl_parsed/skaters.parquet (one row per skater per game)

Why: team ratings describe the players who produced them. When stars return (Barkov, Nov 2026) or go out, the
ratings lag for weeks. Each skater gets a pregame value from his own earlier games (any team):
    value = expected contribution per game = shrunk rate per 60 min x his recent ice time per game
and a team's lineup strength is the sum over the skaters who dress. The model feature is tonight's lineup strength
minus the team's recent average lineup strength (same decay as the team ratings), i.e. "how much stronger or weaker
than the group the rating was built on".
"""

import glob
import gzip
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.environ.get('LOCALAPPDATA', '.'), 'HoopPenguin')
RAW = os.path.join(ROOT, 'nhl_raw')
PARSED = os.path.join(ROOT, 'nhl_parsed')


def _mins(t):
    m, s = (t or '0:0').split(':')
    return int(m) + int(s) / 60


def build(merge=False):
    """Raw box scores -> skaters.parquet. merge=True: only the raw games present replace their rows in the existing file."""
    rows = []
    files = sorted(glob.glob(os.path.join(RAW, '*_box.json.gz')))
    for n, f in enumerate(files, 1):
        with gzip.open(f, 'rt', encoding='utf-8') as fh:
            b = json.load(fh)
        gid = b['id']
        for side in ('homeTeam', 'awayTeam'):
            team = b[side]['id']
            for pos in ('forwards', 'defense'):
                for p in b.get('playerByGameStats', {}).get(side, {}).get(pos, []):
                    rows.append({'game_id': gid, 'team_id': team, 'player_id': p['playerId'], 'name': (p.get('name') or {}).get('default'),
                                 'pos': 'D' if pos == 'defense' else 'F',
                                 'toi': _mins(p.get('toi')), 'goals': p.get('goals', 0), 'assists': p.get('assists', 0),
                                 'sog': p.get('sog', 0), 'plus_minus': p.get('plusMinus', 0),
                                 'blocks': p.get('blockedShots', 0), 'hits': p.get('hits', 0),
                                 'takeaways': p.get('takeaways', 0), 'giveaways': p.get('giveaways', 0)})
        if n % 2000 == 0:
            print(f'  {n}/{len(files)}', flush=True)
    s = pd.DataFrame(rows)
    # individual xG (unblocked shots, no empty net) from our own model
    sh = pd.read_parquet(os.path.join(PARSED, 'shots.parquet'), columns=['game_id', 'event_id', 'shooter_id'])
    xg = pd.read_parquet(os.path.join(PARSED, 'shot_xg.parquet'), columns=['game_id', 'event_id', 'xg', 'empty_net'])
    ix = xg[xg['empty_net'] == 0].merge(sh, on=['game_id', 'event_id']).groupby(['game_id', 'shooter_id'])['xg'].sum()
    ix = ix.rename('ixg').reset_index().rename(columns={'shooter_id': 'player_id'})
    s = s.merge(ix, on=['game_id', 'player_id'], how='left').fillna({'ixg': 0.0})
    path = os.path.join(PARSED, 'skaters.parquet')
    if merge and os.path.exists(path):
        old = pd.read_parquet(path)
        s = pd.concat([old[~old['game_id'].isin(s['game_id'])], s], ignore_index=True)
    s.to_parquet(path, index=False)
    print(f'skaters: {len(s)} rows, {s["player_id"].nunique()} players')


H_PLAYER = 40           # player decay, in his games
K_MIN = 600.0           # shrink rates toward the position average with this many minutes
H_TEAM = 20             # team lineup average decay (same as the team ratings)
K_ON = 1200.0          # on-ice ratings: shrink with this many 5-on-5 minutes
K_ST = 60.0            # special-teams ratings: shrink with this many power-play / penalty-kill minutes
VALUES = ['v_prod', 'v_tg', 'v_on', 'v_pp', 'v_pk']
FEATURES = ['rel_v_prod', 'o_rel_v_prod', 'rel_v_tg', 'o_rel_v_tg', 'rel_v_on', 'o_rel_v_on',
            'rel_v_pp', 'o_rel_v_pp', 'rel_v_pk', 'o_rel_v_pk']
# v4.7 (Dec 2026): player impact from 5-on-5 shift data (NHLPlayers): lineup offense / defense in xG per game above
# average, own and opponent's (not relative to the recent lineup: that version added nothing in the backtest).
PLAYER = ['p_off', 'p_def']
PLAYER_FEATURES = ['p_off', 'o_p_off', 'p_def', 'o_p_def']
# Tested Dec 8 2026 (honest, 3 test seasons): own xG + 0.6 x assists ("prod") 0.6696 -> 0.6687 win log loss,
# + takeaways - giveaways 0.6682. Points-based similar; plus-minus, blocks, hits: nothing.
# + on-ice (shift charts, NHLOnIce.py): 5-on-5 xG for minus against while he's on the ice, relative to his team with
#   him off the ice, shrunk (K_ON minutes) x his 5-on-5 minutes per game: 0.6678 -> 0.6669 (better 24-25 and 26-27,
#   slightly worse 25-26; added Dec 8 2026 as model V4).
# + special teams (Dec 8 2026, model v4.3): each skater's power-play xG for per PP minute and penalty-kill xG against
#   per PK minute (shrunk K_ST minutes toward league) x his recent PP / PK minutes per game; model uses own PP lineup
#   and the opponent's PK lineup vs their recent average: 0.6638 -> 0.6631 win log loss, O/U log loss better all 3 seasons.


def _load():
    s = pd.read_parquet(os.path.join(PARSED, 'skaters.parquet'))
    g = pd.read_parquet(os.path.join(PARSED, 'games.parquet'), columns=['game_id', 'game_date'])
    s = s.merge(g, on='game_id').sort_values(['game_date', 'game_id']).reset_index(drop=True)
    s['prod'] = s['ixg'] + 0.6 * s['assists']
    s['tg'] = s['takeaways'] - s['giveaways']
    s['one'] = 1.0
    return s


def _decayed(s, cols, include_current=False):
    """Per player, decayed sums of earlier games (or through this game if include_current)."""
    a = 1 - 0.5 ** (1 / H_PLAYER)
    out = {c: np.zeros(len(s)) for c in cols}
    for _, idx in s.groupby('player_id').indices.items():
        for c in cols:
            v, acc, o = s[c].values[idx], 0.0, out[c]
            for k, i in enumerate(idx):
                if include_current:
                    acc = acc * (1 - a) + v[k]
                    o[i] = acc
                else:
                    o[i] = acc
                    acc = acc * (1 - a) + v[k]
    return out


def _value(s, d):
    """Expected per-game contribution: shrunk rate per minute x recent minutes per game."""
    n, toi = d['one'], d['toi']
    base = np.where(s['pos'] == 'D', 16.0, 12.0)
    toi_pg = np.where(n > 0, toi / np.maximum(n, 1e-9), base)
    toi_pg = np.where(n < 1, base * (1 - n) + toi_pg * n, toi_pg)
    prior = (s.groupby('pos')['prod'].sum() / s.groupby('pos')['toi'].sum())
    v_prod = (d['prod'] + s['pos'].map(prior).values * K_MIN) / (toi + K_MIN) * toi_pg
    v_tg = d['tg'] / (toi + K_MIN) * toi_pg
    return v_prod, v_tg


def _onice(include_current=False):
    """Each skater's on-ice value per game from onice.parquet (before the game, or through it if include_current)."""
    path = os.path.join(PARSED, 'onice.parquet')
    if not os.path.exists(path):
        return None
    o = pd.read_parquet(path)
    g = pd.read_parquet(os.path.join(PARSED, 'games.parquet'), columns=['game_id', 'game_date'])
    o = o.merge(g, on='game_id').sort_values(['game_date', 'game_id']).reset_index(drop=True)
    off = (o['tm_toi5'] - o['toi5']).clip(lower=1)
    o['rf'] = o['xgf5'] - o['toi5'] * (o['tm_xgf5'] - o['xgf5']) / off     # xG for above his team's off-ice rate
    o['ra'] = o['xga5'] - o['toi5'] * (o['tm_xga5'] - o['xga5']) / off     # xG against above off-ice rate
    o['one'] = 1.0
    d = _decayed(o, ['one', 'toi5', 'rf', 'ra'], include_current)
    toi_pg = np.where(d['one'] > 0, d['toi5'] / np.maximum(d['one'], 1e-9), 12.0)
    o['v_on'] = (d['rf'] - d['ra']) / (d['toi5'] + K_ON) * toi_pg
    if 'toi_pp' in o:
        o[['toi_pp', 'xgf_pp', 'toi_pk', 'xga_pk']] = o[['toi_pp', 'xgf_pp', 'toi_pk', 'xga_pk']].fillna(0.0)
        r_pp = o['xgf_pp'].sum() / max(o['toi_pp'].sum(), 1e-9)
        r_pk = o['xga_pk'].sum() / max(o['toi_pk'].sum(), 1e-9)
        e = _decayed(o, ['toi_pp', 'xgf_pp', 'toi_pk', 'xga_pk'], include_current)
        n = np.maximum(d['one'], 1e-9)
        o['v_pp'] = (e['xgf_pp'] + r_pp * K_ST) / (e['toi_pp'] + K_ST) * (e['toi_pp'] / n)
        o['v_pk'] = (e['xga_pk'] + r_pk * K_ST) / (e['toi_pk'] + K_ST) * (e['toi_pk'] / n)
    else:
        o['v_pp'] = o['v_pk'] = np.nan
    return o[['game_id', 'player_id', 'team_id', 'game_date', 'v_on', 'v_pp', 'v_pk']]


def _with_onice(L, include_current=False):
    o = _onice(include_current)
    if o is None:
        L['v_on'] = L['v_pp'] = L['v_pk'] = np.nan
        return L
    lo = o.groupby(['game_id', 'team_id'])[['v_on', 'v_pp', 'v_pk']].sum().reset_index()
    return L.merge(lo, on=['game_id', 'team_id'], how='left')


def team_features():
    """Per (game, team): lineup strength of the skaters who dressed minus the team's recent average lineup."""
    s = _load()
    d = _decayed(s, ['one', 'toi', 'prod', 'tg'])
    s['v_prod'], s['v_tg'] = _value(s, d)
    L = s.groupby(['game_id', 'team_id', 'game_date'])[['v_prod', 'v_tg']].sum().reset_index()
    import NHLPlayers as NPL
    return _relative(_with_onice(L)).merge(NPL.game_values(s), on=['game_id', 'team_id'], how='left')


def _relative(L):
    L = L.sort_values(['game_date', 'game_id'])
    pre = L.groupby('team_id')[VALUES].transform(lambda c: c.shift(1).ewm(halflife=H_TEAM, min_periods=1).mean())
    for c in VALUES:
        L['rel_' + c] = L[c] - pre[c]
    return L


# v4.8 (Dec 17 2026): each player removed from the last lineup (ESPN Out / IR) is replaced by a replacement-level
# skater of his position = average value of a skater new to his team's lineup (2022-23 newcomers: 1,732 F, 1,178 D).
# Training uses who actually dressed, where the call-up's value offsets the missing player; removing with no
# replacement made live lineups too weak (live 50 games: served rel_v_prod -0.113 vs -0.016 for who dressed) and
# leaned totals under. Replay 2023-24..2026-27, model trained on real lineups: goal deviance real 1.0655 / remove
# 1.0711 / fill 1.0671; expected goals for teams missing 3+ players 9.8% low -> 3.2% low (real lineups 2.3%).
REPLACEMENT = {'F': {'v_prod': 0.3177, 'v_tg': 0.0064, 'v_on': -0.0025, 'v_pp': 0.0991, 'v_pk': 0.0601,
                     'p_off': -0.0003, 'p_def': -0.0002},
               'D': {'v_prod': 0.1885, 'v_tg': -0.1072, 'v_on': -0.0033, 'v_pp': 0.0632, 'v_pk': 0.1197,
                     'p_off': -0.0030, 'p_def': 0.0010}}


def upcoming_features(up, out_players=()):
    """Tonight's rows: each team's last lineup minus players listed out (ESPN injuries), each replaced by a
    replacement-level skater of his position (v4.8), valued with every game so far.
    up: game_id, game_date, home_id, away_id. Returns game_id, team_id, rel_v_prod, rel_v_tg, ..."""
    s = _load()
    d = _decayed(s, ['one', 'toi', 'prod', 'tg'], include_current=True)
    vp, vt = _value(s, d)
    s['v_prod'], s['v_tg'] = vp, vt
    cur = s.groupby('player_id').tail(1).set_index('player_id')[['v_prod', 'v_tg']]
    pre = _decayed(s, ['one', 'toi', 'prod', 'tg'])
    s['v_prod'], s['v_tg'] = _value(s, pre)
    L = _with_onice(s.groupby(['game_id', 'team_id', 'game_date'])[['v_prod', 'v_tg']].sum().reset_index())
    on_now = _onice(include_current=True)
    cur_on = (on_now.groupby('player_id')[['v_on', 'v_pp', 'v_pk']].last() if on_now is not None
              else pd.DataFrame(columns=['v_on', 'v_pp', 'v_pk'], dtype=float))
    out_players = set(out_players)
    import NHLPlayers as NPL
    cur_p = NPL.current_values(s)
    rows = []
    for _, g in up.iterrows():
        for team in (g['home_id'], g['away_id']):
            last_gid = s[s['team_id'] == team]['game_id'].max()
            last = s[(s['team_id'] == team) & (s['game_id'] == last_gid)]
            lineup = [p for p in last['player_id'] if p not in out_players]
            gone = last[last['player_id'].isin(out_players)]['pos']
            fill = pd.DataFrame([REPLACEMENT[p] for p in gone], columns=VALUES + PLAYER).sum()   # v4.8: one per removed player
            v = cur.reindex(lineup).fillna(0).sum()
            rows.append({'game_id': g['game_id'], 'team_id': team, 'game_date': g['game_date'],
                         'v_prod': v['v_prod'] + fill['v_prod'], 'v_tg': v['v_tg'] + fill['v_tg'],
                         **(cur_on.reindex(lineup).fillna(0).sum() + fill[['v_on', 'v_pp', 'v_pk']]).to_dict(),
                         **(cur_p.reindex(lineup).fillna(0).sum() + fill[PLAYER]).to_dict(),
                         'n_dressed': len(lineup), 'n_filled': len(gone)})
    tonight = pd.DataFrame(rows)
    both = _relative(pd.concat([L, tonight.drop(columns=['n_dressed', 'n_filled'] + PLAYER)], ignore_index=True))
    res = both[both['game_id'].isin(up['game_id'])][['game_id', 'team_id'] + ['rel_' + v for v in VALUES]]
    return res.merge(tonight[['game_id', 'team_id', 'n_dressed', 'n_filled'] + PLAYER], on=['game_id', 'team_id'])


INJURIES = 'https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries'
OUT_STATUSES = ('Out', 'Injured Reserve')      # Day-To-Day players are assumed to play


def _espn_id(athlete):
    """ESPN player id, read from the player-page link (the injury feed has no id field)."""
    ids = re.findall(r'/id/(\d+)', ' '.join(str(x.get('href')) for x in athlete.get('links') or []))
    return ids[0] if ids else None


def injured_out():
    """ESPN's current injury list -> (set of NHL player ids listed Out / IR among recent skaters, table of all listed).
    Matched by team + first initial + last name, accents ignored."""
    import unicodedata
    import requests
    from NHLLines import ABBR
    plain = lambda x: unicodedata.normalize('NFKD', x or '').encode('ascii', 'ignore').decode().lower()  # noqa: E731
    j = requests.get(INJURIES, headers={'User-Agent': 'hobby-nhl-model/0.1'}, timeout=30).json()
    s = _load()
    g = pd.read_parquet(os.path.join(PARSED, 'games.parquet'))
    abbr = {**dict(zip(g['home_id'], g['home_abbrev'])), **dict(zip(g['away_id'], g['away_abbrev']))}
    since = (pd.Timestamp(s['game_date'].max()) - pd.Timedelta(days=365)).strftime('%Y-%m-%d')      # was "this calendar
    # year", which matched almost nobody in the first days of January, so injured players stayed in lineups
    recent = s[s['game_date'] >= since].groupby('player_id').tail(1)
    recent = recent.assign(key=recent['name'].map(plain), team=recent['team_id'].map(abbr))
    rows = []
    for t in j.get('injuries', []):
        for i in t.get('injuries', []):
            a = i.get('athlete') or {}
            team = ABBR.get(((a.get('team') or {}).get('abbreviation')) or '', None)
            key = plain(f"{(a.get('firstName') or ' ')[0]}. {a.get('lastName') or ''}")
            m = recent[recent['key'] == key]
            if len(m) > 1 and team:
                m = m[m['team'] == team]
            if len(m) > 1:                              # same name on one team (Vancouver's two Elias Petterssons): use position
                m = m[m['pos'] == ('D' if (a.get('position') or {}).get('abbreviation') == 'D' else 'F')]
            rows.append({'name': a.get('displayName'), 'status': i.get('status'), 'return': (i.get('details') or {}).get('returnDate'),
                         'espn_id': _espn_id(a), 'listed_utc': i.get('date'), 'note': i.get('shortComment'),
                         'player_id': int(m['player_id'].iloc[0]) if len(m) == 1 else None,
                         'team': m['team'].iloc[0] if len(m) == 1 else team})
    inj = pd.DataFrame(rows)
    out = set(inj[inj['status'].isin(OUT_STATUSES) & inj['player_id'].notna()]['player_id'].astype(int))
    return out, inj


INJURY_LOG = os.path.join(PARSED, 'injuries_log.parquet')


def log_injuries(inj, now):
    """Save ESPN's whole injury list as this run saw it (one row per listed player per run; started Dec 22 2026).
    Not a model input. A returning player isn't in his team's last lineup, so he's missing from tonight's until he has
    played; this log shows how early players come off the list and how often they then play that night, which decides
    whether coming off the list can put a player back in the lineup."""
    if inj.empty:
        print('Injury log: ESPN list was empty, nothing saved')
        return
    new = inj.assign(run_utc=now.isoformat(timespec='seconds'))
    old = pd.read_parquet(INJURY_LOG) if os.path.exists(INJURY_LOG) else pd.DataFrame()
    out = pd.concat([old, new], ignore_index=True) if len(old) else new
    out['player_id'] = out['player_id'].astype('Int64')
    out.to_parquet(INJURY_LOG + '.tmp', index=False)
    os.replace(INJURY_LOG + '.tmp', INJURY_LOG)
    print(f'Injury log: {len(new)} listed players saved ({len(out)} rows)')


def attach(t, feats):
    """Add own and opponent lineup features to a ratings frame (missing -> 0)."""
    own = ['rel_' + v for v in VALUES] + [c for c in PLAYER if c in feats.columns]
    f = feats[['game_id', 'team_id'] + own]
    t = t.drop(columns=[c for c in FEATURES + PLAYER_FEATURES if c in t.columns]).merge(f, on=['game_id', 'team_id'], how='left')
    t = t.merge(f.rename(columns={'team_id': 'opp_id', **{c: 'o_' + c for c in own}}), on=['game_id', 'opp_id'], how='left')
    cols = [c for c in FEATURES + PLAYER_FEATURES if c in t.columns]
    t[cols] = t[cols].fillna(0.0)
    return t


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    {'build': build}.get(sys.argv[1] if len(sys.argv) > 1 else '', lambda: print(__doc__))()
