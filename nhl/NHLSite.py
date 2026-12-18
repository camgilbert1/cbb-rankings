"""
NHL page data for the website (started Dec 8 2026): predictions + beta picks -> site/data/nhl.json.

    python nhl/NHLSite.py [out_dir] [--bust]     default out_dir: site/data

Reads nhl_parsed/predictions.parquet and picks.parquet (written by NHLPredict.py). If they aren't on this machine
(the CBB workflows), they're fetched from the Databricks volume with the file API, which doesn't use the SQL warehouse.
--bust: tag index.html's app.js / css with a fresh version (the NHL workflow deploys without BuildSite.py).
"""

import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import NHLStore  # noqa: E402

DAYS = 3
NAMES = {'ANA': 'Anaheim Ducks', 'ARI': 'Arizona Coyotes', 'BOS': 'Boston Bruins', 'BUF': 'Buffalo Sabres',
         'CAR': 'Carolina Hurricanes', 'CBJ': 'Columbus Blue Jackets', 'CGY': 'Calgary Flames', 'CHI': 'Chicago Blackhawks',
         'COL': 'Colorado Avalanche', 'DAL': 'Dallas Stars', 'DET': 'Detroit Red Wings', 'EDM': 'Edmonton Oilers',
         'FLA': 'Florida Panthers', 'LAK': 'Los Angeles Kings', 'MIN': 'Minnesota Wild', 'MTL': 'Montréal Canadiens',
         'NJD': 'New Jersey Devils', 'NSH': 'Nashville Predators', 'NYI': 'New York Islanders', 'NYR': 'New York Rangers',
         'OTT': 'Ottawa Senators', 'PHI': 'Philadelphia Flyers', 'PIT': 'Pittsburgh Penguins', 'SEA': 'Seattle Kraken',
         'SJS': 'San Jose Sharks', 'STL': 'St. Louis Blues', 'TBL': 'Tampa Bay Lightning', 'TOR': 'Toronto Maple Leafs',
         'UTA': 'Utah Mammoth', 'VAN': 'Vancouver Canucks', 'VGK': 'Vegas Golden Knights', 'WPG': 'Winnipeg Jets',
         'WSH': 'Washington Capitals'}
ESPN = {'NJD': 'nj', 'SJS': 'sj', 'TBL': 'tb', 'LAK': 'la', 'UTA': 'utah'}   # ESPN logo codes that differ


def _logo(abbr):
    return f'https://a.espncdn.com/i/teamlogos/nhl/500/{ESPN.get(abbr, abbr.lower())}.png'


def _clean(v):
    if v is None:
        return None
    if isinstance(v, float) and v != v:
        return None
    if hasattr(v, 'item'):
        return v.item()
    return v


def _load():
    need = [f for f in NHLStore.SITE_FILES if not os.path.exists(os.path.join(NHLStore.PARSED, f))]
    if need:
        NHLStore.pull(need)
    pred = pd.read_parquet(os.path.join(NHLStore.PARSED, 'predictions.parquet'))
    pp = os.path.join(NHLStore.PARSED, 'picks.parquet')
    picks = pd.read_parquet(pp) if os.path.exists(pp) else pd.DataFrame(columns=['game_id', 'market'])
    if len(picks):   # only the current model's picks (picks made before versioning were v4.1)
        ver = picks['model_version'] if 'model_version' in picks else pd.Series('v4.1', index=picks.index)
        picks = picks[ver.fillna('v4.1') == NHLStore.MODEL_VERSION]
    return pred, picks


def _record(p):
    p = p[(p['market'] != 'none') & p['result'].notna()]
    def tally(x):
        w, l, pu = (x['result'] == 'W').sum(), (x['result'] == 'L').sum(), (x['result'] == 'P').sum()
        return {'w': int(w), 'l': int(l), 'p': int(pu), 'units': round(float(x['units_won'].sum()), 2)}
    return {'all': tally(p), 'ml': tally(p[p['market'] == 'ml']), 'total': tally(p[p['market'] == 'total']),
            'pl': tally(p[p['market'] == 'pl']), 'reg': tally(p[p['market'] == 'reg'])}


def _history(picks):
    """Every beta pick of the current model (newest first) for the Results view, with the final score when known."""
    p = picks[picks['market'] != 'none'] if len(picks) else picks
    if not len(p):
        return []
    gp = os.path.join(NHLStore.PARSED, 'games.parquet')
    sc = (pd.read_parquet(gp, columns=['game_id', 'home_score', 'away_score']).set_index('game_id')
          if os.path.exists(gp) else pd.DataFrame(columns=['home_score', 'away_score']))
    out = []
    for _, r in p.sort_values(['game_date', 'start_utc', 'locked_utc'], ascending=False).iterrows():
        h = {k: _clean(r.get(k)) for k in ('game_id', 'game_date', 'away_abbrev', 'home_abbrev', 'market', 'side', 'label', 'price',
                                           'line', 'prob', 'ev', 'units', 'result', 'units_won', 'locked_utc', 'good_til', 'goalie_note')}
        if r['game_id'] in sc.index and h['result']:
            h['score'] = f"{int(sc.loc[r['game_id'], 'away_score'])}-{int(sc.loc[r['game_id'], 'home_score'])}"
        out.append(h)
    return out


def _power():
    """Power ratings table (NHLPower) for the Power view; None if it hasn't been built yet."""
    p = os.path.join(NHLStore.PARSED, 'power.parquet')
    if not os.path.exists(p):
        return None
    df = pd.read_parquet(p)
    return [{**{k: _clean(v) for k, v in r.items()}, 'name': NAMES.get(r['abbr'], r['abbr']), 'logo': _logo(r['abbr'])}
            for r in df.to_dict('records')]


def _props(market='sog'):
    """Player props (NHLProps) for one market ('sog' shots on goal, 'pts' points): today's DraftKings lines vs our
    projection, and the beta plays of that market's current version with their record. None until the first run.
    Rows from before the points market (no 'market' column) are shots."""
    import NHLProps
    p = os.path.join(NHLStore.PARSED, 'props.parquet')
    if not os.path.exists(p):
        return None
    sl = pd.read_parquet(p)
    sl = sl[(sl['market'].fillna('sog') if 'market' in sl else pd.Series('sog', index=sl.index)) == market]
    if 'exp' not in sl:
        sl = sl.assign(exp=sl['exp_sog'])
    sl = sl.assign(exp=sl['exp'].fillna(sl['exp_sog']) if market == 'sog' else sl['exp'])
    pp = os.path.join(NHLStore.PARSED, 'props_picks.parquet')
    picks = pd.read_parquet(pp) if os.path.exists(pp) else pd.DataFrame(columns=['game_id', 'espn_id', 'version', 'side', 'result', 'units', 'units_won', 'game_date',
                                                                              'start_utc', 'locked_utc', 'away_abbrev', 'home_abbrev'])
    ver = NHLProps.VERSION[market]
    picks = picks[picks['version'] == ver]
    if 'exp' not in picks:
        picks = picks.assign(exp=picks.get('exp_sog'))
    picks = picks.assign(exp=picks['exp'].fillna(picks['exp_sog']) if 'exp_sog' in picks else picks['exp'],
                         stat=(picks['stat'] if 'stat' in picks else pd.Series(np.nan, index=picks.index)).fillna(
                             (picks['pts'] if market == 'pts' and 'pts' in picks else picks['sog']) if 'sog' in picks else np.nan))
    if not len(sl) and not len(picks):
        return None
    locked = {(g, e, float(ln)): s for g, e, ln, s in zip(picks['game_id'], picks['espn_id'], picks['line'], picks['side'])}   # by line: a ladder rung is its own row
    cols = ['game_id', 'game_date', 'start_utc', 'away_abbrev', 'home_abbrev', 'player', 'team', 'pos', 'line', 'over', 'under',
            'exp', 'exp_toi', 'p_over', 'ev_over', 'ev_under', 'p_blend_over', 'ev_bl_over', 'ev_bl_under', 'kind']
    slate = [{**{k: _clean(r.get(k)) for k in cols}, 'locked': locked.get((r['game_id'], r['espn_id'], float(r['line'])))} for _, r in sl.iterrows()]
    g = picks[picks['result'].isin(['W', 'L'])]
    hist = [{**{k: _clean(r.get(k)) for k in ('game_date', 'away_abbrev', 'home_abbrev', 'player', 'team', 'line', 'side', 'price', 'prob',
                                              'exp', 'ev', 'units', 'locked_utc', 'stat', 'result', 'units_won', 'kind', 'espn_id')}, 'market': market}
            for _, r in picks.sort_values(['game_date', 'start_utc', 'locked_utc'], ascending=False).iterrows()]
    abbrs = set(sl['away_abbrev']) | set(sl['home_abbrev']) | set(picks['away_abbrev'].dropna()) | set(picks['home_abbrev'].dropna())
    return {'market': market, 'version': ver, 'ev_min': NHLProps.EV_MIN, 'prob_min': NHLProps.PROB_MIN, 'ev_min_blend': NHLProps.EV_MIN_BLEND, 'slate': slate, 'history': hist[:400],
            'record': {'w': int((g['result'] == 'W').sum()), 'l': int((g['result'] == 'L').sum()),
                       'units': round(float(g['units_won'].sum()), 2), 'risked': float(g['units'].sum()),
                       'pending': int(picks['result'].isna().sum()), 'void': int((picks['result'] == 'V').sum())},
            'logos': {a: _logo(a) for a in abbrs}}


def build(out_dir, bust=False):
    pred, picks = _load()
    since = (datetime.now(timezone.utc) - timedelta(days=DAYS + 1)).date().isoformat()
    rows = pred[pred['game_date'] >= since].sort_values(['game_date', 'start_utc'])
    by_game = {gid: grp for gid, grp in picks.groupby('game_id')} if len(picks) else {}
    games = []
    for _, r in rows.iterrows():
        r = {k: _clean(v) for k, v in r.items()}

        def side(s):
            return {'abbr': r[f'{s}_abbrev'], 'name': NAMES.get(r[f'{s}_abbrev'], r[f'{s}_abbrev']), 'logo': _logo(r[f'{s}_abbrev']),
                    'pred': r[f'pred_{s}'], 'ml': r[f'ml_{s}'], 'model_ml': r[f'model_ml_{s}'], 'ev': r[f'ev_{s}'], 'ev_bl': r.get(f'ev_bl_{s}'),
                    'b2b': bool(r[f'{s}_b2b']), 'lineup': r[f'{s}_lineup'],
                    'goalie': {'name': r[f'{s}_goalie'], 'status': r[f'{s}_goalie_status'], 'rating': r[f'{s}_goalie_rating']}}
        g = {'id': r['game_id'], 'date': r['game_date'], 'time': r['start_utc'], 'away': side('away'), 'home': side('home'),
             'p_home': r['p_home'], 'p_blend_home': r.get('p_blend_home'), 'book': r['book'], 'mkt_home': r['mkt_home'], 'exp_total': r['exp_total'], 'total': r['total'],
             'over_odds': r['over_odds'], 'under_odds': r['under_odds'], 'p_over': r['p_over'], 'ev_over': r['ev_over'],
             'ev_under': r['ev_under'], 'model': r['model'], 'run_utc': r['run_utc'],
             'pl': {k: r.get(k) for k in ('pl_home', 'pl_odds_home', 'pl_odds_away', 'p_pl_home', 'ev_pl_home', 'ev_pl_away')},
             'reg': {k: r.get(k) for k in ('p_reg_home', 'p_reg_draw', 'p_reg_away', 'reg_book', 'reg_home', 'reg_draw', 'reg_away',
                                            'ev_reg_home', 'ev_reg_away', 'reg_watch')}}
        lk = by_game.get(r['game_id'])
        if lk is not None:
            g['locked'] = _clean(lk['locked_utc'].iloc[0])
            g['picks'] = [{k: _clean(v) for k, v in p.items() if k in ('market', 'side', 'label', 'price', 'line', 'prob', 'ev', 'units',
                                                                         'result', 'units_won', 'locked_utc', 'good_til', 'goalie_note')}
                          for _, p in lk[lk['market'] != 'none'].iterrows()]
            if not g['picks']:
                g['no_pick'] = _clean(lk['label'].iloc[0])
        games.append(g)
    out_hist = _history(picks)
    out = {'updated': datetime.now(timezone.utc).isoformat(timespec='seconds'),
           'last_run': max((g['run_utc'] for g in games if g['run_utc']), default=None), 'games': games,
           'record': _record(picks) if len(picks) else None, 'model_version': NHLStore.MODEL_VERSION,
           'history': out_hist, 'power': _power(), 'props': _props('sog'), 'props_pts': _props('pts'), 'props_sv': _props('sv')}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'nhl.json'), 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, separators=(',', ':'))
    print(f'nhl.json: {len(games)} games, {sum(len(g.get("picks", [])) for g in games)} beta picks shown')
    if bust:
        version = datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')
        path = os.path.join(os.path.dirname(out_dir.rstrip('/\\')), 'index.html')
        html = open(path, encoding='utf-8').read()
        html = re.sub(r'(href="(?!https?:)[^"?]+\.css)(\?v=[^"]*)?"', rf'\1?v={version}"', html)
        html = re.sub(r'(src="app\.js)(\?v=[^"]*)?"', rf'\1?v={version}"', html)
        open(path, 'w', encoding='utf-8', newline='\n').write(html)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    build(args[0] if args else os.path.join('site', 'data'), bust='--bust' in sys.argv)
