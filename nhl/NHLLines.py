"""
NHL betting lines from ESPN (started Dec 8 2026): free, no key, same feeds the CBB pipeline uses.

    python nhl/NHLLines.py download   ESPN scoreboard per game date + odds per game -> local cache (resumable)
    python nhl/NHLLines.py parse      cache -> nhl_parsed/lines.parquet, matched to NHL game_id

Raw cache: %LOCALAPPDATA%/HoopPenguin/espn_nhl/{sb_YYYYMMDD,odds_EVENTID}.json.gz
Live in-game odds providers are skipped. One request at a time with a pause.
"""

import glob
import gzip
import json
import os
import sys
import time

import pandas as pd
import requests

ROOT = os.path.join(os.environ.get('LOCALAPPDATA', '.'), 'HoopPenguin')
RAW = os.path.join(ROOT, 'espn_nhl')
PARSED = os.path.join(ROOT, 'nhl_parsed')
SB = 'https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates={d}'
ODDS = 'https://sports.core.api.espn.com/v2/sports/hockey/leagues/nhl/events/{e}/competitions/{e}/odds'
PAUSE = 0.6
LIVE_PREFERRED = ['DraftKings', 'Draft Kings', 'ESPN BET', 'Caesars Sportsbook', 'consensus', 'FanDuel', 'BetMGM']   # tonight's picks (Dec 11 2026)
PREFERRED = ['ESPN BET', 'DraftKings', 'Draft Kings', 'Caesars Sportsbook', 'consensus', 'FanDuel', 'BetMGM']
# ESPN abbreviations that differ from the NHL API's
ABBR = {'NJ': 'NJD', 'SJ': 'SJS', 'TB': 'TBL', 'LA': 'LAK', 'UTAH': 'UTA', 'WSH': 'WSH', 'MON': 'MTL', 'CLS': 'CBJ'}
S = requests.Session()
S.headers['User-Agent'] = 'hobby-nhl-model/0.1'


def _get(url, tries=4):
    for k in range(tries):
        try:
            r = S.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(5 * (k + 1))
    raise RuntimeError(f'failed: {url}')


def _save(path, obj):
    with gzip.open(path + '.tmp', 'wt', encoding='utf-8') as fh:
        json.dump(obj, fh)
    os.replace(path + '.tmp', path)


def _load(path):
    with gzip.open(path, 'rt', encoding='utf-8') as fh:
        return json.load(fh)


def download():
    os.makedirs(RAW, exist_ok=True)
    g = pd.read_parquet(os.path.join(PARSED, 'games.parquet'), columns=['game_date'])
    dates = sorted(g['game_date'].str.replace('-', '').unique())
    print(f'{len(dates)} game dates', flush=True)
    t0, n = time.time(), 0
    for i, d in enumerate(dates, 1):
        f = os.path.join(RAW, f'sb_{d}.json.gz')
        if not os.path.exists(f):
            j = _get(SB.format(d=d))
            time.sleep(PAUSE)
            if j is None:
                continue
            _save(f, j)
        for ev in _load(f).get('events', []):
            of = os.path.join(RAW, f'odds_{ev["id"]}.json.gz')
            if os.path.exists(of):
                continue
            j = _get(ODDS.format(e=ev['id']))
            _save(of, j or {})
            n += 1
            time.sleep(PAUSE)
        if i % 50 == 0 or i == len(dates):
            rate = i / (time.time() - t0)
            print(f'  {i}/{len(dates)} dates ({d}), {n} odds fetched, ~{(len(dates) - i) / rate / 60:.0f} min left', flush=True)


def _pick(items, pref=None):
    """The pregame line to use: first preferred provider with a moneyline, skipping live odds. pref: provider order
    (default PREFERRED, used for the historical lines; live picks pass DraftKings first)."""
    pref = pref or PREFERRED
    pre = [it for it in items if 'live' not in ((it.get('provider') or {}).get('name') or '').lower()]
    def rank(it):
        nm = (it.get('provider') or {}).get('name') or ''
        return pref.index(nm) if nm in pref else len(pref)
    pre = [it for it in pre if (it.get('homeTeamOdds') or {}).get('moneyLine') is not None]
    return min(pre, key=rank) if pre else None


def parse():
    games = pd.read_parquet(os.path.join(PARSED, 'games.parquet'))
    rows = []
    for f in sorted(glob.glob(os.path.join(RAW, 'sb_*.json.gz'))):
        for ev in _load(f).get('events', []):
            of = os.path.join(RAW, f'odds_{ev["id"]}.json.gz')
            if not os.path.exists(of):
                continue
            c = ev['competitions'][0]
            teams = {t['homeAway']: ABBR.get(t['team']['abbreviation'], t['team']['abbreviation']) for t in c['competitors']}
            it = _pick(_load(of).get('items', []))
            if it is None:
                continue
            h, a = it.get('homeTeamOdds') or {}, it.get('awayTeamOdds') or {}
            rows.append({'espn_id': ev['id'], 'game_date': f[-16:-8][:4] + '-' + f[-12:-10] + '-' + f[-10:-8],
                         'home_abbrev': teams.get('home'), 'away_abbrev': teams.get('away'),
                         'provider': (it.get('provider') or {}).get('name'),
                         'ml_home': h.get('moneyLine'), 'ml_away': a.get('moneyLine'),
                         'total': it.get('overUnder'), 'over_odds': it.get('overOdds'), 'under_odds': it.get('underOdds'),
                         'puck_line_home': it.get('spread')})
    L = pd.DataFrame(rows)
    m = L.merge(games[['game_id', 'game_date', 'home_abbrev', 'away_abbrev']], on=['game_date', 'home_abbrev', 'away_abbrev'], how='left')
    miss = m[m['game_id'].isna()]
    print(f'{len(L)} lines, {len(miss)} unmatched; abbrevs unmatched: {sorted(set(miss.home_abbrev) | set(miss.away_abbrev))[:20]}')
    print(m['provider'].value_counts().to_string())
    m.dropna(subset=['game_id']).to_parquet(os.path.join(PARSED, 'lines.parquet'), index=False)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    {'download': download, 'parse': parse}.get(sys.argv[1] if len(sys.argv) > 1 else '', lambda: print(__doc__))()
