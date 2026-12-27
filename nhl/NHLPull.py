"""
NHL data pull (started Dec 7 2026) from the official NHL API (api-web.nhle.com, free, no key).

    python nhl/NHLPull.py download [first_date] [last_date]   raw JSON per game -> local cache (resumable)
    python nhl/NHLPull.py parse                               cache -> games / shots / goalie-games parquet

Raw cache: %LOCALAPPDATA%/HoopPenguin/nhl_raw/{game_id}_{pbp|box}.json.gz (already-saved games are skipped).
Parsed:    %LOCALAPPDATA%/HoopPenguin/nhl_parsed/{games,shots,goalies}.parquet
Polite: one request at a time with a pause between requests. Regular season (type 2) and playoffs (type 3) only.
"""

import gzip
import html
import json
import os
import re
import sys
import time
from datetime import date, timedelta

import pandas as pd
import requests

API = 'https://api-web.nhle.com/v1'
ROOT = os.path.join(os.environ.get('LOCALAPPDATA', '.'), 'HoopPenguin')
RAW = os.path.join(ROOT, 'nhl_raw')
OUT = os.path.join(ROOT, 'nhl_parsed')
PAUSE = 0.6                       # seconds between requests
FIRST = '2021-10-12'              # 2021-22 opening night
SHOT_TYPES = ('shot-on-goal', 'goal', 'missed-shot', 'blocked-shot')
S = requests.Session()
S.headers['User-Agent'] = 'hobby-nhl-model/0.1'


def _get(path, tries=4):
    for k in range(tries):
        try:
            r = S.get(f'{API}/{path}', timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            time.sleep(5 * (k + 1))
        except requests.RequestException:
            time.sleep(5 * (k + 1))
    raise RuntimeError(f'failed: {path}')


def _save(path, obj):
    tmp = path + '.tmp'
    with gzip.open(tmp, 'wt', encoding='utf-8') as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def _load(path):
    with gzip.open(path, 'rt', encoding='utf-8') as fh:
        return json.load(fh)


def schedule(first, last):
    """Completed regular-season and playoff games between two dates: [(game_id, date, type)]."""
    games, d = {}, date.fromisoformat(first)
    end = date.fromisoformat(last)
    while d <= end:
        j = _get(f'schedule/{d.isoformat()}')
        time.sleep(PAUSE)
        for day in (j or {}).get('gameWeek', []):
            if not (first <= day['date'] <= last):
                continue
            for g in day['games']:
                if g.get('gameType') in (2, 3) and g.get('gameState') in ('OFF', 'FINAL'):
                    games[g['id']] = (g['id'], day['date'], g['gameType'])
        d += timedelta(days=7)
    return sorted(games.values(), key=lambda x: (x[1], x[0]))


def download(first=FIRST, last=None):
    last = last or (date.today() - timedelta(days=1)).isoformat()
    os.makedirs(RAW, exist_ok=True)
    print(f'Schedule {first} .. {last}', flush=True)
    games = schedule(first, last)
    todo = [g for g in games if not (os.path.exists(os.path.join(RAW, f'{g[0]}_pbp.json.gz'))
                                     and os.path.exists(os.path.join(RAW, f'{g[0]}_box.json.gz')))]
    print(f'{len(games)} completed games, {len(todo)} to download', flush=True)
    t0 = time.time()
    for i, (gid, d, _) in enumerate(todo, 1):
        for kind, path in (('pbp', 'play-by-play'), ('box', 'boxscore')):
            f = os.path.join(RAW, f'{gid}_{kind}.json.gz')
            if not os.path.exists(f):
                j = _get(f'gamecenter/{gid}/{path}')
                if j is not None:
                    _save(f, j)
                time.sleep(PAUSE)
        if i % 100 == 0 or i == len(todo):
            rate = i / (time.time() - t0)
            print(f'  {i}/{len(todo)} games ({d}), ~{(len(todo) - i) / rate / 60:.0f} min left', flush=True)


SHIFTS = 'https://api.nhle.com/stats/rest/en/shiftcharts?cayenneExp=gameId={gid}'


# Dec 26 2026: the shift feed is blank for some games (161 of this season's first 600: Oct 22-29, Nov 12-19, Nov 24-30),
# which left holes in the on-ice and player-impact ratings. The NHL's official shift reports (TH = home, TV = visitor)
# have the same shifts: 8,926 of 8,934 identical over 12 games that have both. Used only when the feed is blank.
REPORT = 'https://www.nhl.com/scores/htmlreports/{season}/{side}{num}.HTM'
_CELL = re.compile(r'<td[^>]*class="([^"]*)"[^>]*>(.*?)</td>', re.S | re.I)
_CLOCK = re.compile(r'^\d+:\d\d / \d+:\d\d$')


def parse_shift_report(page, team_id, numbers):
    """One team's shift report page -> rows shaped like the shift feed. numbers: sweater number -> player id."""
    out, pid, row = [], None, []
    for cls, x in _CELL.findall(page):
        x = html.unescape(re.sub(r'<[^>]+>', '', x)).replace('\xa0', ' ').strip()
        if 'playerHeading' in cls:
            m = re.match(r'(\d+)\s', x)
            pid, row = (numbers.get(int(m[1])) if m else None), []
            continue
        if 'Color' in cls or 'border' in cls:
            row.append(x)
        # a shift row ends: period, start (elapsed / game), end (elapsed / game), duration
        if len(row) >= 5 and _CLOCK.match(row[-3]) and _CLOCK.match(row[-2]) and re.match(r'^\d+:\d\d$', row[-1]) \
                and (row[-4] == 'OT' or row[-4].isdigit()):
            if pid:
                out.append({'playerId': pid, 'teamId': team_id, 'period': 4 if row[-4] == 'OT' else int(row[-4]),
                            'startTime': row[-3].split(' /')[0], 'endTime': row[-2].split(' /')[0], 'typeCode': 517})
            row = []
    return out


def shifts_from_reports(gid):
    """Both teams' shifts for a game from the official shift reports, or [] if either page is missing or looks wrong."""
    b = _load(os.path.join(RAW, f'{gid}_box.json.gz'))
    out = []
    for side, key in (('TH', 'homeTeam'), ('TV', 'awayTeam')):
        stats = b.get('playerByGameStats', {}).get(key, {})
        numbers = {p['sweaterNumber']: p['playerId'] for k in ('forwards', 'defense', 'goalies') for p in stats.get(k, [])}
        r = S.get(REPORT.format(season=b['season'], side=side, num=str(gid)[4:]), timeout=30)
        time.sleep(PAUSE)
        rows = parse_shift_report(r.text, b[key]['id'], numbers) if r.status_code == 200 else []
        if len(rows) < 200:                                   # a full game is ~350 shifts per team
            return []
        out += rows
    return out


def download_shifts():
    """Shift charts (every player's shifts) for every cached game -> {game_id}_shifts.json.gz. Resumable."""
    import glob
    gids = sorted(int(os.path.basename(f).split('_')[0]) for f in glob.glob(os.path.join(RAW, '*_box.json.gz')))
    todo = [g for g in gids if not os.path.exists(os.path.join(RAW, f'{g}_shifts.json.gz'))]
    print(f'{len(gids)} games, {len(todo)} shift charts to download', flush=True)
    t0 = time.time()
    n_rep = n_none = 0
    for i, gid in enumerate(todo, 1):
        for k in range(4):
            try:
                r = S.get(SHIFTS.format(gid=gid), timeout=30)
                if r.status_code == 200:
                    data = r.json().get('data', [])
                    if not data:                              # blank feed -> official shift reports (never stops the run)
                        try:
                            data = shifts_from_reports(gid)
                        except Exception as e:
                            print(f'::warning::shift report failed for {gid}: {type(e).__name__}: {e}')
                        n_rep, n_none = n_rep + bool(data), n_none + (not data)
                    _save(os.path.join(RAW, f'{gid}_shifts.json.gz'), data)
                    break
            except requests.RequestException:
                pass
            time.sleep(5 * (k + 1))
        time.sleep(PAUSE)
        if i % 200 == 0 or i == len(todo):
            print(f'  {i}/{len(todo)}, ~{(len(todo) - i) / (i / (time.time() - t0)) / 60:.0f} min left', flush=True)
    if n_rep or n_none:
        print(f'  blank shift feed: {n_rep} games filled from the official shift reports, {n_none} still missing', flush=True)


def _secs(t):
    m, s = (t or '0:0').split(':')
    return int(m) * 60 + int(s)


def parse(merge=False):
    """Cache -> three parquet files. Coordinates are raw (attacking direction is normalized in the xG step).
    merge=True: parse whatever raw games are in the cache and replace just those games in the existing parquet files
    (the GitHub workflow only has the last few days of raw files; the full history lives in the parquet files)."""
    import glob
    os.makedirs(OUT, exist_ok=True)
    games, shots, goalies = [], [], []
    files = sorted(glob.glob(os.path.join(RAW, '*_pbp.json.gz')))
    for n, f in enumerate(files, 1):
        p = _load(f)
        gid = p['id']
        bf = f.replace('_pbp', '_box')
        b = _load(bf) if os.path.exists(bf) else None
        home, away = p['homeTeam'], p['awayTeam']
        last_period = (p.get('periodDescriptor') or {})
        games.append({'game_id': gid, 'season': p['season'], 'game_type': p['gameType'], 'game_date': p['gameDate'],
                      'start_utc': p.get('startTimeUTC'), 'venue': (p.get('venue') or {}).get('default'),
                      'home_id': home['id'], 'home_abbrev': home['abbrev'], 'away_id': away['id'], 'away_abbrev': away['abbrev'],
                      'home_score': home.get('score'), 'away_score': away.get('score'),
                      'last_period_type': last_period.get('periodType'), 'periods': last_period.get('number')})
        prev = None
        for pl in p.get('plays', []):
            last, prev = prev, pl
            if pl.get('typeDescKey') not in SHOT_TYPES:
                continue
            d = pl.get('details') or {}
            pd_ = pl.get('periodDescriptor') or {}
            ld = (last or {}).get('details') or {}
            same_period = last is not None and (last.get('periodDescriptor') or {}).get('number') == pd_.get('number')
            shots.append({'game_id': gid, 'event_id': pl.get('eventId'), 'sort_order': pl.get('sortOrder'),
                          'period': pd_.get('number'), 'period_type': pd_.get('periodType'),
                          'secs': _secs(pl.get('timeInPeriod')), 'event': pl['typeDescKey'],
                          'situation': pl.get('situationCode'), 'home_side': pl.get('homeTeamDefendingSide'),
                          'team_id': d.get('eventOwnerTeamId'), 'x': d.get('xCoord'), 'y': d.get('yCoord'),
                          'zone': d.get('zoneCode'), 'shot_type': d.get('shotType'),
                          'shooter_id': d.get('shootingPlayerId') or d.get('scoringPlayerId'),
                          'goalie_id': d.get('goalieInNetId'), 'blocker_id': d.get('blockingPlayerId'),
                          'reason': d.get('reason'),
                          # the play just before (any type), for rush / rebound / faceoff features
                          'prev_event': last.get('typeDescKey') if same_period else None,
                          'prev_gap': _secs(pl.get('timeInPeriod')) - _secs(last.get('timeInPeriod')) if same_period else None,
                          'prev_team_id': ld.get('eventOwnerTeamId') if same_period else None,
                          'prev_x': ld.get('xCoord') if same_period else None,
                          'prev_y': ld.get('yCoord') if same_period else None,
                          'prev_zone': ld.get('zoneCode') if same_period else None})
        for side, team in (('homeTeam', home), ('awayTeam', away)):
            for g in ((b or {}).get('playerByGameStats', {}).get(side, {}).get('goalies', [])):
                goalies.append({'game_id': gid, 'team_id': team['id'], 'is_home': side == 'homeTeam',
                                'goalie_id': g.get('playerId'), 'name': (g.get('name') or {}).get('default'),
                                'starter': bool(g.get('starter')), 'toi_secs': _secs(g.get('toi')),
                                'shots_against': g.get('shotsAgainst'), 'saves': g.get('saves'),
                                'goals_against': g.get('goalsAgainst')})
        if n % 1000 == 0:
            print(f'  parsed {n}/{len(files)}', flush=True)
    for name, rows in (('games', games), ('shots', shots), ('goalies', goalies)):
        df = pd.DataFrame(rows)
        path = os.path.join(OUT, f'{name}.parquet')
        if merge and os.path.exists(path):
            old = pd.read_parquet(path)
            df = pd.concat([old[~old['game_id'].isin(df['game_id'])], df], ignore_index=True) if len(df) else old
        df.to_parquet(path, index=False)
        rows = df
        print(f'{name}: {len(rows)} rows', flush=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'download':
        download(*(sys.argv[2:4]))
    elif cmd == 'parse':
        parse()
    elif cmd == 'shifts':
        download_shifts()
    else:
        print(__doc__)
