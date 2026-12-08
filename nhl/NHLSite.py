"""
NHL page data for the website (started Dec 8 2026): Databricks nhl_predictions -> site/data/nhl.json.

    python nhl/NHLSite.py [out_dir]       default out_dir: site/data

Shows the last few days of predictions (latest run per game). No official picks yet: value (EV) is display only.
"""

import json
import os
import sys
from datetime import date, datetime, timedelta, timezone

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env'))

TABLE = 'workspace.default.nhl_predictions'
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


def build(out_dir):
    from databricks import sql
    since = (date.today() - timedelta(days=DAYS)).isoformat()
    with sql.connect(server_hostname=os.environ['DATABRICKS_HOST'].replace('https://', ''),
                     http_path=os.environ['DATABRICKS_HTTP_PATH'], access_token=os.environ['DATABRICKS_TOKEN']) as c:
        with c.cursor() as cur:
            cur.execute(f"SELECT * FROM {TABLE} WHERE game_date >= '{since}' ORDER BY game_date, start_utc")
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    games = []
    for r in rows:
        side = lambda s: {'abbr': r[f'{s}_abbrev'], 'name': NAMES.get(r[f'{s}_abbrev'], r[f'{s}_abbrev']),  # noqa: E731
                          'logo': _logo(r[f'{s}_abbrev']), 'pred': r[f'pred_{s}'], 'ml': r[f'ml_{s}'],
                          'model_ml': r[f'model_ml_{s}'], 'ev': r[f'ev_{s}'], 'b2b': bool(r[f'{s}_b2b']),
                          'lineup': r[f'{s}_lineup'], 'goalie': {'name': r[f'{s}_goalie'], 'status': r[f'{s}_goalie_status'],
                                                                 'rating': r[f'{s}_goalie_rating']}}
        games.append({'id': r['game_id'], 'date': r['game_date'], 'time': r['start_utc'], 'away': side('away'), 'home': side('home'),
                      'p_home': r['p_home'], 'book': r['book'], 'mkt_home': r['mkt_home'], 'exp_total': r['exp_total'],
                      'total': r['total'], 'over_odds': r['over_odds'], 'under_odds': r['under_odds'], 'p_over': r['p_over'],
                      'ev_over': r['ev_over'], 'ev_under': r['ev_under'], 'model': r['model'], 'run_utc': r['run_utc']})
    out = {'updated': datetime.now(timezone.utc).isoformat(timespec='seconds'),
           'last_run': max((g['run_utc'] for g in games), default=None), 'games': games}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'nhl.json'), 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, separators=(',', ':'))
    print(f'nhl.json: {len(games)} games')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join('site', 'data'))
