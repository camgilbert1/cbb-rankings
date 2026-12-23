"""
NHL processed data <-> Databricks Volume (started Dec 8 2026), so the NHL workflow can run on GitHub.

    python nhl/NHLStore.py push     local nhl_parsed files -> /Volumes/workspace/default/nhl_data/
    python nhl/NHLStore.py pull     Volume -> local nhl_parsed (what the workflow does first)

Only processed files are stored (raw game JSON stays on the PC; MoneyPuck files are never uploaded).
Uses DATABRICKS_HOST / DATABRICKS_HTTP_PATH / DATABRICKS_TOKEN from the environment (.env locally, secrets on GitHub).
"""

import os
import sys

import requests
from dotenv import load_dotenv

load_dotenv()
PARSED = os.path.join(os.environ.get('LOCALAPPDATA', '.'), 'HoopPenguin', 'nhl_parsed')   # same as the other nhl/ scripts
VOLUME = '/Volumes/workspace/default/nhl_data'
# Model version stamped on every beta pick. The site shows picks and the record for this version only (older picks
# stay in picks.parquet as history). Bump it whenever the model or the pick logic changes.
# v4.1 (Dec 8 2026): model v4 (on-ice lineups) + over/under calibrated on the gap to the line.
# v4.2 (Dec 8 2026): league-trend input removed (it made totals run low).
# v4.4 (Dec 14 2026): team ratings remember 40 games instead of 20 (NHLRatings.HALFLIFE).
# v4.5 (Dec 15 2026): + close-game xG share and short-term form (NHLRatings.close_form).
# v4.6 (Dec 15 2026): moneyline picks need 1%+ value on the blend instead of 3% (NHLPredict.EV_MIN_ML).
# v4.7 (Dec 2026): player impact ratings from shift data in the goals model, lineup chaos in the over/under fit.
MODEL_VERSION = 'v4.8'
FILES = ['games.parquet', 'shots.parquet', 'goalies.parquet', 'shot_xg.parquet', 'skaters.parquet', 'lines.parquet',
         'goalie_starters_log.parquet', 'onice.parquet', 'xg_model_20262027.json',
         'predictions.parquet', 'predictions_log.parquet', 'picks.parquet', 'updated.json', 'reg_odds.parquet', 'power.parquet',
         'props.parquet', 'props_log.parquet', 'props_picks.parquet', 'espn_athletes.parquet',
         'edge_snapshots.parquet', 'stints.parquet', 'player_ratings.parquet',      # daily NHL EDGE team stats (NHLEdge, Dec 15 2026)
         'injuries_log.parquet']      # ESPN injury list at every run (NHLLineup.log_injuries, Dec 22 2026)
SITE_FILES = ['predictions.parquet', 'picks.parquet', 'power.parquet', 'props.parquet', 'props_picks.parquet']   # what the website build needs


def _host():
    h = os.environ['DATABRICKS_HOST']
    return h if h.startswith('http') else f'https://{h}'


def _hdr():
    return {'Authorization': f'Bearer {os.environ["DATABRICKS_TOKEN"]}'}


def ensure_volume():
    from databricks import sql
    with sql.connect(server_hostname=os.environ['DATABRICKS_HOST'].replace('https://', ''),
                     http_path=os.environ['DATABRICKS_HTTP_PATH'], access_token=os.environ['DATABRICKS_TOKEN']) as c:
        with c.cursor() as cur:
            cur.execute('CREATE VOLUME IF NOT EXISTS workspace.default.nhl_data')


def push(names=None, create=False):
    if create:          # one-time setup; uses the SQL warehouse, so normal runs skip it
        ensure_volume()
    for f in names or FILES:
        p = os.path.join(PARSED, f)
        if not os.path.exists(p):
            print(f'  skip {f} (not built)')
            continue
        with open(p, 'rb') as fh:
            r = requests.put(f'{_host()}/api/2.0/fs/files{VOLUME}/{f}', headers=_hdr(), params={'overwrite': 'true'},
                             data=fh, timeout=600)
        r.raise_for_status()
        print(f'  pushed {f} ({os.path.getsize(p) / 1e6:.1f} MB)')


def pull(names=None):
    os.makedirs(PARSED, exist_ok=True)
    for f in names or FILES:
        r = requests.get(f'{_host()}/api/2.0/fs/files{VOLUME}/{f}', headers=_hdr(), timeout=600, stream=True)
        if r.status_code == 404:
            print(f'  {f} not in the volume')
            continue
        r.raise_for_status()
        with open(os.path.join(PARSED, f), 'wb') as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
        print(f'  pulled {f}')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    {'push': push, 'pull': pull}.get(sys.argv[1] if len(sys.argv) > 1 else '', lambda: print(__doc__))()
