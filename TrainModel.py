"""
XGBoost ML Model — Nightly Retraining
Trains on completed-game outcomes using KenPom efficiency + tempo features,
home court, rest, and a leak-free pregame rating computed from game results.
Stores trained models as base64 pickle in Databricks.
Generates today's ML predictions after training.

Training data: workspace.default.ml_game_features
  - Seasons 2024-2026 seeded by BackfillHistoricalData.py (season-end KenPom ratings)
  - Current season appended nightly by sync_current_season() (point-in-time ratings
    from prediction_history where available)
"""

import pickle
from statistics import NormalDist
import base64
import json
import numpy as np
import pandas as pd
import requests
from databricks import sql
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
import os
from datetime import datetime, date, timedelta
from dotenv import load_dotenv
import pytz

from team_names import find_team_match, validate_d1_table
import Betting
from BackfillHistoricalData import (FEATURE_TABLE, fetch_espn_games_for_date, team_ratings,
                                    upload_features)

load_dotenv()

DATABRICKS_HOST = os.getenv("DATABRICKS_HOST")
DATABRICKS_HTTP_PATH = os.getenv("DATABRICKS_HTTP_PATH")
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN")

CURRENT_SEASON = 2027
CURRENT_SEASON_START = date(2026, 11, 1)
EASTERN = pytz.timezone('US/Eastern')

SEASON_WEIGHTS = {2027: 3.0, 2026: 1.5, 2025: 0.75, 2024: 0.30}
BOOST_THRESHOLD = 100
BOOST_MULTIPLIER = 2.0

# Tag stored with each prediction so the dashboard can track this model's ATS record separately
MODEL_FAMILY = 'v2'

# Pregame margin rating (online, leak-free): each game nudges both teams toward the observed margin.
RATING_K = 0.30            # update step size (best of sweep in EvaluateModel.py, Nov 2026)
RATING_HCA = 3.0           # home-court points assumed by the rating update
RATING_CARRYOVER = 0.6     # fraction of last season's rating kept at season start
RATING_NON_D1_START = -20.0
RATING_ERR_CAP = 25.0      # cap per-game surprise so blowouts don't swing ratings
REST_CAP = 10

# margin = home - away ; total = home + away
# Ratings/tempo enter as *_rel = value minus that season's team average, because the
# scale drifts between seasons (e.g. early-2027 KenPom tempo avg ~70 vs ~67.5 historically).
# Tested and dropped: "better team controls pace" features, rest days for totals (no holdout improvement).
MARGIN_FEATURES = ['em_diff', 'home_o_rel', 'away_o_rel', 'home_d_rel', 'away_d_rel',
                   'oe_matchup', 'de_matchup', 'home_court', 'rating_diff',
                   'home_rest', 'away_rest', 'min_games_played']
TOTAL_FEATURES  = ['home_o_rel', 'away_o_rel', 'home_d_rel', 'away_d_rel',
                   'home_tempo_rel', 'away_tempo_rel', 'poss_est', 'kp_total_est', 'home_court',
                   'abs_em_diff', 'min_games_played']

# Published totals use the KenPom tempo formula (kp_total_est): in Nov 2026 evaluation the ML total
# model did not beat it on leak-free current-season games. The total model is still trained and
# saved so EvaluateModel.py / the dashboard can keep comparing.
PUBLISH_ML_TOTAL = False

XGBOOST_PARAMS = {
    'n_estimators': 300,
    'max_depth': 3,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'random_state': 42,
    'objective': 'reg:squarederror',
    'verbosity': 0,
}


def name_key(team):
    """
    Team-name key for joining ESPN names with names stored in Databricks. The insert code
    escapes ' as '' — Spark SQL reads 'Saint Mary''s' as two adjacent literals and drops the
    apostrophe, so stored names lack it ("Saint Marys Gaels").
    """
    return team.replace("'", "")


def db_connect():
    return sql.connect(
        server_hostname=DATABRICKS_HOST,
        http_path=DATABRICKS_HTTP_PATH,
        access_token=DATABRICKS_TOKEN,
        _socket_timeout=900,
    )


# =============================================================================
# DATA SYNC + LOADING
# =============================================================================

def load_current_ratings():
    """Load adj_o, adj_d, adj_em, tempo for all teams from the gold rankings table."""
    try:
        conn = db_connect()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT team_name,
                   adj_offensive_efficiency AS adj_o,
                   adj_defensive_efficiency AS adj_d,
                   adj_efficiency_margin    AS adj_em,
                   adj_tempo                AS tempo
            FROM workspace.default_gold.gold_team_rankings
        """)
        df = cursor.fetchall_arrow().to_pandas()
        cursor.close()
        conn.close()
        print(f"  Loaded ratings for {len(df)} teams")
        return df
    except Exception as e:
        print(f"  Error loading current ratings: {e}")
        return pd.DataFrame()


def load_point_in_time_ratings(cursor, start, end):
    """
    Ratings as they were when GamePredictions.py predicted each game (prediction_history).
    Returns {(home_team, away_team): [(game_date, ratings_dict), ...]}.
    """
    cursor.execute(f"""
        SELECT game_date, home_team, away_team, home_oe, home_de, home_adj_em, away_oe, away_de, away_adj_em
        FROM workspace.default.prediction_history
        WHERE game_date BETWEEN '{start - timedelta(days=1)}' AND '{end + timedelta(days=1)}'
          AND home_oe IS NOT NULL AND away_oe IS NOT NULL
    """)
    pit = {}
    for r in cursor.fetchall():
        pit.setdefault((name_key(r[1]), name_key(r[2])), []).append((r[0], {
            'home_adj_o': float(r[3]), 'home_adj_d': float(r[4]), 'home_adj_em': float(r[5]),
            'away_adj_o': float(r[6]), 'away_adj_d': float(r[7]), 'away_adj_em': float(r[8]),
        }))
    return pit


def sync_current_season(ratings_df):
    """Append completed current-season games (through yesterday ET) to FEATURE_TABLE."""
    print("Syncing current-season games...")
    yesterday = datetime.now(EASTERN).date() - timedelta(days=1)
    try:
        conn = db_connect()
        cursor = conn.cursor()
        try:
            cursor.execute(f"SELECT MAX(game_date) FROM {FEATURE_TABLE} WHERE season = {CURRENT_SEASON}")
            last = cursor.fetchone()[0]
        except Exception:
            last = None
        start = (last + timedelta(days=1)) if last else CURRENT_SEASON_START
        if start > yesterday:
            print(f"  Up to date (through {last})")
            cursor.close(); conn.close()
            return
        pit = load_point_in_time_ratings(cursor, start, yesterday)
        cursor.close(); conn.close()
    except Exception as e:
        print(f"  Error preparing sync: {e}")
        return

    records = []
    d = start
    while d <= yesterday:
        for g in fetch_espn_games_for_date(d.strftime('%Y%m%d')):
            h = team_ratings(g['home_team'], ratings_df)
            a = team_ratings(g['away_team'], ratings_df)
            rec = {**g,
                   'home_adj_o': h['adj_o'], 'home_adj_d': h['adj_d'], 'home_adj_em': h['adj_em'], 'home_tempo': h['tempo'],
                   'away_adj_o': a['adj_o'], 'away_adj_d': a['adj_d'], 'away_adj_em': a['adj_em'], 'away_tempo': a['tempo'],
                   'ratings_point_in_time': False}
            gd = date.fromisoformat(g['game_date'])
            for pdate, vals in pit.get((name_key(g['home_team']), name_key(g['away_team'])), []):
                if abs((pdate - gd).days) <= 1:
                    rec.update(vals)
                    rec['ratings_point_in_time'] = True
                    break
            records.append(rec)
        d += timedelta(days=1)

    n_pit = sum(r['ratings_point_in_time'] for r in records)
    print(f"  {len(records)} games {start} → {yesterday} ({n_pit} with point-in-time ratings)")
    upload_features(records, CURRENT_SEASON,
                    delete_where=f"season = {CURRENT_SEASON} AND game_date BETWEEN '{start}' AND '{yesterday}'")


# Live training starts at this season. 2021-22 / 2022-23 rows are in FEATURE_TABLE for research only (added
# Nov 18 2026); they stay out of the live model, and out of Elo's history, until a backtest earns them a place.
FIRST_TRAIN_SEASON = 2024


def load_games(first_season=FIRST_TRAIN_SEASON):
    """All completed games from first_season on (including non-D1 rows) from FEATURE_TABLE."""
    print("Loading game features...")
    try:
        conn = db_connect()
        cursor = conn.cursor()
        cursor.execute(f"SELECT * FROM {FEATURE_TABLE} WHERE actual_home_score IS NOT NULL AND season >= {int(first_season)}")
        df = cursor.fetchall_arrow().to_pandas()
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"  Error loading games: {e}")
        return pd.DataFrame()
    df['game_date'] = pd.to_datetime(df['game_date'])
    for season, cnt in df.groupby('season').size().items():
        print(f"  Season {season}: {cnt} games")
    attach_elo(df)
    return df


ELO_STATE = None   # Elo ratings after the last completed game; set by load_games(), used for today's v3 rows


def attach_elo(df):
    """Point-in-time Elo (Elo.py) for every game, used by v3 only. On failure the column is left blank:
    XGBoost then ignores it and v3 runs as it did before Elo, with a warning."""
    global ELO_STATE
    import Elo
    try:
        df[Elo.FEATURE], ELO_STATE = Elo.build(df, key=name_key)
        print(f"  Elo attached ({df[Elo.FEATURE].notna().sum()} games)")
    except Exception as e:
        df[Elo.FEATURE], ELO_STATE = np.nan, None
        print(f"::warning::Elo unavailable ({type(e).__name__}: {e}); v3 runs without it this time")


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

def add_schedule_features(df):
    """
    Walk all games chronologically and attach, for each game, values known BEFORE tip-off:
      home/away_rating (online margin rating), home/away_rest, home/away_games_played.
    Returns (df, state) where state holds end-of-data ratings / last game dates / counts
    for predicting upcoming games.
    """
    df = df.sort_values(['game_date', 'home_team', 'away_team']).reset_index(drop=True)
    # Keys are name_key(team) so lookups work whether a name carries its apostrophe or not
    df['home_team'] = df['home_team'].map(name_key)
    df['away_team'] = df['away_team'].map(name_key)
    ratings, last_played, played = {}, {}, {}
    season_of = {}
    cols = {k: np.empty(len(df)) for k in
            ('home_rating', 'away_rating', 'home_rest', 'away_rest', 'home_gp', 'away_gp')}

    for i, g in enumerate(df.itertuples(index=False)):
        sides = (('home', g.home_team, g.home_adj_em), ('away', g.away_team, g.away_adj_em))
        for side, team, em in sides:
            if season_of.get(team) != g.season:            # first game of a new season for this team
                if team in ratings:
                    ratings[team] *= RATING_CARRYOVER
                played[team] = 0
                last_played.pop(team, None)
                season_of[team] = g.season
            if team not in ratings:
                ratings[team] = 0.0 if pd.notna(em) else RATING_NON_D1_START
            cols[f'{side}_rating'][i] = ratings[team]
            prev = last_played.get(team)
            cols[f'{side}_rest'][i] = min((g.game_date - prev).days, REST_CAP) if prev is not None else REST_CAP
            cols[f'{side}_gp'][i] = played[team]

        hca = 0.0 if g.neutral_site else RATING_HCA
        expected = ratings[g.home_team] - ratings[g.away_team] + hca
        err = np.clip((g.actual_home_score - g.actual_away_score) - expected, -RATING_ERR_CAP, RATING_ERR_CAP)
        ratings[g.home_team] += RATING_K * err
        ratings[g.away_team] -= RATING_K * err
        for team in (g.home_team, g.away_team):
            last_played[team] = g.game_date
            played[team] += 1

    for k, v in cols.items():
        df[k] = v
    state = {'ratings': ratings, 'last_played': last_played, 'played': played, 'season_of': season_of}
    return df, state


def league_avgs_by_date(df):
    """League-average adj O and tempo as of each row's game date: every team's latest rating on or before that date,
    averaged over the teams seen so far that season. This matches serving, which averages the gold table on the
    morning of the game. (Until Dec 17 2026 training used one per-season value, roughly the preseason average,
    while serving used today's: KenPom tempo falls ~3 and adj O rises ~3-7 over a season, so live poss_est ran
    +2-3.5 possessions and totals ~+1 point high by Dec-Mar. Honest weekly walk-forward, v3 total RMSE / bias:
    2024-25 16.394 +0.88 -> 16.337 +0.07, 2025-26 17.120 +0.94 -> 17.086 -0.01, 2026-27 16.672 +0.37 -> 16.640 +0.12;
    KenPom margin 11.406/11.546/12.029 -> 11.382/11.542/12.031.)"""
    cols = ['season', 'game_date', 'team', 'o', 't']
    long = pd.concat([
        df[['season', 'game_date', 'home_team', 'home_adj_o', 'home_tempo']].set_axis(cols, axis=1),
        df[['season', 'game_date', 'away_team', 'away_adj_o', 'away_tempo']].set_axis(cols, axis=1),
    ]).dropna(subset=['o', 't'])
    long['game_date'] = pd.to_datetime(long['game_date'])
    avgs = {}
    for season, g in long.groupby('season'):
        last = g.groupby(['game_date', 'team'])[['o', 't']].last()
        po = last['o'].unstack().sort_index().ffill()
        pt = last['t'].unstack().sort_index().ffill()
        for d, o, t in zip(po.index, po.mean(axis=1).values, pt.mean(axis=1).values):
            avgs[(season, d)] = (o, t)
    keys = list(zip(df['season'], pd.to_datetime(df['game_date'])))
    pair = [avgs.get(k, (np.nan, np.nan)) for k in keys]
    return (pd.Series([p[0] for p in pair], index=df.index, dtype=float),
            pd.Series([p[1] for p in pair], index=df.index, dtype=float))


def add_matchup_features(df, avg_o=None, avg_tempo=None):
    """
    Derived matchup features. avg_o / avg_tempo default to date-specific league averages of the rows;
    pass explicit values when predicting a handful of upcoming games (today's gold-table means).
    """
    df = df.copy()
    if avg_o is None:
        avg_o, avg_tempo = league_avgs_by_date(df)

    for side in ('home', 'away'):
        df[f'{side}_o_rel'] = df[f'{side}_adj_o'] - avg_o
        df[f'{side}_d_rel'] = df[f'{side}_adj_d'] - avg_o      # avg D == avg O (points per 100 possessions)
        df[f'{side}_tempo_rel'] = df[f'{side}_tempo'] - avg_tempo

    df['em_diff']     = df['home_adj_em'] - df['away_adj_em']
    df['oe_matchup']  = df['home_adj_o'] - df['away_adj_d']
    df['de_matchup']  = df['away_adj_o'] - df['home_adj_d']
    df['home_court']  = (~df['neutral_site'].astype(bool)).astype(float)
    df['rating_diff'] = df['home_rating'] - df['away_rating']
    df['min_games_played'] = np.minimum(df['home_gp'], df['away_gp'])

    # Tempo: KenPom possession estimate and formula total (same method as GamePredictions.py)
    df['poss_est'] = df['home_tempo'] * df['away_tempo'] / avg_tempo
    df['kp_total_est'] = df['poss_est'] / 100 * (df['home_adj_o'] * df['away_adj_d'] / avg_o
                                                 + df['away_adj_o'] * df['home_adj_d'] / avg_o)

    # Mismatch size (blowouts change end-of-game pace: walk-ups, benches, fouling)
    df['abs_em_diff'] = df['em_diff'].abs()

    df['margin'] = df['actual_home_score'] - df['actual_away_score']
    df['total']  = df['actual_home_score'] + df['actual_away_score']
    return df


def build_training_frame(games):
    """Schedule features over ALL games, then keep D1-vs-D1 rows with complete ratings."""
    games, state = add_schedule_features(games)
    need = ['home_adj_em', 'away_adj_em', 'home_tempo', 'away_tempo']
    d1 = games.dropna(subset=need).copy()
    return add_matchup_features(d1), state


def compute_weights(df):
    current_count = int((df['season'] == CURRENT_SEASON).sum())
    weights_map = dict(SEASON_WEIGHTS)

    if current_count >= BOOST_THRESHOLD:
        weights_map[CURRENT_SEASON] = SEASON_WEIGHTS[CURRENT_SEASON] * BOOST_MULTIPLIER
        print(f"  Auto-boost: {current_count} games >= {BOOST_THRESHOLD} → "
              f"current weight {SEASON_WEIGHTS[CURRENT_SEASON]:.1f}x → {weights_map[CURRENT_SEASON]:.1f}x")
    else:
        print(f"  Current season: {current_count} games (boost at {BOOST_THRESHOLD})")

    return df['season'].map(weights_map).fillna(0.1).reset_index(drop=True), weights_map


# =============================================================================
# TRAINING
# =============================================================================

def cv_rmse_xgb(X, y, weights, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    rmses = []
    for tr, val in kf.split(X):
        m = XGBRegressor(**XGBOOST_PARAMS)
        m.fit(X.iloc[tr], y.iloc[tr], sample_weight=weights.iloc[tr])
        preds = m.predict(X.iloc[val])
        rmses.append(float(np.sqrt(np.mean((preds - y.iloc[val].values) ** 2))))
    return float(np.mean(rmses))


def train_model(X, y, weights, model_name):
    """Nightly training. Honest out-of-sample comparisons live in EvaluateModel.py."""
    print(f"\nTraining {model_name}...")
    valid = X.notna().all(axis=1) & y.notna()
    X_c = X[valid].reset_index(drop=True)
    y_c = y[valid].reset_index(drop=True)
    w_c = weights[valid].reset_index(drop=True)
    print(f"  {len(X_c)} samples  ({(~valid).sum()} dropped — NaN)")

    if len(X_c) < 15:
        print(f"  Not enough data yet. Skipping.")
        return None, None, None

    n_splits = min(5, max(3, len(X_c) // 10))
    xgb_rmse = cv_rmse_xgb(X_c, y_c, w_c, n_splits=n_splits)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_c)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    ridge = Ridge(alpha=1.0)
    ridge_rmses = []
    for tr, val in kf.split(X_scaled):
        ridge.fit(X_scaled[tr], y_c.iloc[tr])
        preds = ridge.predict(X_scaled[val])
        ridge_rmses.append(float(np.sqrt(np.mean((preds - y_c.iloc[val].values) ** 2))))
    ridge_rmse = float(np.mean(ridge_rmses))

    print(f"  XGBoost CV RMSE : {xgb_rmse:.2f} pts")
    print(f"  Ridge CV RMSE   : {ridge_rmse:.2f} pts  (baseline)")

    final = XGBRegressor(**XGBOOST_PARAMS)
    final.fit(X_c, y_c, sample_weight=w_c)

    importances = pd.Series(final.feature_importances_, index=X_c.columns)
    top3 = importances.nlargest(3)
    print(f"  Top features: {', '.join(f'{k} ({v:.3f})' for k, v in top3.items())}")

    return final, xgb_rmse, ridge_rmse


# =============================================================================
# MODEL PERSISTENCE
# =============================================================================

def save_model(model, features, model_name, xgb_rmse, ridge_rmse, n_games, weights_used):
    if model is None:
        return
    # Store the feature list with the model so prediction always uses matching columns
    payload = {'model': model, 'features': list(features)}
    model_b64 = base64.b64encode(pickle.dumps(payload)).decode('utf-8')
    version = datetime.now().strftime('%Y%m%d_%H%M%S')
    weights_json = json.dumps({str(k): v for k, v in weights_used.items()}).replace("'", "''")

    try:
        conn = db_connect()
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS workspace.default.ml_models (
                model_name STRING, model_version STRING, model_data STRING,
                training_games INT, xgb_cv_rmse DOUBLE, ridge_cv_rmse DOUBLE,
                season_weights STRING, created_at TIMESTAMP
            ) USING DELTA
        """)
        cursor.execute(f"DELETE FROM workspace.default.ml_models WHERE model_name = '{model_name}'")
        cursor.execute(f"""
            INSERT INTO workspace.default.ml_models VALUES (
                '{model_name}', '{version}', '{model_b64}',
                {n_games}, {xgb_rmse:.4f}, {ridge_rmse:.4f},
                '{weights_json}', current_timestamp()
            )
        """)
        cursor.close()
        conn.close()
        print(f"  Saved {model_name} (RMSE {xgb_rmse:.2f})")
    except Exception as e:
        print(f"  Error saving {model_name}: {e}")


def load_models():
    try:
        conn = db_connect()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT model_name, model_data, model_version, training_games, xgb_cv_rmse, ridge_cv_rmse
            FROM workspace.default.ml_models
            WHERE model_name IN ('margin_model', 'total_model')
        """)
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        models = {}
        for row in rows:
            name, data_b64, version, n_games, xgb_rmse, ridge_rmse = row
            payload = pickle.loads(base64.b64decode(data_b64))
            if not isinstance(payload, dict):
                print(f"  {name} is a legacy model without a feature list — skipping until retrained")
                continue
            models[name] = {
                'model': payload['model'],
                'features': payload['features'],
                'version': version,
                'training_games': n_games,
                'xgb_rmse': xgb_rmse,
                'ridge_rmse': ridge_rmse,
            }
        return models
    except Exception as e:
        print(f"  Error loading models: {e}")
        return {}


# =============================================================================
# PREDICTION GENERATION
# =============================================================================

ATS_CONFIDENCE_HIGH   = 8.0
ATS_CONFIDENCE_MEDIUM = 4.0


def fetch_spreads_from_history(game_date):
    """Pull vegas_spread for today's games from prediction_history (populated by GamePredictions.py)."""
    try:
        conn = db_connect()
        cursor = conn.cursor()
        cursor.execute(f"""
            SELECT home_team, away_team, vegas_spread
            FROM workspace.default.prediction_history
            WHERE game_date = '{game_date}' AND vegas_spread IS NOT NULL
        """)
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        spreads = {(name_key(r[0]), name_key(r[1])): float(r[2]) for r in rows}
        # If ESPN has relabelled home/away since GamePredictions ran (neutral sites), the same game is
        # looked up the other way round: the line from the other team's side is the opposite number
        # (George Mason -13 == Bradley +13). Exact matches above always take precedence.
        for (h, a), s in list(spreads.items()):
            spreads.setdefault((a, h), -s + 0.0)
        return spreads
    except Exception:
        return {}


def fetch_totals_from_history(game_date):
    """O/U lines for today's games from prediction_history (saved by GamePredictions.py), either team order."""
    try:
        conn = db_connect()
        cursor = conn.cursor()
        cursor.execute(f"""
            SELECT home_team, away_team, vegas_total
            FROM workspace.default.prediction_history
            WHERE game_date = '{game_date}' AND vegas_total IS NOT NULL
        """)
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
    except Exception:
        return {}
    totals = {(name_key(r[0]), name_key(r[1])): float(r[2]) for r in rows}
    for (h, a), t in list(totals.items()):
        totals.setdefault((a, h), t)          # a total is the same whichever team is listed home
    return totals


def fetch_todays_games():
    today = datetime.now(EASTERN).strftime('%Y%m%d')
    today_date = today[:4] + '-' + today[4:6] + '-' + today[6:]
    print(f"\nFetching today's games ({today_date})...")
    try:
        url = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard"
        resp = requests.get(url, params={'dates': today, 'limit': 300, 'groups': 50}, timeout=15)
        resp.raise_for_status()
        games, locked = [], 0
        for event in resp.json().get('events', []):
            # Lock: only games that haven't tipped off are (re)predicted. Started and finished
            # games keep the pick made before tip-off (same rule as GamePredictions.py).
            if event['status']['type']['state'] != 'pre':
                locked += 1
                continue
            competition = event['competitions'][0]
            home = away = home_id = away_id = None
            for c in competition['competitors']:
                if c['homeAway'] == 'home':
                    home, home_id = c['team']['displayName'], int(c['team']['id'])
                else:
                    away, away_id = c['team']['displayName'], int(c['team']['id'])
            if home and away:
                games.append({'home_team': home, 'away_team': away, 'game_date': today_date,
                              'home_id': home_id, 'away_id': away_id,   # ESPN ids (= box-score team_id)
                              'neutral_site': bool(competition.get('neutralSite', False)),
                              'venue': (competition.get('venue') or {}).get('fullName')})   # Venue.py
        print(f"  {len(games)} upcoming games")
        if locked:
            print(f"  🔒 {locked} games already started or finished — keeping their v2/v3 picks")
        return games
    except Exception as e:
        print(f"  Error fetching games: {e}")
        return []


def upcoming_feature_rows(games, ratings_df, state):
    """Feature rows for upcoming games, using current KenPom ratings and end-of-data schedule state."""
    today = pd.Timestamp(datetime.now(EASTERN).date())
    rows, cache = [], {}
    look = lambda name: cache[name] if name in cache else cache.setdefault(name, team_ratings(name, ratings_df))
    for game in games:
        h = look(game['home_team'])     # cached per team: the v3 team ratings feed ~130k games through here
        a = look(game['away_team'])
        if h['adj_em'] is None or a['adj_em'] is None:
            missing = game['home_team'] if h['adj_em'] is None else game['away_team']
            print(f"  SKIP (no KenPom match): {game['away_team']} @ {game['home_team']}  — unmatched: {missing}")
            continue
        row = {**game, 'season': CURRENT_SEASON}
        for side, team, r in (('home', game['home_team'], h), ('away', game['away_team'], a)):
            row.update({f'{side}_adj_o': r['adj_o'], f'{side}_adj_d': r['adj_d'],
                        f'{side}_adj_em': r['adj_em'], f'{side}_tempo': r['tempo']})
            # Schedule state is keyed by names as stored in Databricks (apostrophes dropped), while
            # today's games come from ESPN with apostrophes — look up by the shared key.
            key = name_key(team)
            in_season = state['season_of'].get(key) == CURRENT_SEASON
            rating = state['ratings'].get(key, 0.0)
            row[f'{side}_rating'] = rating if in_season else rating * RATING_CARRYOVER
            prev = state['last_played'].get(key) if in_season else None
            row[f'{side}_rest'] = min((today - prev).days, REST_CAP) if prev is not None else REST_CAP
            row[f'{side}_gp'] = state['played'].get(key, 0) if in_season else 0
        row['actual_home_score'] = row['actual_away_score'] = np.nan
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    return add_matchup_features(pd.DataFrame(rows),
                                avg_o=ratings_df['adj_o'].mean(), avg_tempo=ratings_df['tempo'].mean())


def generate_predictions(models, games, ratings_df, state, spreads=None, bet_params=Betting.SCATTER_DEFAULT,
                         totals=None, ou_scatter=Betting.OU_SCATTER_DEFAULT):
    if not models or not games:
        return []
    margin = models.get('margin_model')
    total = models.get('total_model')
    if not margin or (PUBLISH_ML_TOTAL and not total):
        return []

    X = upcoming_feature_rows(games, ratings_df, state)
    if X.empty:
        return []
    pred_margins = margin['model'].predict(X[margin['features']])
    pred_totals = (total['model'].predict(X[total['features']]) if PUBLISH_ML_TOTAL
                   else X['kp_total_est'].values)
    return build_records(X, pred_margins, pred_totals, spreads, margin.get('version', 'unknown'),
                         bet_params=bet_params, totals=totals, ou_scatter=ou_scatter)


# Win probability = Phi(margin / WIN_PROB_SD) (Dec 17 2026; was logistic(margin / 10), too timid: stated 80-90% won ~95%).
# Log loss, logistic/10 -> Phi/11: replay 2024-25 0.5357 -> 0.5157, 2025-26 0.5347 -> 0.5197, live 2026-27 0.5081 -> 0.5041.
# 11.0 is within ~0.002 of the best width in each set. Display only: no bet uses it.
WIN_PROB_SD = 11.0


def build_records(X, pred_margins, pred_totals, spreads, version, extras=None, bet_params=Betting.SCATTER_DEFAULT,
                  totals=None, ou_scatter=Betting.OU_SCATTER_DEFAULT, big_line_rule=False):
    """
    Prediction rows for upload. extras: optional list of dicts merged into each record.
    Each row also carries the model's bet (Betting.make_bet on the stored, rounded margin).
    """
    spreads = spreads or {}
    extras = extras or [{}] * len(X)
    records = []
    for (_, game), pred_margin, pred_total, extra in zip(X.iterrows(), pred_margins, pred_totals, extras):
        pred_margin, pred_total = float(pred_margin), float(pred_total)
        pred_home = (pred_total + pred_margin) / 2
        pred_away = (pred_total - pred_margin) / 2
        win_prob = NormalDist().cdf(pred_margin / WIN_PROB_SD)

        spread = spreads.get((name_key(game['home_team']), name_key(game['away_team'])))  # None = no line, 0 = pick 'em
        ats_edge = abs(pred_margin + spread) if spread is not None else None
        if ats_edge is None:
            ats_conf = 'Low'
        elif ats_edge >= ATS_CONFIDENCE_HIGH:
            ats_conf = 'High'
        elif ats_edge >= ATS_CONFIDENCE_MEDIUM:
            ats_conf = 'Medium'
        else:
            ats_conf = 'Low'

        # Bet on the margin as stored (rounded), the same number grading uses
        bet = Betting.make_bet(game['home_team'], game['away_team'], round(pred_margin, 1), spread, bet_params,
                               big_line_rule=big_line_rule)
        total_line = (totals or {}).get((name_key(game['home_team']), name_key(game['away_team'])))
        ou_bet = Betting.make_ou_bet(round(pred_total, 1), total_line, ou_scatter)

        records.append({
            'game_date':               game['game_date'],
            'home_team':               game['home_team'],
            'away_team':               game['away_team'],
            'ml_predicted_home_score': round(pred_home,   1),
            'ml_predicted_away_score': round(pred_away,   1),
            'ml_predicted_margin':     round(pred_margin, 1),
            'ml_predicted_total':      round(pred_total,  1),
            'ml_win_probability':      round(win_prob,    4),
            'model_version':           version,
            'vegas_spread':            spread,
            'ats_confidence':          ats_conf,
            'neutral_site':            bool(game.get('neutral_site', False)),   # ESPN flag at prediction time
            'vegas_total':             total_line,                              # O/U line; None = not posted
            **Betting.bet_fields(bet),
            **Betting.ou_fields(ou_bet),
            **extra,
        })
    return records


def run_v3(models, df_v2, games_today, ratings_df, state, spreads, bet_params=Betting.SCATTER_DEFAULT,
           totals=None, ou_scatter=Betting.OU_SCATTER_DEFAULT):
    """
    v3 = box-score ratings model blended with the v2 KenPom model (see ModelV3.py).
    Any failure (e.g. box-score data unavailable) skips v3 with an Actions warning; v2 is unaffected.
    """
    import BoxRatings as B
    import ModelV3 as V3
    print("\n" + "=" * 70)
    print("v3 — BOX-SCORE RATINGS + KENPOM BLEND")
    print("=" * 70)
    try:
        print("Building point-in-time box-score ratings...")
        box, bstate = B.build_asof(V3.SEASONS, current_season=CURRENT_SEASON)
        latest = box['game_date'].max().date()
        stale_days = (datetime.now(EASTERN).date() - latest).days
        if stale_days > 2:
            print(f"::warning::v3 skipped — newest box score is {latest} ({stale_days} days old); v2 unaffected")
            return []
        box = B.add_box_features(box)
        df = V3.merge_frames(df_v2, box, name_key)
        df = df[df['season'] >= 2024].reset_index(drop=True)
        # Three-point features for the totals (ThreePoint.py). Failure -> NaN features: v3 totals as before.
        import ThreePoint as TP
        tg_paths = None
        try:
            seasons_3 = sorted(int(s) for s in df['season'].unique())
            tg = B.download_box(seasons_3, current_season=CURRENT_SEASON, datasets=('team_game_stats',))
            tg_paths = {s: tg[('team_game_stats', s)] for s in seasons_3}
            df = TP.attach(df, tg_paths)
            print(f"  3-point features attached to {int(df['exp_h_3par'].notna().sum())} of {len(df)} training games")
        except Exception as e:
            df = TP.blank(df)
            print(f"::warning::3-point features unavailable ({type(e).__name__}: {e}); totals use the old features")
        import RecentForm as RF
        try:      # recent form (last 5 games vs season) for the KenPom total correction; 0 = no change on failure
            df = RF.attach(df, tg_paths)
            print(f"  Recent-form features attached to {int((df['h_pace_dev'] != 0).sum())} of {len(df)} training games")
        except Exception as e:
            df = RF.blank(df)
            print(f"::warning::recent-form features unavailable ({type(e).__name__}: {e}); set to 0")
        import PlayByPlay as PBP
        pbp_summ = pbp_games = None
        try:      # CBBD play-by-play (shot mix + possession timing) for the margin models and the total correction
            pbp_games = pd.concat([pd.read_parquet(p) for p in B.download_box(
                seasons_3, current_season=CURRENT_SEASON, datasets=('games',)).values()], ignore_index=True)
            conn = db_connect(); cur = conn.cursor(); pbp_summ = PBP.load(cur); cur.close(); conn.close()
            df = PBP.attach(df, pbp_summ, pbp_games)
            print(f"  Play-by-play features attached to {int(df['exp_h_secs'].notna().sum())} of {len(df)} training games")
        except Exception as e:
            pbp_summ = None
            df = PBP.blank(df)
            print(f"::warning::play-by-play features unavailable ({type(e).__name__}: {e}); neutral values used")
        import Venue as VN
        venue_vals = None
        try:      # venue scoring effect for the KenPom total correction; 0 = no venue effect on failure
            vgames = pd.concat([pd.read_parquet(p) for p in B.download_box(
                seasons_3, current_season=CURRENT_SEASON, datasets=('games',)).values()], ignore_index=True)
            df = VN.attach(df, vgames)
            venue_vals = VN.upcoming_values(df)
            print(f"  Venue effects attached to {int((df['venue_tot'] != 0).sum())} of {len(df)} training games "
                  f"({len(venue_vals)} venues)")
        except Exception as e:
            df = VN.blank(df)
            print(f"::warning::venue effects unavailable ({type(e).__name__}: {e}); set to 0")
        pbp_fill = df[PBP.FEATURES].median().fillna(0.0)          # missing -> training median (as in the backtest)
        df[PBP.FEATURES] = df[PBP.FEATURES].fillna(pbp_fill)
        weights, weights_used = compute_weights(df)
        box_model = V3.fit_box_model(df, weights, XGBOOST_PARAMS)
        # v3's own KenPom half: v2's features + Elo, trained exactly like v2's margin model (v2 is unchanged)
        kp_features = MARGIN_FEATURES + V3.KP_EXTRA_FEATURES + V3.PBP_FEATURES
        kp_model = XGBRegressor(**XGBOOST_PARAMS).fit(df[kp_features], df['margin'], sample_weight=weights)
        trust, desc = V3.fit_trust(df, CURRENT_SEASON, kp_features, XGBOOST_PARAMS, weights_used)
        print(f"  Box model and v3 KenPom half (with Elo) trained on {len(df)} games (box scores through {latest})")
        print(f"  Trust weights: {desc}")
        try:   # current box-score team ratings for the website (BuildSite.py reads this)
            os.makedirs(os.path.join('site', 'data'), exist_ok=True)
            with open(os.path.join('site', 'data', 'box_ratings.json'), 'w') as fh:
                json.dump({'through': str(latest), 'trust': desc, 'teams': B.export_team_ratings(bstate)}, fh)
        except Exception as e:
            print(f"  (could not write box ratings for the site: {e})")

        import Elo
        import PlayerAvailability as PA
        today_ts = pd.Timestamp(datetime.now(EASTERN).date())

        # ---- fit v3's optional parts once; each one that fails is skipped this run (same fallbacks as before) ----
        tv = tv_model = None
        try:      # Torvik third opinion on the margin (ModelV3.TORVIK_SHARE)
            import TorvikRatings as TV
            conn = db_connect(); cur = conn.cursor()
            tv = TV.load(cur); cur.close(); conn.close()
            tv_model, n_tv = V3.fit_torvik_model(TV.add_features(df, tv), weights, XGBOOST_PARAMS)
            print(f"  Torvik: {V3.TORVIK_SHARE:.0%} of the margin from a Torvik model (trained on {n_tv} games, ratings "
                  f"through {tv['snap'].max().date()})")
        except Exception as e:
            tv_model = None
            print(f"::warning::Torvik unavailable ({type(e).__name__}: {e}); v3 margin uses box + KenPom only this run")
        nn_models = None
        nn_features = list(dict.fromkeys(V3.BOX_FEATURES + MARGIN_FEATURES + V3.KP_EXTRA_FEATURES + V3.TV_MODEL_FEATURES))  # no play-by-play (as backtested)
        try:      # neural-net opinion on the margin (ModelV3.NN_SHARE); Torvik inputs blank if Torvik is unavailable
            dnn = TV.add_features(df, tv) if tv_model is not None else df
            nn_models, n_nn = V3.fit_nn_margin(dnn, nn_features)
            print(f"  Neural net: {V3.NN_SHARE:.0%} of the margin from a small neural net (trained on {n_nn} games)")
        except Exception as e:
            nn_models = None
            print(f"::warning::neural net unavailable ({type(e).__name__}: {e}); v3 margin without it this run")
        kp_fix_model = None
        try:      # KenPom total correction (ModelV3.fit_kp_fix): formula calibration + 3-point features
            kp_fix_model, n_fix = V3.fit_kp_fix(df, weights)
            print(f"  v3 total: KenPom formula correction trained on {n_fix} games")
        except Exception as e:
            kp_fix_model = None
            print(f"::warning::KenPom total correction model unavailable ({type(e).__name__}: {e}); formula as before")
        kp_bias = 0.0
        try:
            kp_bias, n_kp = V3.kp_total_bias(df, CURRENT_SEASON, kp_fix_model)
            print(f"  v3 total: KenPom formula scoring-level correction {-kp_bias:+.2f} pts "
                  f"(last {V3.KP_TOTAL_BIAS_DAYS} days, {n_kp} games, shrunk)")
        except Exception as e:
            kp_bias = 0.0
            print(f"::warning::KenPom total correction unavailable ({type(e).__name__}: {e}); uncorrected this run")
        total_model, bias = None, 0.0
        try:
            total_model = V3.fit_box_total_model(df, weights, XGBOOST_PARAMS)
            bias, n_bias = V3.total_bias(total_model, df, CURRENT_SEASON)
            print(f"  v3 total: {1 - V3.BOX_TOTAL_SHARE:.0%} KenPom formula + {V3.BOX_TOTAL_SHARE:.0%} box-score total "
                  f"(box bias {bias:+.2f} pts on {n_bias} recent games, subtracted)")
        except Exception as e:
            total_model = None
            print(f"::warning::v3 own total unavailable ({type(e).__name__}: {e}); using the KenPom total this run")

        def v3_predict(games, quiet=False, neutral=False):
            """v3 margin + total for a list of games (dicts like fetch_todays_games). neutral=True (team ratings):
            no rest edge and no player-availability change for either side. None if no game could be built."""
            X = upcoming_feature_rows(games, ratings_df, state)
            if X.empty:
                return None
            if neutral:
                X['home_rest'] = X['away_rest'] = REST_CAP
            X[Elo.FEATURE] = [Elo.upcoming(ELO_STATE, CURRENT_SEASON, name_key(r['home_team']), name_key(r['away_team']),
                                           bool(r.get('neutral_site', False))) for r in X.to_dict('records')]
            Xb = B.upcoming_rows(X.to_dict('records'), bstate)
            if Xb.empty:
                return None
            if neutral:
                for f in PA.FEATURES:
                    Xb[f] = 0.0
            else:
                try:      # who sat each team's most recent game vs. who usually plays (0 = no change on failure)
                    logs = B.download_box([CURRENT_SEASON], current_season=CURRENT_SEASON, datasets=('player_game_logs',))
                    Xb = PA.attach_upcoming(Xb, logs[('player_game_logs', CURRENT_SEASON)])
                    big = Xb.loc[Xb[['home_chg_gs_last', 'away_chg_gs_last']].abs().max(axis=1) >= 8]
                    print(f"  Player availability attached; {len(big)} game(s) with a big lineup change since the last game")
                except Exception as e:
                    for f in PA.FEATURES:
                        Xb[f] = 0.0
                    print(f"::warning::player availability unavailable for today ({type(e).__name__}: {e}); using 0")
            try:
                Xb = TP.attach_upcoming(Xb, tg_paths[CURRENT_SEASON])
                if not quiet:
                    print(f"  3-point features attached to {int(Xb['exp_h_3par'].notna().sum())} of {len(Xb)} games today")
            except Exception as e:
                Xb = TP.blank(Xb)
                if not quiet:
                    print(f"::warning::3-point features unavailable for today ({type(e).__name__}: {e})")
            try:
                Xb = RF.attach_upcoming(Xb, tg_paths[CURRENT_SEASON])
            except Exception as e:
                Xb = RF.blank(Xb)
                if not quiet:
                    print(f"::warning::recent-form features unavailable for today ({type(e).__name__}: {e}); set to 0")
            try:
                if pbp_summ is None:
                    raise RuntimeError('no play-by-play data this run')
                Xb = PBP.attach_upcoming(Xb, pbp_summ, pbp_games, CURRENT_SEASON)
            except Exception as e:
                Xb = PBP.blank(Xb)
                if not quiet:
                    print(f"::warning::play-by-play features unavailable for today ({type(e).__name__}: {e})")
            Xb[PBP.FEATURES] = Xb[PBP.FEATURES].fillna(pbp_fill)
            Xb = VN.attach_upcoming(Xb, venue_vals) if venue_vals else VN.blank(Xb)
            if not quiet and venue_vals:
                print(f"  Venue effects: {int((Xb['venue_tot'] != 0).sum())} of {len(Xb)} games at a known venue")
            if not quiet and len(X) > len(Xb):
                print(f"  {len(X) - len(Xb)} game(s) skipped — team not in box-score ratings yet")
            kp = kp_model.predict(Xb[kp_features])
            bx = box_model.predict(Xb[V3.BOX_M_FEATURES])
            share = trust(Xb['box_min_gp'].values)
            blended = share * bx + (1 - share) * kp
            Xt = None
            if tv_model is not None:
                try:
                    Xt = TV.add_features(Xb.assign(game_date=today_ts, season=CURRENT_SEASON), tv)
                    has_tv = Xt['tv_em_diff'].notna().values
                    blended = np.where(has_tv, (1 - V3.TORVIK_SHARE) * blended
                                       + V3.TORVIK_SHARE * tv_model.predict(Xt[V3.TV_MODEL_FEATURES]), blended)
                    if not quiet:
                        print(f"  Torvik applied to {int(has_tv.sum())} of {len(Xb)} games")
                except Exception as e:
                    print(f"::warning::Torvik unavailable ({type(e).__name__}: {e}); v3 margin uses box + KenPom only")
            if nn_models is not None:
                try:
                    nn = V3.predict_nn_margin(nn_models, Xt if Xt is not None else Xb, nn_features)
                    blended = (1 - V3.NN_SHARE) * np.asarray(blended, dtype=float) + V3.NN_SHARE * nn
                    if not quiet:
                        print(f"  Neural net applied to {len(Xb)} games")
                except Exception as e:
                    print(f"::warning::neural net unavailable ({type(e).__name__}: {e}); v3 margin without it")
            # v3's own total: 75% KenPom tempo formula (+ correction) + 25% bias-corrected box-score total model
            kp_tot = Xb['kp_total_est'].values.astype(float)
            if kp_fix_model is not None:
                fix = V3.kp_fix(kp_fix_model, Xb)
                kp_tot = kp_tot + fix
                if not quiet:
                    print(f"  v3 total: KenPom formula correction applied to {int((fix != 0).sum())} of {len(Xb)} games "
                          f"today (mean {fix.mean():+.2f}, range {fix.min():+.1f} to {fix.max():+.1f} pts)")
            kp_tot = kp_tot - kp_bias
            if total_model is not None:
                box_tot = total_model.predict(Xb[V3.BOX_TOTAL_FEATURES]) - bias
                v3_tot = V3.BOX_TOTAL_SHARE * box_tot + (1 - V3.BOX_TOTAL_SHARE) * kp_tot
            else:
                box_tot, v3_tot = [None] * len(Xb), kp_tot
            return {'Xb': Xb, 'kp': kp, 'bx': bx, 'share': share, 'margin': np.asarray(blended, dtype=float),
                    'kp_tot': kp_tot, 'box_tot': box_tot, 'total': np.asarray(v3_tot, dtype=float)}

        # ---- today's games ----
        records = []
        p = v3_predict(games_today) if games_today else None
        if p is not None:
            Xb, bx, kp, share, blended = p['Xb'], p['bx'], p['kp'], p['share'], p['margin']
            box_tot, kp_tot, v3_tot = p['box_tot'], p['kp_tot'], p['total']
            # Pace stretch for totals (ModelV3.pace_stretches): learned from this season's stored pregame predictions.
            # Failure -> totals as before. Today's games only (team ratings / v3_predict unchanged).
            paces, full_adj, tot_adj, mar_adj = None, np.zeros(len(Xb)), [None] * len(Xb), [None] * len(Xb)
            poss = Xb['poss_est'].values.astype(float)
            try:
                conn = db_connect(); cur = conn.cursor()
                paces = V3.pace_stretches(cur, df, CURRENT_SEASON, PREDICTIONS_TABLE, name_key)
                cur.close(); conn.close()
                c_t, mu_t, n_t = paces['total']
                full_adj = np.nan_to_num(c_t * (poss - mu_t))
                v3_tot = np.asarray(v3_tot, dtype=float) + full_adj
                tot_adj = [round(float(x), 2) for x in full_adj]
                print(f"  Total pace stretch: {c_t:+.3f} pts per possession vs {mu_t:.1f} (learned from {n_t} stored "
                      f"games, shrunk); today's moves {full_adj.min():+.1f} to {full_adj.max():+.1f}")
            except Exception as e:
                paces, full_adj = None, np.zeros(len(Xb))
                print(f"::warning::total pace stretch unavailable ({type(e).__name__}: {e}); totals unstretched")
            if paces is not None:
                try:      # margin pace stretch: bigger margins in fast games (the 1H margin inherits it)
                    c_m, mu_m, n_m = paces['margin']
                    madj = np.nan_to_num(c_m * blended * (poss - mu_m))
                    blended = np.asarray(blended, dtype=float) + madj
                    mar_adj = [round(float(x), 2) for x in madj]
                    print(f"  Margin pace stretch: {c_m:+.4f} x margin per possession vs {mu_m:.1f} (learned from {n_m} "
                          f"stored games, shrunk); today's moves {madj.min():+.1f} to {madj.max():+.1f}")
                except Exception as e:
                    print(f"::warning::margin pace stretch unavailable ({type(e).__name__}: {e}); margins unstretched")
            # Shot quality / shooting luck (ShotQuality.py, Dec 2026): marks down teams that have shot better than their
            # shots deserve, up teams that create better shots. Failure -> margin as before. The 1H margin inherits it.
            shot_adj = [None] * len(Xb)
            try:
                import ShotQuality as SQ
                conn = db_connect(); cur = conn.cursor()
                shot_tg = SQ.load(cur); cur.close(); conn.close()
                sadj, _, _ = SQ.margin_adjust(shot_tg, Xb['home_id'].values, Xb['away_id'].values,
                                              Betting.season_start_for(today_ts))
                blended = np.asarray(blended, dtype=float) + sadj
                shot_adj = [round(float(x), 2) for x in sadj]
                print(f"  Shot quality: margin moved for {int((sadj != 0).sum())} of {len(Xb)} games today "
                      f"({sadj.min():+.1f} to {sadj.max():+.1f}; {len(shot_tg)} saved team-games)")
            except Exception as e:
                print(f"::warning::shot quality unavailable ({type(e).__name__}: {e}); margin without it this run")
            # First-half scores for the 1H tab (display only, no bets). Any failure leaves them blank this run.
            h1_home = h1_away = [None] * len(Xb)
            h1_adj = [None] * len(Xb)
            try:
                conn = db_connect(); cur = conn.cursor()
                halves = V3.load_halves(cur); cur.close(); conn.close()
                h1 = V3.fit_h1(df, halves, compute_weights, XGBOOST_PARAMS, TOTAL_FEATURES + V3.THREE_FEATURES)
                h1_home, h1_away = V3.predict_h1(h1, Xb, blended, v3_tot)
                print(f"  1H: margin x{h1['margin_share']:.3f}, scoring x{h1['total_share']:.3f} "
                      f"(measured on {h1['n']} games with first-half scores)")
                if paces is not None:
                    # Whole 1H pace effect = target; part of it already came in through the stretched full total
                    c_h, mu_h, n_h = paces['h1']
                    target = np.nan_to_num(c_h * (poss - mu_h))
                    extra = target - 0.5 * h1['total_share'] * full_adj
                    h1_home, h1_away = np.asarray(h1_home) + extra / 2, np.asarray(h1_away) + extra / 2
                    h1_adj = [round(float(x), 2) for x in target]
                    print(f"  1H pace stretch: {c_h:+.3f} pts per possession vs {mu_h:.1f} (learned from {n_h} stored "
                          f"games, shrunk); today's 1H moves {target.min():+.1f} to {target.max():+.1f}")
            except Exception as e:
                print(f"::warning::1H predictions unavailable ({type(e).__name__}: {e})")
            extras = [{'box_margin': round(float(b), 1), 'kp_margin': round(float(k), 1), 'box_share': round(float(s), 3),
                       'box_total': None if bt is None else round(float(bt), 1), 'kp_total': round(float(kt), 1),
                       'h1_home_score': None if hh is None else round(float(hh), 1),
                       'h1_away_score': None if ha is None else round(float(ha), 1),
                       'total_pace_adj': ta, 'h1_pace_adj': pa, 'margin_pace_adj': ma, 'margin_shot_adj': sa}
                      for b, k, s, bt, kt, hh, ha, ta, pa, ma, sa in zip(bx, kp, share, box_tot, kp_tot, h1_home, h1_away,
                                                                        tot_adj, h1_adj, mar_adj, shot_adj)]
            records = build_records(Xb, blended, v3_tot, spreads,
                                    f"v3_{datetime.now().strftime('%Y%m%d')}", extras, bet_params=bet_params,
                                    totals=totals, ou_scatter=ou_scatter, big_line_rule=True)

        # ---- v3 team ratings for the website (separate: a failure here never touches today's picks) ----
        try:
            ratings = v3_team_ratings(v3_predict, df)
            upload_team_ratings(ratings)
        except Exception as e:
            print(f"::warning::v3 team ratings skipped ({type(e).__name__}: {e}); picks unaffected")
        return records
    except Exception as e:
        print(f"::warning::v3 skipped ({type(e).__name__}: {e}); v2 predictions unaffected")
        return []


TEAM_RATINGS_TABLE = 'workspace.default.v3_team_ratings'


def v3_team_ratings(v3_predict, df):
    """
    v3's own team ratings (website Team Ratings page), per 100 possessions.
    Every D1 team that has played a D1 game this season plays every other one on a neutral court, both ways
    round (~130k imaginary games), with no rest edge and no player-availability change. Each game's v3 margin
    and total give both teams' points; dividing by that game's expected possessions gives points per 100.
      Off = points per 100 scored minus the D1 average      (higher = better)
      Def = D1 average minus points per 100 allowed         (higher = better: points prevented)
      Net = Off + Def; Tempo = average expected possessions. Everyone plays the same field, so no schedule bias.
    """
    cur = df[df['season'] == CURRENT_SEASON]
    teams = {}
    for side in ('home', 'away'):
        for name, tid in zip(cur[f'{side}_team'], cur[f'{side}_team_id']):
            if pd.notna(tid):
                teams.setdefault(int(tid), name)
    ids = sorted(teams)
    today = datetime.now(EASTERN).strftime('%Y-%m-%d')
    games = [{'home_team': teams[h], 'away_team': teams[a], 'home_id': h, 'away_id': a,
              'game_date': today, 'neutral_site': True} for h in ids for a in ids if h != a]
    print(f"\nv3 team ratings: {len(ids)} teams, {len(games)} neutral-court games (each pair both ways)")
    p = v3_predict(games, quiet=True, neutral=True)
    if p is None:
        raise RuntimeError('no rating games could be built')
    Xb, m, t = p['Xb'], p['margin'], p['total']
    poss = Xb['poss_est'].values.astype(float)
    ok = np.isfinite(m) & np.isfinite(t) & np.isfinite(poss) & (poss > 0)
    h_ids, a_ids = Xb['home_id'].values.astype(int)[ok], Xb['away_id'].values.astype(int)[ok]
    h_pts, a_pts = ((t + m) / 2 / poss * 100)[ok], ((t - m) / 2 / poss * 100)[ok]
    long = pd.DataFrame({'team_id': np.concatenate([h_ids, a_ids]),
                         'scored': np.concatenate([h_pts, a_pts]), 'allowed': np.concatenate([a_pts, h_pts]),
                         'poss': np.concatenate([poss[ok], poss[ok]])})
    r = long.groupby('team_id').agg(scored=('scored', 'mean'), allowed=('allowed', 'mean'),
                                    tempo=('poss', 'mean'), games=('poss', 'size')).reset_index()
    avg = r['scored'].mean()
    r['off'] = r['scored'] - avg
    r['def'] = avg - r['allowed']
    r['net'] = r['off'] + r['def']
    r['rank'] = r['net'].rank(ascending=False, method='min').astype(int)
    r['team_name'] = r['team_id'].map(teams)
    r = r.sort_values('rank').reset_index(drop=True)
    top = ', '.join(f"{n} {v:+.1f}" for n, v in zip(r['team_name'].head(5), r['net'].head(5)))
    print(f"  rated {len(r)} teams (D1 average {avg:.1f} pts/100); top 5: {top}")
    return r[['rank', 'team_id', 'team_name', 'net', 'off', 'def', 'tempo']]


def upload_team_ratings(r):
    """Store today's v3 team ratings (one set per day; a rerun replaces that day's set). BuildSite reads the newest."""
    today = datetime.now(EASTERN).strftime('%Y-%m-%d')
    conn = db_connect(); cursor = conn.cursor()
    cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS {TEAM_RATINGS_TABLE} (
            as_of DATE, team_rank INT, team_id INT, team_name STRING,
            net DOUBLE, off DOUBLE, def DOUBLE, tempo DOUBLE, generated_at TIMESTAMP
        ) USING DELTA
    """)
    cursor.execute(f"DELETE FROM {TEAM_RATINGS_TABLE} WHERE as_of = DATE'{today}'")
    rows = ', '.join(
        f"(DATE'{today}', {int(x['rank'])}, {int(x['team_id'])}, '{str(x['team_name']).replace(chr(39), chr(39) * 2)}', "
        f"{x['net']:.2f}, {x['off']:.2f}, {x['def']:.2f}, {x['tempo']:.2f}, current_timestamp())"
        for x in r.to_dict('records'))
    cursor.execute(f"INSERT INTO {TEAM_RATINGS_TABLE} VALUES {rows}")
    cursor.close(); conn.close()
    print(f"  saved {len(r)} v3 team ratings for {today}")


PREDICTIONS_TABLE = 'workspace.default.ml_predictions'


def upload_predictions(records, family=MODEL_FAMILY, table=PREDICTIONS_TABLE):
    """
    Upsert (MERGE) this model's predictions: a game already stored for this date + family is
    updated in place, a new game is inserted, and every other row (e.g. games that have already
    started, which fetch_todays_games leaves out) is untouched.
    """
    if not records:
        print(f"  No {family} predictions to upload")
        return
    game_date = records[0]['game_date']
    print(f"Uploading {len(records)} {family} predictions for {game_date}...")
    try:
        conn = db_connect()
        cursor = conn.cursor()
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {table} (
                game_date DATE, home_team STRING, away_team STRING,
                ml_predicted_home_score DOUBLE, ml_predicted_away_score DOUBLE,
                ml_predicted_margin DOUBLE, ml_predicted_total DOUBLE,
                ml_win_probability DOUBLE, model_version STRING, generated_at TIMESTAMP,
                vegas_spread DOUBLE, ats_confidence STRING,
                actual_home_score INT, actual_away_score INT, ml_ats_correct INT
            ) USING DELTA
        """)
        for col_def in [
            "vegas_spread DOUBLE", "ats_confidence STRING",
            "actual_home_score INT", "actual_away_score INT", "ml_ats_correct INT",
            "model_family STRING",
            # v3 components: box-score model margin, KenPom (v2) model margin, weight on the box model
            "box_margin DOUBLE", "kp_margin DOUBLE", "box_share DOUBLE",
            "neutral_site BOOLEAN",   # ESPN's neutral flag at prediction time (no home court when True)
        ]:
            try:
                cursor.execute(f"ALTER TABLE {table} ADD COLUMNS ({col_def})")
            except Exception:
                pass
        Betting.ensure_bet_columns(cursor, table)
        Betting.ensure_ou_columns(cursor, table)
        for col_def in ("box_total DOUBLE", "kp_total DOUBLE", "h1_home_score DOUBLE", "h1_away_score DOUBLE",
                        "total_pace_adj DOUBLE", "h1_pace_adj DOUBLE", "margin_pace_adj DOUBLE", "margin_shot_adj DOUBLE"):
            try:
                cursor.execute(f"ALTER TABLE {table} ADD COLUMNS ({col_def})")
            except Exception:
                pass

        # One source row per game (v2 and v3 are stored side by side, matched by family).
        # Team names are compared with apostrophes stripped: stored names have lost them
        # (see name_key), and the same escaping is used here so new rows match old ones.
        num = lambda v: 'NULL' if v is None else v
        # Spread bet columns, the O/U line and the O/U bet columns travel together through the MERGE
        extra_cols = Betting.BET_COLUMNS + [('vegas_total', 'DOUBLE')] + Betting.OU_COLUMNS \
                     + [('box_total', 'DOUBLE'), ('kp_total', 'DOUBLE')] \
                     + [('h1_home_score', 'DOUBLE'), ('h1_away_score', 'DOUBLE'), ('total_pace_adj', 'DOUBLE'), ('h1_pace_adj', 'DOUBLE'), ('margin_pace_adj', 'DOUBLE'),
                        ('margin_shot_adj', 'DOUBLE')]   # v3 only (NULL for v2)
        bet_names = [c for c, _ in extra_cols]
        bet_casts = ', '.join(f"CAST({c} AS {kind}) AS {c}" for c, kind in extra_cols)
        rows, seen = [], set()
        for rec in records:
            key = (rec['game_date'], name_key(rec['home_team']), name_key(rec['away_team']))
            if key in seen:
                continue
            seen.add(key)
            he = rec['home_team'].replace("'", "''")
            ae = rec['away_team'].replace("'", "''")
            rows.append(f"""(
                '{rec['game_date']}', '{he}', '{ae}',
                {rec['ml_predicted_home_score']}, {rec['ml_predicted_away_score']},
                {rec['ml_predicted_margin']}, {rec['ml_predicted_total']},
                {rec['ml_win_probability']}, '{rec['model_version']}',
                {num(rec['vegas_spread'])}, '{rec['ats_confidence']}', '{family}',
                {num(rec.get('box_margin'))}, {num(rec.get('kp_margin'))}, {num(rec.get('box_share'))},
                {Betting.sql_value(bool(rec.get('neutral_site', False)))},
                {', '.join(Betting.sql_value(rec.get(c)) for c in bet_names)})""")
        value_cols = ('game_date, home_team, away_team, ml_predicted_home_score, ml_predicted_away_score, '
                      'ml_predicted_margin, ml_predicted_total, ml_win_probability, model_version, '
                      'vegas_spread, ats_confidence, model_family, box_margin, kp_margin, box_share, neutral_site, '
                      + ', '.join(bet_names))
        cursor.execute(f"""
            MERGE INTO {table} AS t
            USING (
                SELECT CAST(game_date AS DATE) AS game_date, home_team, away_team,
                       CAST(ml_predicted_home_score AS DOUBLE) AS ml_predicted_home_score,
                       CAST(ml_predicted_away_score AS DOUBLE) AS ml_predicted_away_score,
                       CAST(ml_predicted_margin AS DOUBLE) AS ml_predicted_margin,
                       CAST(ml_predicted_total AS DOUBLE) AS ml_predicted_total,
                       CAST(ml_win_probability AS DOUBLE) AS ml_win_probability,
                       model_version, CAST(vegas_spread AS DOUBLE) AS vegas_spread,
                       ats_confidence, model_family,
                       CAST(box_margin AS DOUBLE) AS box_margin, CAST(kp_margin AS DOUBLE) AS kp_margin,
                       CAST(box_share AS DOUBLE) AS box_share, CAST(neutral_site AS BOOLEAN) AS neutral_site, {bet_casts}
                FROM VALUES {', '.join(rows)} AS v({value_cols})
            ) AS s
            ON  t.game_date = s.game_date
            AND REPLACE(t.home_team, CHR(39), '') = REPLACE(s.home_team, CHR(39), '')
            AND REPLACE(t.away_team, CHR(39), '') = REPLACE(s.away_team, CHR(39), '')
            AND COALESCE(t.model_family, 'v1') = s.model_family
            WHEN MATCHED THEN UPDATE SET
                ml_predicted_home_score = s.ml_predicted_home_score,
                ml_predicted_away_score = s.ml_predicted_away_score,
                ml_predicted_margin = s.ml_predicted_margin,
                ml_predicted_total = s.ml_predicted_total,
                ml_win_probability = s.ml_win_probability,
                model_version = s.model_version,
                generated_at = current_timestamp(),
                vegas_spread = s.vegas_spread,
                ats_confidence = s.ats_confidence,
                box_margin = s.box_margin, kp_margin = s.kp_margin, box_share = s.box_share,
                neutral_site = s.neutral_site,
                {', '.join(f'{c} = s.{c}' for c in bet_names)}
            WHEN NOT MATCHED THEN INSERT
                (game_date, home_team, away_team,
                 ml_predicted_home_score, ml_predicted_away_score,
                 ml_predicted_margin, ml_predicted_total,
                 ml_win_probability, model_version, generated_at,
                 vegas_spread, ats_confidence,
                 actual_home_score, actual_away_score, ml_ats_correct, model_family,
                 box_margin, kp_margin, box_share, neutral_site, {', '.join(bet_names)})
            VALUES
                (s.game_date, s.home_team, s.away_team,
                 s.ml_predicted_home_score, s.ml_predicted_away_score,
                 s.ml_predicted_margin, s.ml_predicted_total,
                 s.ml_win_probability, s.model_version, current_timestamp(),
                 s.vegas_spread, s.ats_confidence,
                 NULL, NULL, NULL, s.model_family,
                 s.box_margin, s.kp_margin, s.box_share, s.neutral_site, {', '.join(f's.{c}' for c in bet_names)})
        """)
        cursor.close()
        conn.close()
        print(f"  Uploaded {len(rows)} predictions (updated or added; started games untouched)")
    except Exception as e:
        print(f"  Error uploading predictions: {e}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("ML MODEL — NIGHTLY RETRAINING")
    print("=" * 70)
    print(f"Date: {datetime.now().strftime('%B %d, %Y %H:%M')}\n")

    if not all([DATABRICKS_HOST, DATABRICKS_HTTP_PATH, DATABRICKS_TOKEN]):
        print("Databricks credentials not found. Exiting.")
        return

    ratings_df = load_current_ratings()
    if ratings_df.empty:
        print("Could not load ratings. Exiting.")
        return
    validate_d1_table(ratings_df)   # warns if a KenPom team has no ESPN school in d1_teams.py

    # 1. Sync + load training data
    sync_current_season(ratings_df)
    games = load_games()
    if games.empty:
        print("\nNo training data yet. Exiting.")
        return

    # 2. Build features (schedule state is also needed to predict today's games)
    df, state = build_training_frame(games)
    print(f"  {len(df)} D1-vs-D1 games with complete features")
    weights, weights_used = compute_weights(df)
    df = df.reset_index(drop=True)

    # 3-4. Train margin + total models
    margin_model, margin_xgb, margin_ridge = train_model(
        df[MARGIN_FEATURES], df['margin'], weights, "Margin (home - away)")
    total_model, total_xgb, total_ridge = train_model(
        df[TOTAL_FEATURES], df['total'], weights, "Total (home + away)")

    # 5. Save to Databricks
    print("\nSaving models...")
    n_games = len(df)
    save_model(margin_model, MARGIN_FEATURES, 'margin_model', margin_xgb, margin_ridge, n_games, weights_used)
    save_model(total_model, TOTAL_FEATURES, 'total_model', total_xgb, total_ridge, n_games, weights_used)

    # 6. Generate today's predictions from saved models
    models = load_models()
    if not models:
        print("\nNo trained models found.")
        return

    games_today = fetch_todays_games()
    today_date = games_today[0]['game_date'] if games_today else datetime.now(EASTERN).strftime('%Y-%m-%d')
    spreads = fetch_spreads_from_history(today_date)
    print(f"  Loaded spreads for {len(spreads)} games from prediction_history")
    totals = fetch_totals_from_history(today_date)
    print(f"  Loaded O/U lines for {len(totals) // 2} games from prediction_history")
    try:
        conn = db_connect(); cursor = conn.cursor()
        bet_params = Betting.fit_for_run(cursor, today_date)
        ou_scatter = Betting.fit_ou_for_run(cursor, today_date)
        cursor.close(); conn.close()
    except Exception as e:
        bet_params, ou_scatter = Betting.SCATTER_DEFAULT, Betting.OU_SCATTER_DEFAULT
        print(f"  Could not fit the bet scatter ({e}); using the defaults")
    prediction_records = generate_predictions(models, games_today, ratings_df, state, spreads=spreads,
                                              bet_params=bet_params, totals=totals, ou_scatter=ou_scatter)
    upload_predictions(prediction_records)

    # 6b. v3 (box-score ratings + KenPom blend), published alongside v2
    v3_records = run_v3(models, df, games_today, ratings_df, state, spreads, bet_params=bet_params,
                        totals=totals, ou_scatter=ou_scatter)
    import ModelV3
    upload_predictions(v3_records, family=ModelV3.MODEL_FAMILY)
    if v3_records:
        print(f"\n  v3 picks ({len(v3_records)} games):")
        for rec in v3_records:
            print(f"    {rec['away_team']} @ {rec['home_team']}:  v3 {rec['ml_predicted_margin']:+.1f}  "
                  f"(box {rec['box_margin']:+.1f}, KenPom {rec['kp_margin']:+.1f}, box share {rec['box_share']:.2f})")

    # 7. Summary
    print("\n" + "=" * 70)
    if prediction_records:
        print(f"ML PREDICTIONS — {prediction_records[0]['game_date']}")
        print("=" * 70)
        for rec in prediction_records:
            winner = rec['home_team'] if rec['ml_predicted_margin'] > 0 else rec['away_team']
            print(f"  {rec['away_team']} @ {rec['home_team']}")
            print(f"    {winner} wins  {rec['ml_win_probability']:.0%}  |  "
                  f"Score: {rec['ml_predicted_home_score']:.0f}-{rec['ml_predicted_away_score']:.0f}  "
                  f"Total: {rec['ml_predicted_total']:.0f}")
    else:
        print("No ML predictions generated.")
    print("=" * 70)


if __name__ == "__main__":
    main()
