"""Inference for SG Parking Finder's trained short-horizon models.

Copy to src/forecasting.py. Load only joblib files you trained yourself.
History is expected in data/parking_history.db (availability_history table).
"""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import holidays
import joblib

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / 'models'
DB_PATH = ROOT / 'data' / 'parking_history.db'
SGT = 'Asia/Singapore'
FEATURES = ['current_ratio', 'lag15_ratio', 'lag30_ratio', 'lag60_ratio',
            'change_15m', 'change_30m', 'change_60m',
            'hour_sin', 'hour_cos', 'weekday', 'is_weekend',
            'is_holiday', 'total_lots', 'carpark_mean_ratio']
SG_HOLIDAYS = holidays.Singapore()


def sgt(value):
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        return pd.NaT
    return ts.tz_localize(SGT) if ts.tzinfo is None else ts.tz_convert(SGT)


def load_recent_history(carpark_ids, now=None, db_path=DB_PATH):
    """Read recent historical observations; SQLite timestamps are ISO offset-aware."""
    ids = sorted({str(x).strip().upper() for x in carpark_ids})
    if not ids:
        return pd.DataFrame(columns=['car_park_no','timestamp','lots_available','total_lots'])
    if not Path(db_path).exists():
        raise FileNotFoundError(f'History database missing: {db_path}')
    now = sgt(now if now is not None else pd.Timestamp.now(tz=SGT))
    # Broad timestamp scan with indexed carpark filter; avoid depending on
    # SQLite parsing of offset-aware timestamp strings.
    placeholders = ','.join('?' for _ in ids)
    query = (f'SELECT car_park_no, timestamp, lots_available, total_lots '
             f'FROM availability_history WHERE car_park_no IN ({placeholders})')
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=ids)
    if df.empty:
        return df
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce').dt.tz_convert(SGT)
    df = df.dropna(subset=['timestamp'])
    return df[(df.timestamp <= now) & (df.timestamp >= now - pd.Timedelta(hours=2))].copy()


def _recent_ratio(history, carpark_id, at, tolerance_minutes=8):
    """Latest observation at/before `at`, within the training tolerance."""
    subset = history[(history.car_park_no == carpark_id) &
                     (history.timestamp <= at) &
                     (history.timestamp >= at - pd.Timedelta(minutes=tolerance_minutes))]
    if subset.empty:
        return np.nan
    row = subset.loc[subset.timestamp.idxmax()]
    total, lots = float(row.total_lots), float(row.lots_available)
    return lots / total if total > 0 and 0 <= lots <= total else np.nan


def predict_one(carpark_no, available_lots, total_lots, updated_at,
                target_time, history, model_dir=MODEL_DIR,
                freshness_minutes=10, lag_tolerance_minutes=8):
    """Return prediction details or a reason prediction is unavailable.

    Only exact trained horizons (15, 30, 60, 120 min from source update)
    are supported. 15 min uses persistence. Other horizons use trained ML.
    """
    carpark_id = str(carpark_no).strip().upper()
    result = {'car_park_no': carpark_id, 'predicted_lots': None,
              'method': None, 'status': 'unavailable', 'reason': None}
    origin, target = sgt(updated_at), sgt(target_time)
    if pd.isna(origin) or pd.isna(target):
        result['reason'] = 'Missing timestamp'
        return result
    try:
        lots, capacity = float(available_lots), float(total_lots)
    except (ValueError, TypeError):
        result['reason'] = 'Missing availability or capacity'
        return result
    if not (capacity > 0 and 0 <= lots <= capacity):
        result['reason'] = 'Invalid availability or capacity'
        return result
    now = pd.Timestamp.now(tz=SGT)
    if (now - origin).total_seconds() / 60 > freshness_minutes or origin > now + pd.Timedelta(minutes=1):
        result['reason'] = 'Live availability is stale or future-dated'
        return result
    ahead = (target - origin).total_seconds() / 60
    horizon = min([15, 30, 45, 60, 90, 120], key=lambda h: abs(h - ahead))
    if abs(ahead - horizon) > 7.5:
        result['reason'] = 'Target is outside supported forecast horizons'
        return result
    if horizon == 15:
        result.update(predicted_lots=int(round(lots)), method='persistence',
                      status='predicted', reason=None, horizon_minutes=15)
        return result

    path = Path(model_dir) / f'forecast_{horizon}min.joblib'
    if not path.exists():
        result['reason'] = f'Model file missing: {path.name}'
        return result
    bundle = joblib.load(path)  # Only load your own trusted model files.
    if bundle.get('horizon_minutes') != horizon or bundle.get('features') != FEATURES:
        raise ValueError(f'Incompatible model bundle: {path.name}')
    means = bundle.get('carpark_means', {})
    if carpark_id not in means:
        result['reason'] = 'Carpark not covered by trained model'
        return result
    current_ratio = lots / capacity
    row = {'current_ratio': current_ratio, 'total_lots': capacity,
           'carpark_mean_ratio': float(means[carpark_id])}
    for mins in (15, 30, 60):
        lag = _recent_ratio(history, carpark_id,
                            origin - pd.Timedelta(minutes=mins),
                            lag_tolerance_minutes)
        row[f'lag{mins}_ratio'] = lag
        row[f'change_{mins}m'] = current_ratio - lag
    # The training script uses target-time calendar features.
    hour = target.hour + target.minute / 60
    row.update(hour_sin=np.sin(2 * np.pi * hour / 24),
               hour_cos=np.cos(2 * np.pi * hour / 24),
               weekday=target.weekday(), is_weekend=int(target.weekday() >= 5),
               is_holiday=int(target.date() in SG_HOLIDAYS))
    X = pd.DataFrame([row], columns=FEATURES)
    model_output = float(bundle['model'].predict(X)[0])
    method = bundle['method']
    if method == 'delta_ml':
        predicted_ratio = current_ratio + model_output
    elif method == 'direct_ml':
        predicted_ratio = model_output
    else:
        raise ValueError(f'Unknown saved model method: {method}')
    prediction = int(np.rint(np.clip(predicted_ratio, 0, 1) * capacity))
    result.update(predicted_lots=prediction, method=method, status='predicted',
                  reason=None, horizon_minutes=horizon,
                  missing_lags=int(X[['lag15_ratio','lag30_ratio','lag60_ratio']].isna().sum(axis=1).iloc[0]))
    return result


def predict_nearby(df, target_time, history=None, db_path=DB_PATH, model_dir=MODEL_DIR):
    """Append prediction columns to a nearest-carparks DataFrame."""
    required = {'car_park_no', 'lots_available', 'total_lots', 'update_datetime'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if history is None:
        history = load_recent_history(df.car_park_no, db_path=db_path)
    else:
        history = history.copy()
        history['timestamp'] = pd.to_datetime(history.timestamp, utc=True).dt.tz_convert(SGT)
    outputs = [predict_one(row.car_park_no, row.lots_available, row.total_lots,
                           row.update_datetime, target_time, history, model_dir=model_dir)
               for row in df.itertuples(index=False)]
    result = df.reset_index(drop=True).copy()
    details = pd.DataFrame(outputs).drop(columns=['car_park_no'])
    return pd.concat([result, details], axis=1)
