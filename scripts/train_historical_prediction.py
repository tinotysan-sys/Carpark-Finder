from pathlib import Path
import json
import sqlite3

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / 'data' / 'parking_history.db'
MODEL_DIR = ROOT / 'models'
MIN_DISTINCT_DAYS = 3


def load_history(db_path=DB_PATH):
    if not db_path.exists():
        raise FileNotFoundError(f'Historical database not found: {db_path}')
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            'SELECT car_park_no, timestamp, lots_available, total_lots '
            'FROM availability_history', conn
        )
    if df.empty:
        raise ValueError('Historical database has no observations.')
    # Backfill stores offset-aware ISO 8601 timestamps.
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce').dt.tz_convert('Asia/Singapore')
    df['car_park_no'] = df['car_park_no'].astype('string').str.strip().str.upper()
    for col in ('lots_available', 'total_lots'):
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['timestamp', 'car_park_no', 'lots_available', 'total_lots'])
    df = df[(df.total_lots > 0) & (df.lots_available >= 0) & (df.lots_available <= df.total_lots)].copy()
    df = df.sort_values('timestamp').drop_duplicates(['car_park_no', 'timestamp'], keep='last')
    if df.empty:
        raise ValueError('No valid observations after cleaning.')
    df['date'] = df.timestamp.dt.date
    df['weekday'] = df.timestamp.dt.day_of_week
    df['hour'] = df.timestamp.dt.hour
    df['ratio'] = df.lots_available / df.total_lots
    return df.reset_index(drop=True)


def build_patterns(df):
    # Aggregate to a single mean per carpark/date/hour so that one day
    # with many samples does not dominate another with fewer samples.
    daily = df.groupby(['car_park_no', 'date', 'weekday', 'hour'], as_index=False).agg(
        ratio=('ratio', 'mean')
    )
    weekly = daily.groupby(['car_park_no', 'weekday', 'hour'], as_index=False).agg(
        ratio=('ratio', 'mean'), distinct_days=('date', 'nunique')
    )
    hourly = daily.groupby(['car_park_no', 'hour'], as_index=False).agg(
        ratio=('ratio', 'mean'), distinct_days=('date', 'nunique')
    )
    overall = daily.groupby('car_park_no', as_index=False).agg(
        ratio=('ratio', 'mean'), distinct_days=('date', 'nunique')
    )
    return weekly, hourly, overall


def predict_frame(df, patterns, min_days=MIN_DISTINCT_DAYS):
    weekly, hourly, overall = patterns
    result = df.copy()
    # Merge avoids one DataFrame scan per observation (much faster than apply).
    result = result.merge(
        weekly.rename(columns={'ratio': 'weekly_ratio', 'distinct_days': 'weekly_days'}),
        on=['car_park_no', 'weekday', 'hour'], how='left', validate='many_to_one'
    )
    result = result.merge(
        hourly.rename(columns={'ratio': 'hourly_ratio', 'distinct_days': 'hourly_days'}),
        on=['car_park_no', 'hour'], how='left', validate='many_to_one'
    )
    result = result.merge(
        overall.rename(columns={'ratio': 'overall_ratio', 'distinct_days': 'overall_days'}),
        on='car_park_no', how='left', validate='many_to_one'
    )
    use_weekly = result.weekly_days.ge(min_days) & result.weekly_ratio.notna()
    use_hourly = ~use_weekly & result.hourly_ratio.notna()
    use_overall = ~use_weekly & ~use_hourly & result.overall_ratio.notna()
    result['model_level'] = np.select(
        [use_weekly, use_hourly, use_overall],
        ['weekday_hour', 'hour_only', 'carpark_average'], default='unavailable'
    )
    result['predicted_ratio'] = np.select(
        [use_weekly, use_hourly, use_overall],
        [result.weekly_ratio, result.hourly_ratio, result.overall_ratio],
        default=np.nan
    )
    result['predicted_lots'] = (
        (result.predicted_ratio * result.total_lots).round()
        .clip(lower=0)
        .clip(upper=result.total_lots)
    )
    return result


def evaluate(test, patterns):
    predicted = predict_frame(test, patterns)
    valid = predicted.dropna(subset=['predicted_lots']).copy()
    coverage = len(valid) / len(test) if len(test) else 0
    print(f'Prediction coverage: {coverage:.1%} ({len(valid):,}/{len(test):,})')
    if valid.empty:
        print('No predictions: collect more dates or inspect carpark overlap.')
        return {'coverage': coverage, 'mae_lots': None, 'mae_ratio': None}
    mae_lots = (valid.lots_available - valid.predicted_lots).abs().mean()
    mae_ratio = (valid.ratio - valid.predicted_ratio).abs().mean()
    print(f'MAE (lots): {mae_lots:.2f}')
    print(f'MAE (availability percentage points): {mae_ratio * 100:.2f}')
    print('Prediction levels:\n' + valid.model_level.value_counts().to_string())
    # Compare on exactly the same test observations against the
    # carpark-only training average, not a leaked test-set average.
    baseline = (valid.overall_ratio * valid.total_lots).round().clip(lower=0).clip(upper=valid.total_lots)
    baseline_mae = (valid.lots_available - baseline).abs().mean()
    print(f'Carpark-only baseline MAE (lots): {baseline_mae:.2f}')
    return {'coverage': float(coverage), 'mae_lots': float(mae_lots),
            'mae_ratio': float(mae_ratio), 'baseline_mae_lots': float(baseline_mae)}


def main():
    history = load_history()
    print(f'Valid observations: {len(history):,}; carparks: {history.car_park_no.nunique():,}')
    print(f'History: {history.timestamp.min()} through {history.timestamp.max()}')
    dates = sorted(history.date.unique())
    if len(dates) < 2:
        raise ValueError('Need observations from at least two dates to evaluate chronologically.')
    # Date boundary ensures the same date cannot be in train and test.
    split_index = max(1, min(len(dates)-1, int(len(dates) * 0.8)))
    cutoff_date = dates[split_index]
    train = history[history.date < cutoff_date].copy()
    test = history[history.date >= cutoff_date].copy()
    print(f'Train: {len(train):,} rows; test: {len(test):,} rows; test begins {cutoff_date}')
    metrics = evaluate(test, build_patterns(train))
    # Retrain on all observations ONLY AFTER held-out evaluation.
    weekly, hourly, overall = build_patterns(history)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(MODEL_DIR / 'weekday_hour.csv', index=False)
    hourly.to_csv(MODEL_DIR / 'hour_only.csv', index=False)
    overall.to_csv(MODEL_DIR / 'carpark_average.csv', index=False)
    metadata = {'min_distinct_days': MIN_DISTINCT_DAYS,
                'history_start': str(history.timestamp.min()),
                'history_end': str(history.timestamp.max()),
                'test_start_date': str(cutoff_date), **metrics}
    (MODEL_DIR / 'evaluation.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Saved model tables and metrics to {MODEL_DIR}')


if __name__ == '__main__':
    main()
