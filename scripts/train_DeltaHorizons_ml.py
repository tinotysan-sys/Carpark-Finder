"""Compare direct and delta gradient boosting forecasts at multiple horizons.
Run from project root: python scripts/train_delta_horizons.py
Requires pandas, numpy, scikit-learn, holidays, joblib.
"""
from pathlib import Path
import json
import sqlite3
import argparse

import holidays
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parent.parent
SGT = 'Asia/Singapore'
HORIZONS = [15, 30, 45, 60, 90, 120]
FEATURES = ['current_ratio', 'lag15_ratio', 'lag30_ratio', 'lag60_ratio',
            'change_15m', 'change_30m', 'change_60m',
            'hour_sin', 'hour_cos', 'weekday', 'is_weekend',
            'is_holiday', 'total_lots', 'carpark_mean_ratio']
HOLIDAYS = holidays.Singapore()


def load_history(db, max_carparks):
    if not db.exists():
        raise FileNotFoundError(f'Database not found: {db}')
    with sqlite3.connect(db) as conn:
        df = pd.read_sql_query(
            'SELECT car_park_no, timestamp, lots_available, total_lots '
            'FROM availability_history', conn)
    if df.empty:
        raise ValueError('No historical observations found')
    df['timestamp'] = pd.to_datetime(df.timestamp, utc=True, errors='coerce').dt.tz_convert(SGT)
    df['car_park_no'] = df.car_park_no.astype('string').str.strip().str.upper()
    for c in ['lots_available', 'total_lots']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['car_park_no', 'timestamp', 'lots_available', 'total_lots'])
    df = df[(df.total_lots > 0) & (df.lots_available >= 0) &
            (df.lots_available <= df.total_lots)].copy()
    df = df.sort_values('timestamp').drop_duplicates(['car_park_no', 'timestamp'], keep='last')
    if max_carparks:
        selected = df.groupby('car_park_no').size().nlargest(max_carparks).index
        df = df[df.car_park_no.isin(selected)].copy()
    df['ratio'] = df.lots_available / df.total_lots
    return df.sort_values('timestamp').reset_index(drop=True)


def asof(left, right, left_key, right_key, direction, tolerance):
    return pd.merge_asof(left.sort_values(left_key), right.sort_values(right_key),
                         by='car_park_no', left_on=left_key, right_on=right_key,
                         direction=direction, tolerance=tolerance)


def build_origins(history, tolerance_minutes):
    base = history[['car_park_no', 'timestamp', 'ratio', 'total_lots']].rename(
        columns={'timestamp': 'origin', 'ratio': 'current_ratio'}).copy()
    tol = pd.Timedelta(minutes=tolerance_minutes)
    for mins in [15, 30, 60]:
        base[f'lag{mins}_at'] = base.origin - pd.Timedelta(minutes=mins)
        past = history[['car_park_no', 'timestamp', 'ratio']].rename(
            columns={'timestamp': f'past_time_{mins}', 'ratio': f'lag{mins}_ratio'})
        base = asof(base, past, f'lag{mins}_at', f'past_time_{mins}', 'backward', tol)
        base[f'change_{mins}m'] = base.current_ratio - base[f'lag{mins}_ratio']
    return base


def make_examples(origins, history, horizon, tolerance_minutes):
    base = origins.copy()
    base['target_at'] = base.origin + pd.Timedelta(minutes=horizon)
    future = history[['car_park_no', 'timestamp', 'ratio']].rename(
        columns={'timestamp': 'actual_at', 'ratio': 'target_ratio'})
    base = asof(base, future, 'target_at', 'actual_at', 'nearest',
                pd.Timedelta(minutes=tolerance_minutes))
    base = base[base.actual_at.gt(base.origin) & base.target_ratio.notna()].copy()
    # Forecast features must be available at origin, not from future observations.
    target = base.target_at.dt.tz_convert(SGT)
    hour = target.dt.hour + target.dt.minute / 60
    base['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    base['hour_cos'] = np.cos(2 * np.pi * hour / 24)
    base['weekday'] = target.dt.weekday
    base['is_weekend'] = (base.weekday >= 5).astype(int)
    base['is_holiday'] = target.dt.date.map(lambda d: int(d in HOLIDAYS))
    base['target_delta'] = base.target_ratio - base.current_ratio
    return base.sort_values('target_at').reset_index(drop=True)


def new_model():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                         max_leaf_nodes=31, l2_regularization=1.0,
                                         random_state=42)


def metrics(y, pred, capacity):
    actual_lots = np.rint(y * capacity)
    predicted_lots = np.rint(pred * capacity)
    low = y < 0.10
    pred_low = pred < 0.10
    return {
        'mae_lots': float(mean_absolute_error(actual_lots, predicted_lots)),
        'mae_percentage_points': float(mean_absolute_error(y, pred) * 100),
        'near_full_recall': float(np.mean(pred_low[low])) if low.any() else None,
        'near_full_false_safe_rate': float(np.mean(~pred_low[low])) if low.any() else None,
    }


def evaluate_horizon(examples, cutoff_date, horizon, model_dir, save_models=False):
    train = examples[examples.target_at.dt.date < cutoff_date].copy()
    test = examples[examples.target_at.dt.date >= cutoff_date].copy()
    if len(train) < 1000 or len(test) < 100:
        print(f'Horizon {horizon}: insufficient training/test examples')
        return None

    # Carpark averages computed only from training origins.
    means = train.groupby('car_park_no').current_ratio.mean()
    global_mean = float(train.current_ratio.mean())
    for frame in (train, test):
        frame['carpark_mean_ratio'] = frame.car_park_no.map(means).fillna(global_mean)

    X_train, X_test = train[FEATURES], test[FEATURES]
    y = test.target_ratio.to_numpy()
    current = test.current_ratio.to_numpy()
    capacity = test.total_lots.to_numpy()
    results = {'horizon_minutes': horizon, 'train_examples': len(train),
               'test_examples': len(test), 'test_start_date': str(cutoff_date),
               'persistence': metrics(y, current, capacity)}

    direct = new_model()
    direct.fit(X_train, train.target_ratio)
    direct_pred = np.clip(direct.predict(X_test), 0, 1)
    results['direct_ml'] = metrics(y, direct_pred, capacity)

    delta = new_model()
    delta.fit(X_train, train.target_delta)
    delta_pred = np.clip(current + delta.predict(X_test), 0, 1)
    results['delta_ml'] = metrics(y, delta_pred, capacity)

    # Evaluate a carpark-only baseline on the exact same rows.
    results['carpark_average'] = metrics(y, test.carpark_mean_ratio.to_numpy(), capacity)
    methods = ['persistence', 'direct_ml', 'delta_ml']
    results['best_method'] = min(methods, key=lambda m: results[m]['mae_lots'])
    results['delta_vs_persistence_improvement_pct'] = (
        100 * (results['persistence']['mae_lots'] - results['delta_ml']['mae_lots']) /
        results['persistence']['mae_lots'] if results['persistence']['mae_lots'] else None)

    if save_models:
        # Final refit on all available labelled examples, after held-out evaluation.
        full = examples.copy()
        full_means = full.groupby('car_park_no').current_ratio.mean()
        full_global = float(full.current_ratio.mean())
        full['carpark_mean_ratio'] = full.car_park_no.map(full_means).fillna(full_global)
        best_ml = 'delta_ml' if results['delta_ml']['mae_lots'] <= results['direct_ml']['mae_lots'] else 'direct_ml'
        chosen = new_model()
        chosen.fit(full[FEATURES], full.target_delta if best_ml == 'delta_ml' else full.target_ratio)
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({'model': chosen, 'method': best_ml, 'features': FEATURES,
                     'horizon_minutes': horizon, 'carpark_means': full_means.to_dict(),
                     'global_mean': full_global}, model_dir / f'forecast_{horizon}min.joblib')
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--db', type=Path, default=ROOT / 'data' / 'parking_history.db')
    parser.add_argument('--max-carparks', type=int, default=0)
    parser.add_argument('--tolerance-minutes', type=int, default=8)
    parser.add_argument('--save-models', action='store_true')
    args = parser.parse_args()
    if args.tolerance_minutes < 0 or args.tolerance_minutes >= 15:
        parser.error('--tolerance-minutes must be between 0 and 14')
    history = load_history(args.db, args.max_carparks)
    print(f'Loaded {len(history):,} observations for {history.car_park_no.nunique()} carparks')
    origins = build_origins(history, args.tolerance_minutes)
    # Use one shared cutoff for all horizons, so comparisons have similar dates.
    dates = sorted(history.timestamp.dt.date.unique())
    if len(dates) < 14:
        raise ValueError('Need at least 14 distinct historical dates')
    cutoff = dates[max(1, min(len(dates)-1, int(len(dates) * 0.8)))]
    output = []
    for horizon in HORIZONS:
        examples = make_examples(origins, history, horizon, args.tolerance_minutes)
        print(f'\nTraining/evaluating {horizon}-minute forecast ({len(examples):,} pairs)')
        result = evaluate_horizon(examples, cutoff, horizon,
                                  ROOT / 'models', args.save_models)
        if result:
            output.append(result)
            print(f"  Persistence: {result['persistence']['mae_lots']:.3f} lots")
            print(f"  Direct ML:   {result['direct_ml']['mae_lots']:.3f} lots")
            print(f"  Delta ML:    {result['delta_ml']['mae_lots']:.3f} lots")
            print(f"  Best:        {result['best_method']}")
    if not output:
        raise ValueError('No horizon had enough training and testing observations')
    out = ROOT / 'models'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'horizon_comparison.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    flat = []
    for r in output:
        for method in ['persistence', 'direct_ml', 'delta_ml', 'carpark_average']:
            flat.append({'horizon_minutes': r['horizon_minutes'], 'method': method,
                         'test_examples': r['test_examples'], **r[method]})
    pd.DataFrame(flat).to_csv(out / 'horizon_comparison.csv', index=False)
    print('\nSaved results to', out / 'horizon_comparison.csv')
    print('Model files saved:', args.save_models)


if __name__ == '__main__':
    main()
