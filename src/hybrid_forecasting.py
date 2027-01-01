"""Hybrid parking forecasts. Save as src/hybrid_forecasting.py.

Requires src/forecasting.py, trained models, and historical pattern CSVs.
Never represent an approximate-horizon model as an exact-time forecast.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from .forecasting import predict_nearby, sgt, MODEL_DIR

HORIZONS = (15, 30, 45, 60, 90, 120)


def _historical(df, target_time, model_dir):
    target = sgt(target_time)
    out = df.copy().reset_index(drop=True)
    paths = [Path(model_dir) / x for x in ('weekday_hour.csv', 'hour_only.csv', 'carpark_average.csv')]
    if not all(p.exists() for p in paths):
        out['predicted_lots'] = np.nan
        out['method'] = 'historical_average'
        out['status'] = 'unavailable'
        out['reason'] = 'Historical model tables missing; run train_prediction.py'
        return out
    weekly, hourly, overall = (pd.read_csv(p) for p in paths)
    # The saved training script uses the column name 'ratio'.
    weekly = weekly.rename(columns={'ratio':'weekly_ratio'})
    hourly = hourly.rename(columns={'ratio':'hourly_ratio'})
    overall = overall.rename(columns={'ratio':'overall_ratio'})
    out['car_park_no'] = out['car_park_no'].astype(str).str.strip().str.upper()
    out['weekday'] = target.weekday()
    out['hour'] = target.hour
    out = out.merge(weekly[['car_park_no','weekday','hour','weekly_ratio','distinct_days']],
                    on=['car_park_no','weekday','hour'], how='left', validate='many_to_one')
    out = out.merge(hourly[['car_park_no','hour','hourly_ratio']],
                    on=['car_park_no','hour'], how='left', validate='many_to_one')
    out = out.merge(overall[['car_park_no','overall_ratio']],
                    on='car_park_no', how='left', validate='many_to_one')
    eligible_weekly = out['distinct_days'].ge(3)
    ratio = out['weekly_ratio'].where(eligible_weekly).fillna(out['hourly_ratio']).fillna(out['overall_ratio'])
    capacity = pd.to_numeric(out['total_lots'], errors='coerce')
    valid = ratio.notna() & capacity.gt(0)
    out['predicted_lots'] = (ratio * capacity).round().clip(lower=0).clip(upper=capacity).where(valid)
    out['method'] = np.where(eligible_weekly & out['weekly_ratio'].notna(), 'historical_weekday_hour',
                             np.where(out['hourly_ratio'].notna(), 'historical_hour', 'historical_carpark'))
    out['status'] = np.where(valid, 'predicted', 'unavailable')
    out['reason'] = np.where(valid, 'Typical historical availability; not a live forecast',
                             'No historical pattern or valid capacity')
    return out.drop(columns=['weekday','hour','weekly_ratio','hourly_ratio','overall_ratio','distinct_days'])


def predict_hybrid(df, target_time, now=None, history=None, db_path=None, model_dir=MODEL_DIR):
    """Return df with predicted_lots, method, status, reason and horizon_minutes.

    0-5 min: live; 5-150 min: closest trained horizon (approximate);
    >150 min: historical weekday/hour model; past times: unavailable.
    """
    target = sgt(target_time)
    current = sgt(now if now is not None else pd.Timestamp.now(tz='Asia/Singapore'))
    ahead = (target - current).total_seconds() / 60
    base = df.copy().reset_index(drop=True)
    if ahead < -5:
        base['predicted_lots'] = np.nan
        base['method'] = 'historical_lookup_required'
        base['status'] = 'unavailable'
        base['reason'] = 'Past time: use historical observations, not a forecast'
        base['horizon_minutes'] = np.nan
        return base
    if ahead <= 5:
        fresh = base.get('availability_status', pd.Series('Unknown', index=base.index)).eq('Fresh')
        base['predicted_lots'] = pd.to_numeric(base['lots_available'], errors='coerce').where(fresh)
        base['method'] = 'live'
        base['status'] = np.where(base['predicted_lots'].notna(), 'live', 'unavailable')
        base['reason'] = np.where(fresh, 'Latest reported availability', 'Availability stale or unknown')
        base['horizon_minutes'] = 0
        return base
    if ahead > 150:
        out = _historical(base, target, model_dir)
        out['horizon_minutes'] = np.nan
        return out

    # The existing ML module requires a target close to an exact model horizon
    # measured from each carpark's source timestamp. Use a synthetic target
    # per carpark so its horizon selection matches the trained model.
    selected = min(HORIZONS, key=lambda h: (abs(h-ahead), h))
    # Short-term module handles fresh-data and model-coverage validation.
    # Reuse its feature engineering but anchor to the source update time.
    rows = []
    for _, row in base.iterrows():
        source = sgt(row.get('update_datetime'))
        if pd.isna(source):
            rows.append({'predicted_lots':np.nan, 'method':None, 'status':'unavailable',
                         'reason':'Missing source update time', 'horizon_minutes':selected})
            continue
        one = pd.DataFrame([row])
        kwargs = {'history':history, 'model_dir':model_dir}
        if db_path is not None:
            kwargs['db_path'] = db_path
        prediction = predict_nearby(one, source + pd.Timedelta(minutes=selected), **kwargs)
        item = prediction.iloc[0]
        reason = item['reason']
        if item['status'] == 'predicted' and abs(ahead-selected) > 1:
            reason = f'Approximate: {selected}-minute model used for {ahead:.0f}-minute request'
        rows.append({'predicted_lots':item['predicted_lots'], 'method':item['method'],
                     'status':item['status'], 'reason':reason, 'horizon_minutes':selected})
    return pd.concat([base, pd.DataFrame(rows)], axis=1)
