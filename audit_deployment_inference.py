"""Audit the existing single-request deployment path without changing frozen weights."""
import argparse
import time
import numpy as np
import pandas as pd
import torch
from adaptive_inference import AdaptiveEngine, TARGETS, HORIZONS


def audit(target):
    engine = AdaptiveEngine(target)
    df = pd.read_csv(engine.root / 'gnss_features.csv', usecols=['Satellite_ID','Timestamp_UTC','data_valid'] + engine.features, parse_dates=['Timestamp_UTC'])
    groups = {sid: g.sort_values('Timestamp_UTC').reset_index(drop=True) for sid, g in df.groupby('Satellite_ID')}
    unit = 'ns' if target == 'Clock_error_ns' else 'm'
    for split, expected in [('validation',1875), ('test',1154)]:
        manifest = pd.read_csv(engine.root / f'adaptive_{target}_{split}_windows.csv', parse_dates=['Launch','ForecastStart','ForecastEnd'])
        assert len(manifest) == expected
        errors, times, repeated = [], [], set()
        for row in manifest.itertuples(index=False):
            g = groups[row.Satellite]
            indices = np.flatnonzero(g.Timestamp_UTC.eq(row.Launch).to_numpy())
            assert len(indices) == 1
            i = int(indices[0]); assert i >= 671
            history = g.iloc[i-671:i+1]
            future = g.iloc[i+1:i+97]
            assert len(future) == 96 and future.data_valid.eq(1).all()
            assert future.Timestamp_UTC.iloc[0] == row.ForecastStart and future.Timestamp_UTC.iloc[-1] == row.ForecastEnd
            start = time.perf_counter()
            result = engine.predict(row.Satellite, history)
            times.append(time.perf_counter()-start)
            assert np.array_equal(pd.to_datetime(result.Timestamp_UTC,utc=True).array.asi8, pd.to_datetime(future.Timestamp_UTC,utc=True).array.asi8)
            pred = result.Prediction.to_numpy()
            if row.Satellite not in repeated:
                again = engine.predict(row.Satellite, history).Prediction.to_numpy()
                np.testing.assert_allclose(pred, again, rtol=0, atol=1e-8)
                repeated.add(row.Satellite)
            y = future[target].to_numpy(dtype=np.float32).astype(float)
            assert np.isfinite(y).all()
            errors.append(pred-y)
        err = np.stack(errors)
        ref = pd.read_csv(engine.root / f'adaptive_{target}_{split}_results.csv')
        ref = ref[ref.Model.eq('Adaptive')].set_index('Horizon')
        print(f'\n{target} {split}: {len(err)} windows; repeatability PASS ({len(repeated)} satellites)')
        print('Horizon RMSE MAE Delta_RMSE Delta_MAE')
        for h,n in HORIZONS.items():
            rmse = np.sqrt(np.mean(err[:,:n]**2)); mae = np.mean(np.abs(err[:,:n]))
            print(f'{h:6s} {rmse:.8f} {mae:.8f} {rmse-ref.loc[h,f"RMSE_{unit}"]:+.8f} {mae-ref.loc[h,f"MAE_{unit}"]:+.8f}',flush=True)
        print(f'Median request seconds: {np.median(times):.6f}',flush=True)
    print('DEPLOYMENT AUDIT COMPLETE (retrospective; no weights changed)')

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('target',choices=TARGETS); args=p.parse_args()
    torch.set_num_threads(4); audit(args.target)
