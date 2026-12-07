"""Exploratory residual intervals; frozen deployment predictions, no test fitting."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from adaptive_inference import AdaptiveEngine, TARGETS, HORIZONS
from evaluate_adaptive_fusion import BANDS

LEVELS = (0.90, 0.95)

def fit_widths(errors):
    widths = {}
    for level in LEVELS:
        w = np.empty(96)
        for _, lo, hi in BANDS:
            w[lo:hi] = np.quantile(np.abs(errors[:,lo:hi]), level, method='higher')
        widths[str(level)] = w
    return widths

def metrics(errors, widths):
    rows = []
    for level, w in widths.items():
        alpha = 1-float(level)
        for horizon, n in HORIZONS.items():
            a = np.abs(errors[:,:n]); b = w[:n]
            coverage = float(np.mean(a <= b))
            rows.append(dict(Level=float(level), Horizon=horizon, Points=a.size,
                PICP=coverage, MPIW=float(2*b.mean()), CoverageError=coverage-float(level),
                IntervalScore=float(np.mean(2*b+2/alpha*np.maximum(a-b,0)))))
    return pd.DataFrame(rows)

def run(target):
    e = AdaptiveEngine(target)
    df = pd.read_csv(e.root/'gnss_features.csv',usecols=['Satellite_ID','Timestamp_UTC','data_valid']+e.features,parse_dates=['Timestamp_UTC'])
    groups = {s:g.sort_values('Timestamp_UTC').reset_index(drop=True) for s,g in df.groupby('Satellite_ID')}
    for split, count in [('validation',1875),('test',1154)]:
        manifest = pd.read_csv(e.root/f'adaptive_{target}_{split}_windows.csv',parse_dates=['Launch','ForecastStart','ForecastEnd'])
        assert len(manifest)==count and not manifest.duplicated(['Satellite','Launch']).any()
        errors=[]
        for row in manifest.itertuples(index=False):
            g=groups[row.Satellite]; ix=np.flatnonzero(g.Timestamp_UTC.eq(row.Launch).to_numpy())
            assert len(ix)==1 and ix[0]>=671
            i=int(ix[0]); future=g.iloc[i+1:i+97]
            assert len(future)==96 and future.data_valid.eq(1).all()
            assert future.Timestamp_UTC.iloc[0]==row.ForecastStart and future.Timestamp_UTC.iloc[-1]==row.ForecastEnd
            if split=='validation':
                assert row.ForecastStart>=pd.Timestamp('2020-11-13') and row.ForecastEnd<pd.Timestamp('2020-11-26')
            else: assert row.ForecastStart>=pd.Timestamp('2020-11-27')
            result=e.predict(row.Satellite,g.iloc[i-671:i+1])
            assert np.array_equal(pd.to_datetime(result.Timestamp_UTC,utc=True).array.asi8,pd.to_datetime(future.Timestamp_UTC,utc=True).array.asi8)
            errors.append(future[target].to_numpy(dtype=np.float32).astype(float)-result.Prediction.to_numpy())
        err=np.stack(errors); assert err.shape==(count,96) and np.isfinite(err).all()
        ref=pd.read_csv(e.root/f'adaptive_{target}_{split}_results.csv'); ref=ref[ref.Model.eq('Adaptive')].set_index('Horizon')
        unit='ns' if target=='Clock_error_ns' else 'm'
        for h,n in HORIZONS.items():
            np.testing.assert_allclose([np.sqrt(np.mean(err[:,:n]**2)),np.mean(np.abs(err[:,:n]))],ref.loc[h,[f'RMSE_{unit}',f'MAE_{unit}']].to_numpy(dtype=float),rtol=0,atol=2e-5)
        if split=='validation':
            widths=fit_widths(err)
            assert np.all(widths['0.95']>=widths['0.9'])
            config=dict(target=target,unit=unit,method='symmetric empirical absolute residual quantiles by forecast band',status='exploratory retrospective; validation reused for fusion fitting',calibration_start='2020-11-13',calibration_end_exclusive='2020-11-26',test_start='2020-11-27',gan_seed=e.seed,gan_samples=e.samples,half_widths={k:v.tolist() for k,v in widths.items()})
        table=metrics(err,widths)
        table.to_csv(e.root/f'uncertainty_{target}_{split}_results.csv',index=False)
        print(f'\n{target} {split}: {count} windows; point metric parity PASS',flush=True)
        print(table.to_string(index=False,float_format=lambda x:f'{x:.6f}'),flush=True)
    with (e.root/f'uncertainty_{target}_config.json').open('w') as f: json.dump(config,f,indent=2)
    print('CALIBRATION COMPLETE (exploratory; no weights changed)',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('target',choices=TARGETS); args=p.parse_args(); torch.set_num_threads(4); run(args.target)
