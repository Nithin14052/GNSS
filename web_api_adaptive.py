from functools import lru_cache
import json
import logging
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from web_predictor import ROOT, TARGETS, HINTS, MODELS, HORIZONS, load_data, eligible, load_model, forecast
from adaptive_inference import AdaptiveEngine

app = FastAPI(title='GNSS Forecast API')
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173','http://127.0.0.1:5173'], allow_methods=['GET','POST'], allow_headers=['*'])
torch.set_num_threads(4)
ADAPTIVE = 'Adaptive'

@lru_cache(maxsize=1)
def groups():
    return {str(s):g.reset_index(drop=True) for s,g in load_data().groupby('Satellite_ID')}

@lru_cache(maxsize=128)
def windows(s,t):
    g=groups()[s]
    return [i for i in eligible(g,t) if g.Timestamp_UTC.iloc[i]>=pd.Timestamp('2020-11-26')]

@lru_cache(maxsize=128)
def adaptive_windows(s,t):
    g=groups()[s]
    good=g.data_valid.eq(1) & np.isfinite(g[[t]+HINTS]).all(axis=1)
    good &= g.is_MEO.isin([0,1])
    valid=good.rolling(672).sum().eq(672)
    cadence=g.Timestamp_UTC.diff().eq(pd.Timedelta(minutes=15)).rolling(671).sum().eq(671)
    orbit=g.is_MEO.rolling(672).min().eq(g.is_MEO.rolling(672).max())
    cutoff=g.Timestamp_UTC.ge(pd.Timestamp('2020-11-26 23:45'))
    return g.index[valid & cadence & orbit & cutoff].tolist()

@lru_cache(maxsize=16)
def model(k,t): return load_model(k,t)

@lru_cache(maxsize=4)
def engine(t): return AdaptiveEngine(t, ROOT)

@lru_cache(maxsize=4)
def intervals(t):
    cfg=json.loads((ROOT/f'uncertainty_{t}_config.json').read_text())
    a,b=(np.asarray(cfg['half_widths'][k],dtype=float) for k in ('0.9','0.95'))
    if cfg['target']!=t or any(w.shape!=(96,) or not np.isfinite(w).all() or (w<0).any() for w in (a,b)) or (b<a).any():
        raise ValueError('Invalid uncertainty configuration')
    if cfg['gan_seed']!=engine(t).seed or cfg['gan_samples']!=engine(t).samples:
        raise ValueError('Uncertainty sampling mismatch')
    return a,b

def records(df): return json.loads(df.to_json(orient='records',date_format='iso'))

@app.get('/health')
def health(): return {'status':'ok'}

@app.get('/api/meta')
def meta(): return dict(satellites=list(groups()),targets=TARGETS,models=[*MODELS,ADAPTIVE],horizons=list(HORIZONS))

@app.get('/api/launches')
def launches(satellite:str,target:str,model:str='Transformer'):
    if satellite not in groups() or target not in TARGETS or model not in [*MODELS,ADAPTIVE]:
        raise HTTPException(400,'Unknown satellite, target or model')
    g=groups()[satellite]
    ids=adaptive_windows(satellite,target) if model==ADAPTIVE else windows(satellite,target)
    return [g.Timestamp_UTC.iloc[i].isoformat() for i in ids]

class Request(BaseModel):
    satellite:str
    target:str
    model:str
    horizon:str
    launch:str

def adaptive_forecast(g,i,r):
    n=HORIZONS[r.horizon]
    out=engine(r.target).predict(r.satellite,g.iloc[i-671:i+1]).iloc[:n].copy()
    # Existing dataset and API use timezone-naive UTC timestamps.
    out['Timestamp_UTC']=out.Timestamp_UTC.dt.tz_convert('UTC').dt.tz_localize(None)
    actual=g.set_index('Timestamp_UTC')
    out['Actual']=actual[r.target].where(actual.data_valid.eq(1)).reindex(out.Timestamp_UTC).to_numpy()
    a,b=intervals(r.target)
    for level,w in [(90,a),(95,b)]:
        out[f'Lower{level}']=out.Prediction-w[:n]
        out[f'Upper{level}']=out.Prediction+w[:n]
    out['Lower']=out.Lower95
    out['Upper']=out.Upper95
    return out

@app.post('/api/predict')
def predict(r:Request):
    if r.satellite not in groups() or r.target not in TARGETS or r.model not in [*MODELS,ADAPTIVE] or r.horizon not in HORIZONS:
        raise HTTPException(400,'Invalid selection')
    g=groups()[r.satellite]
    try:
        ts=pd.Timestamp(r.launch)
        if pd.isna(ts): raise ValueError('NaT')
        if ts.tzinfo is not None: ts=ts.tz_convert('UTC').tz_localize(None)
    except (ValueError,TypeError,OverflowError): raise HTTPException(400,'Invalid timestamp')
    adaptive=r.model==ADAPTIVE
    ids=g.index[g.Timestamp_UTC.eq(ts)].tolist()
    allowed=adaptive_windows(r.satellite,r.target) if adaptive else windows(r.satellite,r.target)
    if not ids or ids[0] not in allowed:
        raise HTTPException(400,'Launch requires valid seven-day history' if adaptive else 'Launch requires valid 24-hour history in test period')
    i=ids[0]
    try:
        out=adaptive_forecast(g,i,r) if adaptive else forecast(g,i,r.target,r.model,HORIZONS[r.horizon],None if r.model=='GP' else model(r.model,r.target))
    except Exception:
        logging.exception('Inference failed'); raise HTTPException(500,'Inference failed; check backend terminal')
    e=(out.Prediction-out.Actual).dropna()
    history=g.iloc[i-(671 if adaptive else 95):i+1][['Timestamp_UTC',r.target]].rename(columns={r.target:'Actual'})
    response=dict(points=records(out),history=records(history),rmse=float(np.sqrt((e**2).mean())) if len(e) else None,mae=float(e.abs().mean()) if len(e) else None,matched=len(e),config=r.model_dump())
    if adaptive: response['uncertainty']={'levels':[0.9,0.95],'status':'exploratory empirical pointwise intervals; retrospective coverage varies by target and horizon','default_level':0.95}
    return response

@app.get('/api/evaluation')
def evaluation(): return {k:records(pd.read_csv(ROOT/f'{v}.csv')) for k,v in {'scoreboard':'scoreboard_final','improvement':'improvement_over_baseline','normality':'normality_table','calibration':'gp_calibration_report'}.items()}

@app.get('/api/benchmarks')
def benchmarks(target:str,split:str='test'):
    if target not in TARGETS or split not in ('validation','test'): raise HTTPException(400,'Invalid target or split')
    return records(pd.read_csv(ROOT/f'adaptive_{target}_{split}_results.csv'))

@app.get('/api/uncertainty')
def uncertainty(target:str,split:str='test'):
    if target not in TARGETS or split not in ('validation','test'): raise HTTPException(400,'Invalid target or split')
    return {'status':'exploratory retrospective pointwise coverage','results':records(pd.read_csv(ROOT/f'uncertainty_{target}_{split}_results.csv'))}
