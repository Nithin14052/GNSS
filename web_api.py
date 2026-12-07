from functools import lru_cache
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from web_predictor import *
import logging
app=FastAPI(title='GNSS Forecast API')
app.add_middleware(CORSMiddleware,allow_origins=['http://localhost:5173','http://127.0.0.1:5173'],allow_methods=['GET','POST'],allow_headers=['*'])
torch.set_num_threads(1)
@lru_cache(maxsize=1)
def groups():
    return {str(s):g.reset_index(drop=True) for s,g in load_data().groupby('Satellite_ID')}
@lru_cache(maxsize=128)
def windows(s,t):
    g=groups()[s]; return [i for i in eligible(g,t) if g.Timestamp_UTC.iloc[i]>=pd.Timestamp('2020-11-26')]
@lru_cache(maxsize=16)
def model(k,t): return load_model(k,t)
def records(df): return json.loads(df.to_json(orient='records',date_format='iso'))
@app.get('/api/meta')
def meta(): return dict(satellites=list(groups()),targets=TARGETS,models=MODELS,horizons=list(HORIZONS))
@app.get('/api/launches')
def launches(satellite:str,target:str):
    if satellite not in groups() or target not in TARGETS: raise HTTPException(400,'Unknown satellite or target')
    g=groups()[satellite]; return [g.Timestamp_UTC.iloc[i].isoformat() for i in windows(satellite,target)]
class Request(BaseModel):
    satellite:str; target:str; model:str; horizon:str; launch:str
@app.post('/api/predict')
def predict(r:Request):
    if r.satellite not in groups() or r.target not in TARGETS or r.model not in MODELS or r.horizon not in HORIZONS: raise HTTPException(400,'Invalid selection')
    g=groups()[r.satellite]
    try: ts=pd.Timestamp(r.launch)
    except ValueError: raise HTTPException(400,'Invalid timestamp')
    ids=g.index[g.Timestamp_UTC.eq(ts)].tolist()
    if not ids or ids[0] not in windows(r.satellite,r.target): raise HTTPException(400,'Launch requires valid 24-hour history in test period')
    i=ids[0]
    try: out=forecast(g,i,r.target,r.model,HORIZONS[r.horizon],None if r.model=='GP' else model(r.model,r.target))
    except Exception: logging.exception('Inference failed'); raise HTTPException(500,'Inference failed; check backend terminal')
    e=(out.Prediction-out.Actual).dropna(); history=g.iloc[i-95:i+1][['Timestamp_UTC',r.target]].rename(columns={r.target:'Actual'})
    return dict(points=records(out),history=records(history),rmse=float(np.sqrt((e**2).mean())) if len(e) else None,mae=float(e.abs().mean()) if len(e) else None,matched=len(e),config=r.model_dump())
@app.get('/api/evaluation')
def evaluation(): return {k:records(pd.read_csv(ROOT/f'{v}.csv')) for k,v in {'scoreboard':'scoreboard_final','improvement':'improvement_over_baseline','normality':'normality_table','calibration':'gp_calibration_report'}.items()}
