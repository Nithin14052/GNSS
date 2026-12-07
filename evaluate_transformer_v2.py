"""Compare existing clock checkpoints on common seven-day test windows."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
TARGET = 'Clock_error_ns'
HINTS = ['upload_age','tod_sin','tod_cos','halfday_sin','halfday_cos','orbit_sin','orbit_cos','is_MEO','is_GEO']
FEATURES = [TARGET] + HINTS
HORIZONS = {'15min':1,'30min':2,'1h':4,'2h':8,'6h':24,'12h':48,'24h':96}

class PatchTransformer(nn.Module):
    def __init__(self, seq):
        super().__init__()
        self.ntok = seq // 8
        self.embed = nn.Linear(80,64)
        self.pos = nn.Parameter(torch.zeros(1,self.ntok,64))
        self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,dim_feedforward=128,batch_first=True,dropout=0.1),2)
        self.head = nn.Sequential(nn.Linear(64*self.ntok,256),nn.ReLU(),nn.Linear(256,96))
    def forward(self,x):
        x = self.embed(x.reshape(x.shape[0],self.ntok,-1)) + self.pos
        return self.head(self.tr(x).reshape(x.shape[0],-1))

def main():
    torch.set_num_threads(4)
    models = {}
    for name,seq,file in [('V1',96,'Transformer_Clock_error_ns.pt'),('V2',672,'Transformer_V2_Clock_error_ns.pt')]:
        model = PatchTransformer(seq)
        model.load_state_dict(torch.load(ROOT/file,map_location='cpu',weights_only=True))
        models[name] = model.eval()
    print('Both checkpoints loaded successfully.',flush=True)
    with open(ROOT/f'scaler_{TARGET}.json') as f:
        scalers = json.load(f)
    df = pd.read_csv(ROOT/'gnss_features.csv',usecols=['Satellite_ID','Timestamp_UTC','data_valid']+FEATURES,parse_dates=['Timestamp_UTC'])
    rows = []
    with torch.inference_mode():
        for sid,g in df.groupby('Satellite_ID'):
            g = g.sort_values('Timestamp_UTC').reset_index(drop=True)
            ts = g.Timestamp_UTC
            valid = g.data_valid.eq(1).to_numpy()
            raw = g[FEATURES].to_numpy(dtype=np.float32)
            mu,sd = scalers[sid]
            if not np.isfinite([mu,sd]).all() or sd <= 0:
                raise ValueError(f'Invalid scaler: {sid}')
            f = raw.copy(); f[:,0] = (f[:,0]-mu)/sd
            X,Y,launch = [],[],[]
            for i in range(671,len(g)-96,12):
                if ts.iloc[i+1] < pd.Timestamp('2020-11-26'): continue
                w = slice(i-671,i+97)
                if not valid[w].all() or not np.isfinite(f[w]).all(): continue
                if not ts.iloc[w].diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all(): continue
                X.append(f[i-671:i+1]); Y.append(raw[i+1:i+97,0]); launch.append(ts.iloc[i])
            print(f'{sid}: {len(X)} test windows',flush=True)
            if not X: continue
            x = torch.from_numpy(np.stack(X)); y = np.stack(Y).astype(float)
            pred = {}
            for name,seq in [('V1',96),('V2',672)]:
                pred[name] = np.concatenate([models[name](b[:,-seq:,:]).numpy() for b in x.split(16)]).astype(float)*sd+mu
            history = x[:,:,0].numpy().astype(float)*sd+mu
            pred['Zero'] = np.zeros_like(y)
            pred['Historical mean (7d)'] = np.broadcast_to(history.mean(axis=1,keepdims=True),y.shape)
            pred['Persistence'] = np.broadcast_to(history[:,-1:],y.shape)
            for name,p in pred.items():
                if not np.isfinite(p).all(): raise ValueError(f'Nonfinite predictions: {sid} {name}')
                for h,n in HORIZONS.items():
                    err = p[:,:n]-y[:,:n]
                    rows.append(dict(Satellite=sid,Model=name,Horizon=h,Windows=len(X),Points=err.size,SSE=np.square(err).sum(),SAE=np.abs(err).sum()))
    if not rows: raise RuntimeError('No eligible test windows')
    sat = pd.DataFrame(rows)
    overall = sat.groupby(['Model','Horizon'],sort=False,as_index=False)[['Windows','Points','SSE','SAE']].sum()
    for table in [sat,overall]:
        table['RMSE_ns'] = np.sqrt(table.SSE/table.Points)
        table['MAE_ns'] = table.SAE/table.Points
    base = overall[overall.Model=='Persistence'].set_index('Horizon').RMSE_ns
    overall['RMSE_improvement_vs_persistence_pct'] = 100*(1-overall.RMSE_ns/overall.Horizon.map(base).replace(0,np.nan))
    sat.to_csv(ROOT/'transformer_v2_satellite_results.csv',index=False)
    overall.to_csv(ROOT/'transformer_v2_comparison.csv',index=False)
    print('\n===== COMMON TEST WINDOWS =====')
    print(int(overall.Windows.iloc[0]),'windows across',sat.Satellite.nunique(),'satellites')
    print('\n===== RMSE (ns): cumulative horizons =====')
    print(overall.pivot(index='Model',columns='Horizon',values='RMSE_ns').reindex(columns=HORIZONS).round(4).to_string())
    print('\n===== MAE (ns): cumulative horizons =====')
    print(overall.pivot(index='Model',columns='Horizon',values='MAE_ns').reindex(columns=HORIZONS).round(4).to_string())
    print('\n===== 24H SATELLITE RMSE (ns) =====')
    print(sat[sat.Horizon=='24h'].pivot(index='Satellite',columns='Model',values='RMSE_ns').round(4).to_string())
    print('\n===== 24H IMPROVEMENT VS PERSISTENCE (%) =====')
    print(overall[overall.Horizon=='24h'][['Model','RMSE_improvement_vs_persistence_pct']].round(3).to_string(index=False))
    print('\nSaved both evaluation CSV files.')

if __name__ == '__main__':
    main()
