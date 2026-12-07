"""Compare all 12 methods on identical windows; reuse frozen fusion weights."""
import argparse, json
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ExpSineSquared, ConstantKernel as C
from scipy.linalg import cho_factor, cho_solve
from evaluate_all_transformer_targets import ROOT,HINTS,HORIZONS,PatchTransformer
from evaluate_three_way_fusion import TARGETS

class SeqModel(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.rnn=(nn.LSTM if kind=='LSTM' else nn.GRU)(10,48,batch_first=True)
        self.head=nn.Sequential(nn.Linear(48,128),nn.ReLU(),nn.Linear(128,96))
    def forward(self,x):
        return self.head(self.rnn(x)[0][:,-1])

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.GRU(10,48,batch_first=True)
        self.paint=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,96))
    def forward(self,x,z):
        return self.paint(torch.cat([self.enc(x)[1][-1],z],dim=1))

def gp_operator(theta,cls):
    period=45. if cls=='MEO' else 96.
    k=C(.5)*RBF(20)+C(.3)*ExpSineSquared(10,period,periodicity_bounds=(period*.8,period*1.2))+WhiteKernel(.1)
    k.theta=np.asarray(theta)
    h=np.arange(96,dtype=float)[:,None]; f=h+96
    return cho_solve(cho_factor(k(h)+np.eye(96)*1e-6),k(h,f))

def load_json(name):
    with open(ROOT/name) as f: return json.load(f)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('target',choices=TARGETS)
    target=parser.parse_args().target
    torch.set_num_threads(4)
    models={'V1':PatchTransformer(96),'V2':PatchTransformer(672),'LSTM':SeqModel('LSTM'),'GRU':SeqModel('GRU'),'GAN':Generator()}
    for name,m in models.items():
        prefix={'V1':'Transformer','V2':'Transformer_V2'}.get(name,name)
        m.load_state_dict(torch.load(ROOT/f'{prefix}_{target}.pt',map_location='cpu',weights_only=True)); m.eval()
    print('All neural checkpoints loaded.',flush=True)
    scalers=load_json(f'scaler_{target}.json'); knobs=load_json('gp_knobs.json')
    ops={c:gp_operator(knobs[f'{target}|{c}'],c) for c in ('MEO','GEOGSO')}
    saved=load_json(f'three_way_{target}_weights.json')
    assert saved['target']==target and saved['model_order']==['V1','V2','Persistence']
    two=np.asarray(saved['two_way_v2_weights']); three=np.asarray(saved['weights'])
    assert two.shape==(96,) and three.shape==(96,3) and np.all((two>=0)&(two<=1)) and np.all(three>=0) and np.allclose(three.sum(1),1)
    features=[target]+HINTS
    df=pd.read_csv(ROOT/'gnss_features.csv',usecols=['Satellite_ID','Timestamp_UTC','data_valid']+features,parse_dates=['Timestamp_UTC'])
    unit='ns' if target=='Clock_error_ns' else 'm'
    for split,expected in [('validation',1875),('test',1154)]:
        rows=[]; manifest=[]; rng=torch.Generator().manual_seed(0)
        with torch.inference_mode():
            for sid,g in df.groupby('Satellite_ID'):
                g=g.sort_values('Timestamp_UTC').reset_index(drop=True); ts=g.Timestamp_UTC
                raw=g[features].to_numpy(dtype=np.float32); mu,sd=scalers[sid]
                f=raw.copy(); f[:,0]=(f[:,0]-mu)/sd
                valid=g.data_valid.eq(1).to_numpy() & np.isfinite(f).all(axis=1)
                X=[]; Y=[]
                for i in range(671,len(g)-96,12):
                    start,end=ts.iloc[i+1],ts.iloc[i+96]
                    if split=='validation':
                        if not (pd.Timestamp('2020-11-13')<=start and end<pd.Timestamp('2020-11-26')): continue
                    elif start<pd.Timestamp('2020-11-27'): continue
                    w=slice(i-671,i+97)
                    if not valid[w].all() or not ts.iloc[w].diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all(): continue
                    X.append(f[i-671:i+1]); Y.append(raw[i+1:i+97,0]); manifest.append(dict(Satellite=sid,Launch=ts.iloc[i],ForecastStart=start,ForecastEnd=end))
                print(f'{split}: {sid}: {len(X)} windows',flush=True)
                if not X: continue
                x=torch.from_numpy(np.stack(X)); y=np.stack(Y).astype(float); preds={}
                for name,m in models.items():
                    out=[]
                    for batch in x.split(16):
                        b=batch if name=='V2' else batch[:,-96:,:]
                        if name=='GAN':
                            h=m.enc(b)[1][-1]
                            pred=torch.stack([m.paint(torch.cat([h,torch.randn(len(b),16,generator=rng)],1)) for _ in range(30)]).mean(0)
                        else: pred=m(b)
                        out.append(pred.numpy())
                    preds[name]=np.concatenate(out).astype(float)*sd+mu
                hist=x[:,:,0].numpy().astype(float)*sd+mu
                p=np.broadcast_to(hist[:,-1:],y.shape); a,b=preds['V1'],preds['V2']
                cls='MEO' if g.is_MEO.iloc[0]==1 else 'GEOGSO'
                # GP uses float64 normalization, as in the original evaluator.
                v=(hist[:,-96:]-mu)/sd
                wm=v.mean(1,keepdims=True)
                preds.update({'GP':((v-wm)@ops[cls]+wm)*sd+mu,'Persistence':p,'Zero':np.zeros_like(y),'Historical mean (7d)':np.broadcast_to(hist.mean(1,keepdims=True),y.shape),'Seasonal naive (24h)':hist[:,-96:],'Hybrid':a+(b-a)*two,'Three-way':a*three[:,0]+b*three[:,1]+p*three[:,2]})
                for name,pred in preds.items():
                    if pred.shape!=y.shape or not np.isfinite(pred).all(): raise ValueError(f'Invalid {name} predictions for {sid}')
                    for h,n in HORIZONS.items():
                        e=pred[:,:n]-y[:,:n]
                        rows.append(dict(Satellite=sid,Model=name,Horizon=h,Windows=len(y),Points=e.size,SSE=np.square(e).sum(),SAE=np.abs(e).sum()))
        if len(manifest)!=expected: raise RuntimeError(f'{split}: expected {expected} windows, got {len(manifest)}')
        sat=pd.DataFrame(rows); overall=sat.groupby(['Model','Horizon'],as_index=False)[['Windows','Points','SSE','SAE']].sum()
        for table in (sat,overall):
            table[f'RMSE_{unit}']=np.sqrt(table.SSE/table.Points); table[f'MAE_{unit}']=table.SAE/table.Points
        assert len(overall)==84 and overall.Windows.eq(expected).all()
        print(f'\n===== {split.upper()} ({expected} windows) =====')
        for metric in (f'RMSE_{unit}',f'MAE_{unit}'):
            print(metric); print(overall.pivot(index='Model',columns='Horizon',values=metric).reindex(columns=HORIZONS).round(4).to_string())
        prefix=f'all_models_{target}_{split}'
        sat.to_csv(ROOT/f'{prefix}_satellites.csv',index=False); overall.to_csv(ROOT/f'{prefix}_results.csv',index=False)
        pd.DataFrame(manifest).to_csv(ROOT/f'{prefix}_windows.csv',index=False)
    print('Saved unified results. Retrospective test, not a fresh holdout.')

if __name__=='__main__': main()
