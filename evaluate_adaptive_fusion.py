"""Validation-only convex fusion; preserve original unified outputs."""
import argparse, json
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from evaluate_all_models_unified import ROOT,HINTS,HORIZONS,PatchTransformer,TARGETS,SeqModel,Generator,gp_operator,load_json

ORDER=['V1','V2','Persistence','LSTM','GRU','GP','GAN']
BANDS=[('15min',0,1),('30min',1,2),('1h',2,4),('2h',4,8),('6h',8,24),('12h',24,48),('24h',48,96)]

def simplex_fit(x,y):
    # Scale the quadratic objective for numerical conditioning.
    d=x-y[:,None]
    q=d.T@d/len(y)
    q=q/max(float(np.max(np.abs(q))),1e-15)
    initial=np.full(x.shape[1],1/x.shape[1])
    result=minimize(lambda w: float(w@q@w),initial,jac=lambda w:2*q@w,
                    bounds=[(0,1)]*len(initial),constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)}],
                    method='SLSQP',options={'ftol':1e-13,'maxiter':1000})
    if not result.success: raise RuntimeError(result.message)
    w=np.maximum(result.x,0); w/=w.sum()
    return w

def fit_weights(chunks):
    weights=np.empty((96,len(ORDER)))
    for label,lo,hi in BANDS:
        y=np.concatenate([y[:,lo:hi].ravel() for _,y,_ in chunks])
        x=np.concatenate([np.stack([p[k][:,lo:hi] for k in ORDER],axis=-1).reshape(-1,len(ORDER)) for _,_,p in chunks])
        w=simplex_fit(x,y)
        weights[lo:hi]=w
    assert np.isfinite(weights).all() and (weights>=0).all() and np.allclose(weights.sum(1),1)
    return weights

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
        rows=[]; manifest=[]; chunks=[]; rng=torch.Generator().manual_seed(0)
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
                chunks.append((sid,y,preds))
        if len(manifest)!=expected: raise RuntimeError(f'{split}: expected {expected} windows, got {len(manifest)}')
        old=pd.read_csv(ROOT/f'all_models_{target}_{split}_windows.csv',parse_dates=['Launch','ForecastStart','ForecastEnd'])
        pd.testing.assert_frame_equal(pd.DataFrame(manifest),old,check_dtype=False)
        if split=='validation':
            weights=fit_weights(chunks)
            print('Validation-fitted weights (columns: '+', '.join(ORDER)+')')
            for label,lo,hi in BANDS: print(label, np.round(weights[lo],4))
            with open(ROOT/f'adaptive_{target}_weights.json','w') as f:
                json.dump(dict(target=target,model_order=ORDER,weights=weights.tolist(),validation_start='2020-11-13',validation_end_exclusive='2020-11-26',test_start='2020-11-27',gan_seed=0,gan_samples=30),f,indent=2)
        for sid,y,preds in chunks:
            preds['Adaptive']=np.sum(np.stack([preds[k] for k in ORDER],axis=-1)*weights,axis=-1)
            for name,pred in preds.items():
                for h,n in HORIZONS.items():
                    e=pred[:,:n]-y[:,:n]
                    rows.append(dict(Satellite=sid,Model=name,Horizon=h,Windows=len(y),Points=e.size,SSE=np.square(e).sum(),SAE=np.abs(e).sum()))
        sat=pd.DataFrame(rows); overall=sat.groupby(['Model','Horizon'],as_index=False)[['Windows','Points','SSE','SAE']].sum()
        for table in (sat,overall):
            table[f'RMSE_{unit}']=np.sqrt(table.SSE/table.Points); table[f'MAE_{unit}']=table.SAE/table.Points
        assert len(overall)==91 and overall.Windows.eq(expected).all()
        previous=pd.read_csv(ROOT/f'all_models_{target}_{split}_results.csv').set_index(['Model','Horizon']).sort_index()
        current=overall[overall.Model!='Adaptive'].set_index(['Model','Horizon']).sort_index()
        for metric in (f'RMSE_{unit}',f'MAE_{unit}'):
            np.testing.assert_allclose(current[metric],previous[metric],rtol=1e-5,atol=1e-6)
        print('Manifest and original 12 model metrics match previous evaluation.')
        print(f'\n===== {split.upper()} ({expected} windows) =====')
        for metric in (f'RMSE_{unit}',f'MAE_{unit}'):
            print(metric); print(overall.pivot(index='Model',columns='Horizon',values=metric).reindex(columns=HORIZONS).round(4).to_string())
        prefix=f'adaptive_{target}_{split}'
        sat.to_csv(ROOT/f'{prefix}_satellites.csv',index=False); overall.to_csv(ROOT/f'{prefix}_results.csv',index=False)
        pd.DataFrame(manifest).to_csv(ROOT/f'{prefix}_windows.csv',index=False)
    print('Saved adaptive results. Retrospective test, not a fresh holdout.')

if __name__=='__main__': main()
