"""Frozen adaptive inference and retrospective batch parity audit."""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from evaluate_adaptive_fusion import ORDER, BANDS
from evaluate_all_models_unified import HINTS, HORIZONS, TARGETS, PatchTransformer, SeqModel, Generator, gp_operator
import json

class AdaptiveEngine:
    def __init__(self, target, root=None):
        self.root = Path(root or Path(__file__).resolve().parent)
        self.target = target
        if target not in TARGETS: raise ValueError('Unknown target')
        def load(name):
            with (self.root/name).open() as f: return json.load(f)
        cfg=load(f'adaptive_{target}_weights.json')
        self.weights=np.asarray(cfg['weights'],dtype=float)
        if cfg['target']!=target or cfg['model_order']!=ORDER or self.weights.shape!=(96,7) or not np.isfinite(self.weights).all() or (self.weights<0).any() or not np.allclose(self.weights.sum(1),1):
            raise ValueError('Invalid weights')
        self.seed=cfg['gan_seed']; self.samples=cfg['gan_samples']
        self.scalers=load(f'scaler_{target}.json'); knobs=load('gp_knobs.json')
        self.ops={c:gp_operator(knobs[f'{target}|{c}'],c) for c in ('MEO','GEOGSO')}
        self.models={'V1':PatchTransformer(96),'V2':PatchTransformer(672),'LSTM':SeqModel('LSTM'),'GRU':SeqModel('GRU'),'GAN':Generator()}
        for name,m in self.models.items():
            prefix={'V1':'Transformer','V2':'Transformer_V2'}.get(name,name)
            m.load_state_dict(torch.load(self.root/f'{prefix}_{target}.pt',map_location='cpu',weights_only=True)); m.eval()
        self.features=[target]+HINTS

    def normalize(self, sid, raw):
        mu,sd=self.scalers[sid]
        if not np.isfinite([mu,sd]).all() or sd<=0: raise ValueError('Invalid scaler')
        f=np.asarray(raw,dtype=np.float32).copy(); f[...,0]=(f[...,0]-mu)/sd
        return f

    @torch.inference_mode()
    def predict_batch(self,sid,x,cls,rng=None):
        """Normalized [N,672,10] input; RNG supplied for exact historical replay."""
        x=torch.as_tensor(x,dtype=torch.float32)
        if x.ndim!=3 or tuple(x.shape[1:])!=(672,10) or not len(x) or not torch.isfinite(x).all(): raise ValueError('Invalid input')
        mu,sd=self.scalers[sid]; preds={}
        if rng is None: rng=torch.Generator().manual_seed(self.seed)
        for name,m in self.models.items():
            out=[]
            for batch in x.split(16):
                b=batch if name=='V2' else batch[:,-96:,:]
                if name=='GAN':
                    h=m.enc(b)[1][-1]
                    pred=torch.stack([m.paint(torch.cat([h,torch.randn(len(b),16,generator=rng)],1)) for _ in range(self.samples)]).mean(0)
                else: pred=m(b)
                out.append(pred.numpy())
            preds[name]=np.concatenate(out).astype(float)*sd+mu
        hist=x[:,:,0].numpy().astype(float)*sd+mu
        v=(hist[:,-96:]-mu)/sd; wm=v.mean(1,keepdims=True)
        preds['GP']=((v-wm)@self.ops[cls]+wm)*sd+mu
        preds['Persistence']=np.broadcast_to(hist[:,-1:],(len(x),96))
        result=np.sum(np.stack([preds[k] for k in ORDER],axis=-1)*self.weights,axis=-1)
        if not np.isfinite(result).all(): raise ValueError('Nonfinite prediction')
        return result

    def predict(self,sid,history):
        """One forecast from a dataframe containing only 672 historical rows."""
        if len(history)!=672: raise ValueError('Exactly 672 historical rows required')
        if 'Satellite_ID' in history and not history.Satellite_ID.eq(sid).all(): raise ValueError('Satellite mismatch')
        ts=pd.to_datetime(history.Timestamp_UTC,utc=True)
        if ts.isna().any() or not ts.diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all() or not history.data_valid.eq(1).all(): raise ValueError('Invalid history or cadence')
        if history.is_MEO.nunique()!=1 or history.is_MEO.iloc[0] not in (0,1): raise ValueError('Invalid orbit flag')
        cls='MEO' if history.is_MEO.iloc[0]==1 else 'GEOGSO'
        y=self.predict_batch(sid,self.normalize(sid,history[self.features].to_numpy())[None],cls)[0]
        return pd.DataFrame({'Timestamp_UTC':pd.date_range(ts.iloc[-1]+pd.Timedelta(minutes=15),periods=96,freq='15min'),'Prediction':y})

def audit(target):
    e=AdaptiveEngine(target); df=pd.read_csv(e.root/'gnss_features.csv',usecols=['Satellite_ID','Timestamp_UTC','data_valid']+e.features,parse_dates=['Timestamp_UTC'])
    for split,expected in [('validation',1875),('test',1154)]:
        rng=torch.Generator().manual_seed(e.seed); errors=[]; manifest=[]; single=[]; latency=[]
        for sid,g in df.groupby('Satellite_ID'):
            g=g.sort_values('Timestamp_UTC').reset_index(drop=True); ts=g.Timestamp_UTC
            raw=g[e.features].to_numpy(dtype=np.float32); f=e.normalize(sid,raw); valid=g.data_valid.eq(1).to_numpy() & np.isfinite(f).all(1)
            X=[]; Y=[]; indices=[]
            for i in range(671,len(g)-96,12):
                start,end=ts.iloc[i+1],ts.iloc[i+96]
                if split=='validation':
                    if not (pd.Timestamp('2020-11-13')<=start and end<pd.Timestamp('2020-11-26')): continue
                elif start<pd.Timestamp('2020-11-27'): continue
                w=slice(i-671,i+97)
                if not valid[w].all() or not ts.iloc[w].diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all(): continue
                X.append(f[i-671:i+1]); Y.append(raw[i+1:i+97,0]); indices.append(i); manifest.append(dict(Satellite=sid,Launch=ts.iloc[i],ForecastStart=start,ForecastEnd=end))
            if not X: continue
            pred=e.predict_batch(sid,np.stack(X),'MEO' if g.is_MEO.iloc[0]==1 else 'GEOGSO',rng)
            errors.append(pred-np.stack(Y).astype(float))
            if split=='test':
                i=indices[0]; history=g.iloc[i-671:i+1]; t=time.perf_counter(); one=e.predict(sid,history).Prediction.to_numpy(); latency.append(time.perf_counter()-t)
                single.append(np.max(np.abs(one-pred[0])))
        assert len(manifest)==expected
        old=pd.read_csv(e.root/f'adaptive_{target}_{split}_windows.csv',parse_dates=['Launch','ForecastStart','ForecastEnd'])
        pd.testing.assert_frame_equal(pd.DataFrame(manifest),old,check_dtype=False)
        err=np.concatenate(errors); ref=pd.read_csv(e.root/f'adaptive_{target}_{split}_results.csv'); ref=ref[ref.Model=='Adaptive'].set_index('Horizon'); unit='ns' if target=='Clock_error_ns' else 'm'
        for h,n in HORIZONS.items():
            rmse=np.sqrt(np.mean(err[:,:n]**2)); mae=np.mean(np.abs(err[:,:n])); np.testing.assert_allclose([rmse,mae],ref.loc[h,[f'RMSE_{unit}',f'MAE_{unit}']].to_numpy(dtype=float),rtol=1e-5,atol=1e-6)
            print(split,h,round(rmse,6),round(mae,6),flush=True)
        print(split,'BATCH PARITY PASS',flush=True)
        if single: print('Single-request max difference (sample per satellite):',max(single),'Median seconds:',np.median(latency),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('target',choices=TARGETS); args=p.parse_args(); torch.set_num_threads(4); audit(args.target)
