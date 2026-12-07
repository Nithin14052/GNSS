from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ExpSineSquared, ConstantKernel as C
ROOT=Path(__file__).resolve().parent
TARGETS=['Radial_error_m','AlongTrack_error_m','CrossTrack_error_m','Clock_error_ns']
HINTS=['upload_age','tod_sin','tod_cos','halfday_sin','halfday_cos','orbit_sin','orbit_cos','is_MEO','is_GEO']
MODELS=['LSTM','GRU','Transformer','GP','GAN']
HORIZONS={'15min':1,'30min':2,'1h':4,'2h':8,'6h':24,'12h':48,'24h':96}
class SeqModel(nn.Module):
    def __init__(self,kind):
        super().__init__(); self.rnn=(nn.LSTM if kind=='LSTM' else nn.GRU)(10,48,batch_first=True); self.head=nn.Sequential(nn.Linear(48,128),nn.ReLU(),nn.Linear(128,96))
    def forward(self,x): return self.head(self.rnn(x)[0][:,-1])
class PatchTransformer(nn.Module):
    def __init__(self):
        super().__init__(); self.embed=nn.Linear(80,64); self.pos=nn.Parameter(torch.randn(1,12,64)*.02); self.tr=nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,dim_feedforward=128,batch_first=True,dropout=.1),2); self.head=nn.Sequential(nn.Linear(768,256),nn.ReLU(),nn.Linear(256,96))
    def forward(self,x): return self.head(self.tr(self.embed(x.reshape(len(x),12,80))+self.pos).reshape(len(x),-1))
class Generator(nn.Module):
    def __init__(self):
        super().__init__(); self.enc=nn.GRU(10,48,batch_first=True); self.paint=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,96))
    def forward(self,x,z): return self.paint(torch.cat([self.enc(x)[1][-1],z],dim=1))
def load_data():
    return pd.read_csv(ROOT/'gnss_features.csv',usecols=['Satellite_ID','Timestamp_UTC','data_valid','history_valid']+TARGETS+HINTS,parse_dates=['Timestamp_UTC']).sort_values(['Satellite_ID','Timestamp_UTC'])
def eligible(g,target):
    good=(g.data_valid.eq(1)&np.isfinite(g[[target]+HINTS]).all(axis=1)).rolling(96).sum().eq(96)
    contiguous=g.Timestamp_UTC.diff().eq(pd.Timedelta(minutes=15)).rolling(95).sum().eq(95)
    return g.index[good & contiguous & g.history_valid.eq(1)].tolist()
def load_model(kind,target):
    m=SeqModel(kind) if kind in ['LSTM','GRU'] else PatchTransformer() if kind=='Transformer' else Generator()
    m.load_state_dict(torch.load(ROOT/f'{kind}_{target}.pt',map_location='cpu',weights_only=True)); return m.eval()
def forecast(g,i,target,kind,n,model=None):
    if i not in eligible(g,target): raise ValueError('Invalid history window')
    sid=str(g.iloc[i].Satellite_ID); mu,sd=json.loads((ROOT/f'scaler_{target}.json').read_text())[sid]
    w=g.iloc[i-95:i+1]; f=w[[target]+HINTS].to_numpy(dtype=np.float32,copy=True); f[:,0]=(f[:,0]-mu)/sd
    if kind=='GP':
        cls='MEO' if w.is_MEO.iloc[0]==1 else 'GEOGSO'; period=45. if cls=='MEO' else 96.
        kernel=C(.5)*RBF(20)+C(.3)*ExpSineSquared(10,period,periodicity_bounds=(period*.8,period*1.2))+WhiteKernel(.1)
        kernel.theta=np.array(json.loads((ROOT/'gp_knobs.json').read_text())[f'{target}|{cls}']); v=(w[target].to_numpy(dtype=float)-mu)/sd; wm=v.mean()
        gp=GaussianProcessRegressor(kernel=kernel,optimizer=None,alpha=1e-6).fit(np.arange(96)[:,None],v-wm); pred,std=gp.predict(np.arange(96,192)[:,None],return_std=True); pred=pred+wm
    else:
        m=model if model is not None else load_model(kind,target); x=torch.from_numpy(f[None]); std=None
        with torch.inference_mode():
            if kind=='GAN':
                z=torch.randn(30,16,generator=torch.Generator().manual_seed(0)); dreams=m(x.repeat(30,1,1),z); pred=dreams.mean(0).numpy(); std=dreams.std(0).numpy()
            else: pred=m(x)[0].numpy()
    times=pd.date_range(w.Timestamp_UTC.iloc[-1]+pd.Timedelta(minutes=15),periods=n,freq='15min'); out=pd.DataFrame({'Timestamp_UTC':times,'Prediction':(pred*sd+mu)[:n]})
    actual=g.set_index('Timestamp_UTC'); out['Actual']=actual[target].where(actual.data_valid.eq(1)).reindex(times).to_numpy()
    if std is not None:
        out['Lower']=out.Prediction-1.96*std[:n]*sd; out['Upper']=out.Prediction+1.96*std[:n]*sd
    return out
