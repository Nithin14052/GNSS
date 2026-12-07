"""Step 9: champion ensemble residuals + normality tests + GP band calibration."""
import pandas as pd, numpy as np, torch, torch.nn as nn, json, warnings
warnings.filterwarnings('ignore')
from scipy import stats

torch.set_num_threads(1)
CHAMPIONS = {'Radial_error_m':'Transformer','CrossTrack_error_m':'Transformer',
             'AlongTrack_error_m':'GRU','Clock_error_ns':'GRU'}
HINTS = ['upload_age','tod_sin','tod_cos','halfday_sin','halfday_cos',
         'orbit_sin','orbit_cos','is_MEO','is_GEO']
SEQ, HOR, PATCH = 96, 96, 8
SPLIT = pd.Timestamp('2020-11-26')

class SeqModel(nn.Module):
    def __init__(self, kind, nfeat, hidden=48):
        super().__init__()
        rnn = nn.LSTM if kind=='LSTM' else nn.GRU
        self.rnn = rnn(nfeat, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden,128), nn.ReLU(), nn.Linear(128,HOR))
    def forward(self, x):
        out,_ = self.rnn(x); return self.head(out[:,-1])

class PatchTransformer(nn.Module):
    def __init__(self, nfeat, d=64, nhead=4, nlayers=2):
        super().__init__()
        self.ntok = SEQ//PATCH
        self.embed = nn.Linear(PATCH*nfeat, d)
        self.pos = nn.Parameter(torch.randn(1,self.ntok,d)*0.02)
        enc = nn.TransformerEncoderLayer(d, nhead, dim_feedforward=128, batch_first=True, dropout=0.1)
        self.tr = nn.TransformerEncoder(enc, nlayers)
        self.head = nn.Sequential(nn.Linear(d*self.ntok,256), nn.ReLU(), nn.Linear(256,HOR))
    def forward(self, x):
        B=x.shape[0]; x=x.reshape(B,self.ntok,-1)
        x=self.embed(x)+self.pos; x=self.tr(x)
        return self.head(x.reshape(B,-1))

TARGETS = list(CHAMPIONS)
allcols = ['Satellite_ID','Timestamp_UTC','data_valid','history_valid'] + TARGETS + HINTS
df = pd.read_csv('gnss_features.csv', usecols=allcols, parse_dates=['Timestamp_UTC'])
df = df.sort_values(['Satellite_ID','Timestamp_UTC'])

residuals = {}          # target -> (n_launches, 96) residual matrix on TEST
for TARGET, kind in CHAMPIONS.items():
    FEATURES = [TARGET]+HINTS
    scalers = json.load(open(f'scaler_{TARGET}.json'))
    m = PatchTransformer(len(FEATURES)) if kind=='Transformer' else SeqModel(kind, len(FEATURES))
    m.load_state_dict(torch.load(f'{kind}_{TARGET}.pt')); m.eval()
    res = []
    with torch.no_grad():
        for sid, g in df.groupby('Satellite_ID'):
            g = g.reset_index(drop=True)
            mu, sd = scalers[sid]
            f = g[FEATURES].to_numpy(dtype=np.float32); f[:,0]=(f[:,0]-mu)/sd
            test_idx = g.index[g['Timestamp_UTC'] >= SPLIT]
            if len(test_idx)==0: continue
            launches = [i for i in test_idx[::24]
                        if i+HOR < len(g) and g.loc[i,'history_valid']==1
                        and g.loc[i:i+HOR,'data_valid'].min()==1]
            if not launches: continue
            X = torch.from_numpy(np.stack([f[i-SEQ+1:i+1] for i in launches]))
            act = np.stack([g.loc[i+1:i+HOR, TARGET].to_numpy() for i in launches])
            res.append(m(X).numpy()*sd + mu - act)
    residuals[TARGET] = np.concatenate(res)
    print(f"{TARGET}: {residuals[TARGET].shape[0]} launches, champion={kind}", flush=True)

np.savez('ensemble_residuals.npz', **residuals)

print("\n=== NORMALITY EXAM (residuals at each horizon step, pooled) ===")
rows=[]
for TARGET in TARGETS:
    R = residuals[TARGET]
    for hname, h in [('15min',0),('1h',3),('6h',23),('24h',95)]:
        r = R[:,h]
        r_c = (r - r.mean())/r.std()
        sub = np.random.default_rng(0).choice(r_c, min(len(r_c),5000), replace=False)
        W, p_sw = stats.shapiro(sub)
        rows.append(dict(target=TARGET, horizon=hname, mean=r.mean().round(4),
                         skew=round(float(stats.skew(r)),3),
                         ex_kurtosis=round(float(stats.kurtosis(r)),3),
                         shapiro_W=round(float(W),4)))
norm_tab = pd.DataFrame(rows)
print(norm_tab.to_string(index=False))
norm_tab.to_csv('normality_table.csv', index=False)
