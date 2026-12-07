"""Step 6b: grade the Transformer on the same exam; append to combined results."""
import pandas as pd, numpy as np, torch, torch.nn as nn, json

TARGETS = ['Radial_error_m','AlongTrack_error_m','CrossTrack_error_m','Clock_error_ns']
HINTS = ['upload_age','tod_sin','tod_cos','halfday_sin','halfday_cos',
         'orbit_sin','orbit_cos','is_MEO','is_GEO']
SEQ, HOR, PATCH = 96, 96, 8
SPLIT = pd.Timestamp('2020-11-26')
H_MARKS = {'15min':1,'30min':2,'1h':4,'2h':8,'6h':24,'12h':48,'24h':96}

class PatchTransformer(nn.Module):
    def __init__(self, nfeat, d=64, nhead=4, nlayers=2):
        super().__init__()
        self.ntok = SEQ // PATCH
        self.embed = nn.Linear(PATCH*nfeat, d)
        self.pos = nn.Parameter(torch.randn(1, self.ntok, d)*0.02)
        enc = nn.TransformerEncoderLayer(d, nhead, dim_feedforward=128,
                                         batch_first=True, dropout=0.1)
        self.tr = nn.TransformerEncoder(enc, nlayers)
        self.head = nn.Sequential(nn.Linear(d*self.ntok, 256), nn.ReLU(), nn.Linear(256, HOR))
    def forward(self, x):
        B = x.shape[0]
        x = x.reshape(B, self.ntok, -1)
        x = self.embed(x) + self.pos
        x = self.tr(x)
        return self.head(x.reshape(B, -1))

allcols = ['Satellite_ID','Timestamp_UTC','data_valid','history_valid'] + TARGETS + HINTS
df = pd.read_csv('gnss_features.csv', usecols=allcols, parse_dates=['Timestamp_UTC'])
df = df.sort_values(['Satellite_ID','Timestamp_UTC'])

rows = []
for TARGET in TARGETS:
    FEATURES = [TARGET] + HINTS
    scalers = json.load(open(f'scaler_{TARGET}.json'))
    m = PatchTransformer(len(FEATURES))
    m.load_state_dict(torch.load(f'Transformer_{TARGET}.pt'))
    m.eval()
    with torch.no_grad():
        for sid, g in df.groupby('Satellite_ID'):
            g = g.reset_index(drop=True)
            mu, sd = scalers[sid]
            f = g[FEATURES].to_numpy(dtype=np.float32); f[:,0]=(f[:,0]-mu)/sd
            test_idx = g.index[(g['Timestamp_UTC'] >= SPLIT)]
            if len(test_idx)==0: continue
            launches = [i for i in test_idx[::24]
                        if i+HOR < len(g) and g.loc[i,'history_valid']==1
                        and g.loc[i:i+HOR,'data_valid'].min()==1]
            if not launches: continue
            X = torch.from_numpy(np.stack([f[i-SEQ+1:i+1] for i in launches]))
            actuals = np.stack([g.loc[i+1:i+HOR, TARGET].to_numpy() for i in launches])
            preds = m(X).numpy()*sd + mu
            for hname, h in H_MARKS.items():
                e = preds[:,:h] - actuals[:,:h]
                for r, a in zip(np.sqrt((e**2).mean(axis=1)), np.abs(e).mean(axis=1)):
                    rows.append(dict(sat=sid, target=TARGET, model='Transformer',
                                     horizon=hname, rmse=r, mae=a))
    print("done", TARGET, flush=True)

tr = pd.DataFrame(rows)
neur = pd.read_csv('neural_results_raw.csv')
neur = neur[neur['model']!='Transformer']
combined = pd.concat([neur, tr], ignore_index=True)
combined.to_csv('neural_results_raw.csv', index=False)

base = pd.read_csv('baseline_results_raw.csv')
full = pd.concat([base, combined], ignore_index=True)
board = full.groupby(['target','model','horizon'])['rmse'].mean().unstack('horizon')
board = board[list(H_MARKS.keys())].round(3)
board.to_csv('scoreboard_step6.csv')
for t in TARGETS:
    print(f"\n=== {t} (RMSE) ===")
    print(board.loc[t].loc[['B1_persistence','B3_habit','LSTM','GRU','Transformer']].to_string())
