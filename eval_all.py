"""Step 5b: grade all LSTM+GRU models on the same exam as the baselines."""
import pandas as pd, numpy as np, torch, torch.nn as nn, json

TARGETS = ['Radial_error_m','AlongTrack_error_m','CrossTrack_error_m','Clock_error_ns']
HINTS = ['upload_age','tod_sin','tod_cos','halfday_sin','halfday_cos',
         'orbit_sin','orbit_cos','is_MEO','is_GEO']
SEQ, HOR = 96, 96
SPLIT = pd.Timestamp('2020-11-26')
H_MARKS = {'15min':1,'30min':2,'1h':4,'2h':8,'6h':24,'12h':48,'24h':96}

class SeqModel(nn.Module):
    def __init__(self, kind, nfeat, hidden=48):
        super().__init__()
        rnn = nn.LSTM if kind=='LSTM' else nn.GRU
        self.rnn = rnn(nfeat, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden,128), nn.ReLU(), nn.Linear(128,HOR))
    def forward(self, x):
        out,_ = self.rnn(x); return self.head(out[:,-1])

allcols = ['Satellite_ID','Timestamp_UTC','data_valid','history_valid'] + TARGETS + HINTS
df = pd.read_csv('gnss_features.csv', usecols=allcols, parse_dates=['Timestamp_UTC'])
df = df.sort_values(['Satellite_ID','Timestamp_UTC'])

rows = []
for TARGET in TARGETS:
    FEATURES = [TARGET] + HINTS
    scalers = json.load(open(f'scaler_{TARGET}.json'))
    models = {}
    for kind in ('LSTM','GRU'):
        m = SeqModel(kind, len(FEATURES))
        m.load_state_dict(torch.load(f'{kind}_{TARGET}.pt'))
        m.eval(); models[kind] = m
    with torch.no_grad():
        for sid, g in df.groupby('Satellite_ID'):
            g = g.reset_index(drop=True)
            mu, sd = scalers[sid]
            f = g[FEATURES].to_numpy(dtype=np.float32); f[:,0]=(f[:,0]-mu)/sd
            test_idx = g.index[(g['Timestamp_UTC'] >= SPLIT)]
            if len(test_idx)==0: continue
            launches = [i for i in test_idx[::24]
                        if i+HOR < len(g)
                        and g.loc[i,'history_valid']==1
                        and g.loc[i:i+HOR,'data_valid'].min()==1]
            if not launches: continue
            X = torch.from_numpy(np.stack([f[i-SEQ+1:i+1] for i in launches]))
            actuals = np.stack([g.loc[i+1:i+HOR, TARGET].to_numpy() for i in launches])
            for kind, m in models.items():
                preds = m(X).numpy()*sd + mu
                for hname, h in H_MARKS.items():
                    e = preds[:,:h] - actuals[:,:h]
                    per_launch_rmse = np.sqrt((e**2).mean(axis=1))
                    for sat_rmse, ae in zip(per_launch_rmse, np.abs(e).mean(axis=1)):
                        rows.append(dict(sat=sid, target=TARGET, model=kind,
                                         horizon=hname, rmse=sat_rmse, mae=ae))
    print(f"done {TARGET}", flush=True)

res = pd.DataFrame(rows)
res.to_csv('neural_results_raw.csv', index=False)

base = pd.read_csv('baseline_results_raw.csv')
full = pd.concat([base, res], ignore_index=True)
board = full.groupby(['target','model','horizon'])['rmse'].mean().unstack('horizon')
board = board[list(H_MARKS.keys())].round(3)
board.to_csv('scoreboard_step5.csv')
for t in TARGETS:
    print(f"\n=== {t} (RMSE) ===")
    print(board.loc[t].to_string())
