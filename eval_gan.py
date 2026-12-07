"""Step 8b: GAN exam - mean of 30 dreams per launch, plus band honesty check."""
import pandas as pd, numpy as np, torch, torch.nn as nn, json, time

torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(1)
TARGETS = ['Radial_error_m','AlongTrack_error_m','CrossTrack_error_m','Clock_error_ns']
HINTS = ['upload_age','tod_sin','tod_cos','halfday_sin','halfday_cos',
         'orbit_sin','orbit_cos','is_MEO','is_GEO']
SEQ, HOR, ZDIM, NDREAM = 96, 96, 16, 30
SPLIT = pd.Timestamp('2020-11-26')
H_MARKS = {'15min':1,'30min':2,'1h':4,'2h':8,'6h':24,'12h':48,'24h':96}

class Generator(nn.Module):
    def __init__(self, nfeat, hidden=48):
        super().__init__()
        self.enc = nn.GRU(nfeat, hidden, batch_first=True)
        self.paint = nn.Sequential(nn.Linear(hidden+ZDIM,128), nn.ReLU(),
                                   nn.Linear(128,128), nn.ReLU(), nn.Linear(128,HOR))
    def forward(self, x, z):
        _, h = self.enc(x)
        return self.paint(torch.cat([h[-1], z], dim=1))

allcols = ['Satellite_ID','Timestamp_UTC','data_valid','history_valid'] + TARGETS + HINTS
df = pd.read_csv('gnss_features.csv', usecols=allcols, parse_dates=['Timestamp_UTC'])
df = df.sort_values(['Satellite_ID','Timestamp_UTC'])

rows, cover = [], []
t0=time.time()
for TARGET in TARGETS:
    FEATURES = [TARGET] + HINTS
    scalers = json.load(open(f'scaler_{TARGET}.json'))
    G = Generator(len(FEATURES))
    G.load_state_dict(torch.load(f'GAN_{TARGET}.pt')); G.eval()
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
            dreams = torch.stack([G(X, torch.randn(len(X), ZDIM)) for _ in range(NDREAM)])
            pm = dreams.mean(0).numpy()*sd + mu
            pstd = dreams.std(0).numpy()*sd
            for hname, h in H_MARKS.items():
                e = pm[:,:h] - actuals[:,:h]
                for r, a in zip(np.sqrt((e**2).mean(axis=1)), np.abs(e).mean(axis=1)):
                    rows.append(dict(sat=sid, target=TARGET, model='GAN',
                                     horizon=hname, rmse=r, mae=a))
            cover.append(dict(target=TARGET,
                              inside=float(np.mean(np.abs(pm-actuals) <= 1.96*pstd))))
    print(f"done {TARGET} ({time.time()-t0:.0f}s)", flush=True)

gan = pd.DataFrame(rows)
gan.to_csv('gan_results_raw.csv', index=False)
board = gan.groupby(['target','horizon'])['rmse'].mean().unstack('horizon')[list(H_MARKS.keys())].round(3)
board.to_csv('gan_board.csv')
old = pd.read_csv('scoreboard_step7.csv', index_col=[0,1]) if \
      __import__('os').path.exists('scoreboard_step7.csv') else None
for t in TARGETS:
    print(f"\n=== {t} GAN RMSE ===")
    print("  ".join(f"{v:.3f}" for v in board.loc[t].values))
print("\nBand honesty (target 0.95):")
print(pd.DataFrame(cover).groupby('target')['inside'].mean().round(3).to_string())
