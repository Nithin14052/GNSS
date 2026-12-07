"""Step 5: train LSTM + GRU for any target. Usage: python3 train_pair.py <TARGET>"""
import pandas as pd, numpy as np, torch, torch.nn as nn, json, time, sys, os

if len(sys.argv) < 2:
    import subprocess
    for t in ['Clock_error_ns','Radial_error_m','AlongTrack_error_m','CrossTrack_error_m']:
        subprocess.run([sys.executable, __file__, t], check=True)
    sys.exit(0)
TARGET = sys.argv[1]
torch.manual_seed(42); np.random.seed(42); torch.set_num_threads(1)

HINTS = ['upload_age','tod_sin','tod_cos','halfday_sin','halfday_cos',
         'orbit_sin','orbit_cos','is_MEO','is_GEO']
FEATURES = [TARGET] + HINTS
SEQ, HOR, STRIDE = 96, 96, 12
TRAIN_END, VAL_END = pd.Timestamp('2020-11-12'), pd.Timestamp('2020-11-26')

cols = ['Satellite_ID','Timestamp_UTC','data_valid','history_valid'] + FEATURES
df = pd.read_csv('gnss_features.csv', usecols=cols, parse_dates=['Timestamp_UTC'])
df = df.sort_values(['Satellite_ID','Timestamp_UTC'])

scalers = {}
for sid, g in df.groupby('Satellite_ID'):
    tr = g[(g['Timestamp_UTC'] < TRAIN_END) & (g['data_valid']==1)][TARGET]
    mu, sd = float(tr.mean()), float(tr.std())
    scalers[sid] = (mu, sd if sd > 1e-9 else 1.0)
json.dump(scalers, open(f'scaler_{TARGET}.json','w'))

def build(split):
    X, Y = [], []
    for sid, g in df.groupby('Satellite_ID'):
        g = g.reset_index(drop=True)
        mu, sd = scalers[sid]
        f = g[FEATURES].to_numpy(dtype=np.float32); f[:,0] = (f[:,0]-mu)/sd
        valid = g['data_valid'].to_numpy(); ts = g['Timestamp_UTC']
        for i in range(SEQ, len(g)-HOR, STRIDE):
            t = ts.iloc[i]
            if split=='train' and not (t < TRAIN_END): continue
            if split=='val'   and not (TRAIN_END <= t < VAL_END): continue
            if valid[i-SEQ:i+HOR+1].min() < 1: continue
            X.append(f[i-SEQ+1:i+1]); Y.append(f[i+1:i+1+HOR,0])
    return torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Y))

t0=time.time()
Xtr, Ytr = build('train'); Xva, Yva = build('val')
print(f"[{TARGET}] flashcards: train {len(Xtr)}, val {len(Xva)} ({time.time()-t0:.0f}s)", flush=True)

class SeqModel(nn.Module):
    def __init__(self, kind, nfeat=len(FEATURES), hidden=48):
        super().__init__()
        rnn = nn.LSTM if kind=='LSTM' else nn.GRU
        self.rnn = rnn(nfeat, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden,128), nn.ReLU(), nn.Linear(128,HOR))
    def forward(self, x):
        out,_ = self.rnn(x); return self.head(out[:,-1])

def train(kind):
    path = f'{kind}_{TARGET}.pt'
    if os.path.exists(path):
        print(f"[{TARGET}] {kind} already trained, skipping.", flush=True); return
    model = SeqModel(kind)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.MSELoss()
    best, wait = np.inf, 0
    for epoch in range(1, 31):
        model.train(); perm = torch.randperm(len(Xtr))
        for b in range(0, len(Xtr), 256):
            idx = perm[b:b+256]
            opt.zero_grad(); loss = lossf(model(Xtr[idx]), Ytr[idx])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): vl = lossf(model(Xva), Yva).item()
        if vl < best - 1e-4:
            best, wait = vl, 0; torch.save(model.state_dict(), path)
        else:
            wait += 1
            if wait >= 4: break
    print(f"[{TARGET}] {kind}: stopped epoch {epoch}, best practice loss {best:.4f} "
          f"({time.time()-t0:.0f}s)", flush=True)

train('LSTM'); train('GRU')
