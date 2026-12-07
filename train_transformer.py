"""Step 6: patch-Transformer for all targets. Reads the day as 12 chapters of 2h."""
import pandas as pd, numpy as np, torch, torch.nn as nn, json, time, os

torch.manual_seed(42); np.random.seed(42); torch.set_num_threads(1)

TARGETS = ['Radial_error_m','AlongTrack_error_m','CrossTrack_error_m','Clock_error_ns']
HINTS = ['upload_age','tod_sin','tod_cos','halfday_sin','halfday_cos',
         'orbit_sin','orbit_cos','is_MEO','is_GEO']
SEQ, HOR, STRIDE = 96, 96, 12
PATCH = 8                                   # 8 steps = 2h chapters -> 12 tokens
TRAIN_END, VAL_END = pd.Timestamp('2020-11-12'), pd.Timestamp('2020-11-26')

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
    def forward(self, x):                    # x: (B, 96, nfeat)
        B = x.shape[0]
        x = x.reshape(B, self.ntok, -1)      # chop into 12 chapters
        x = self.embed(x) + self.pos         # each chapter -> a token + "chapter number"
        x = self.tr(x)                       # attention across chapters
        return self.head(x.reshape(B, -1))

def run(TARGET):
    FEATURES = [TARGET] + HINTS
    path = f'Transformer_{TARGET}.pt'
    if os.path.exists(path):
        print(f"[{TARGET}] already trained", flush=True); return
    cols = ['Satellite_ID','Timestamp_UTC','data_valid','history_valid'] + FEATURES
    df = pd.read_csv('gnss_features.csv', usecols=cols, parse_dates=['Timestamp_UTC'])
    df = df.sort_values(['Satellite_ID','Timestamp_UTC'])
    scalers = json.load(open(f'scaler_{TARGET}.json'))

    def build(split):
        X, Y = [], []
        for sid, g in df.groupby('Satellite_ID'):
            g = g.reset_index(drop=True)
            mu, sd = scalers[sid]
            f = g[FEATURES].to_numpy(dtype=np.float32); f[:,0]=(f[:,0]-mu)/sd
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
    model = PatchTransformer(len(FEATURES))
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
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
    print(f"[{TARGET}] Transformer: stopped epoch {epoch}, best practice loss {best:.4f} "
          f"({time.time()-t0:.0f}s)", flush=True)

import sys
todo = sys.argv[1:] if len(sys.argv)>1 else TARGETS
for t in todo: run(t)
