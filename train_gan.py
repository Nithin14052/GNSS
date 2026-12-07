"""Step 8: conditional GAN per target. G dreams futures from history+noise; D detects fakes."""
import pandas as pd, numpy as np, torch, torch.nn as nn, json, time, os, sys

torch.manual_seed(42); np.random.seed(42); torch.set_num_threads(1)

TARGETS = ['Radial_error_m','AlongTrack_error_m','CrossTrack_error_m','Clock_error_ns']
HINTS = ['upload_age','tod_sin','tod_cos','halfday_sin','halfday_cos',
         'orbit_sin','orbit_cos','is_MEO','is_GEO']
SEQ, HOR, STRIDE, ZDIM = 96, 96, 12, 16
TRAIN_END, VAL_END = pd.Timestamp('2020-11-12'), pd.Timestamp('2020-11-26')

class Generator(nn.Module):
    def __init__(self, nfeat, hidden=48):
        super().__init__()
        self.enc = nn.GRU(nfeat, hidden, batch_first=True)
        self.paint = nn.Sequential(nn.Linear(hidden+ZDIM,128), nn.ReLU(),
                                   nn.Linear(128,128), nn.ReLU(), nn.Linear(128,HOR))
    def forward(self, x, z):
        _, h = self.enc(x)                       # read the history
        return self.paint(torch.cat([h[-1], z], dim=1))

class Discriminator(nn.Module):
    def __init__(self, nfeat, hidden=48):
        super().__init__()
        self.enc = nn.GRU(nfeat, hidden, batch_first=True)
        self.judge = nn.Sequential(nn.Linear(hidden+HOR,128), nn.ReLU(),
                                   nn.Linear(128,64), nn.ReLU(), nn.Linear(64,1))
    def forward(self, x, fut):
        _, h = self.enc(x)
        return self.judge(torch.cat([h[-1], fut], dim=1))

def run(TARGET):
    gpath = f'GAN_{TARGET}.pt'
    if os.path.exists(gpath):
        print(f"[{TARGET}] GAN exists, skipping", flush=True); return
    FEATURES = [TARGET] + HINTS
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
    G, D = Generator(len(FEATURES)), Discriminator(len(FEATURES))
    optG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5,0.999))
    optD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5,0.999))
    mse = nn.MSELoss()
    best, wait = np.inf, 0
    for epoch in range(1, 26):
        G.train(); D.train(); perm = torch.randperm(len(Xtr))
        for b in range(0, len(Xtr), 256):
            idx = perm[b:b+256]; x, y = Xtr[idx], Ytr[idx]
            # --- detective's turn (LSGAN: real->1, fake->0) ---
            z = torch.randn(len(idx), ZDIM)
            with torch.no_grad(): fake = G(x, z)
            optD.zero_grad()
            lossD = mse(D(x,y), torch.ones(len(idx),1)) + mse(D(x,fake), torch.zeros(len(idx),1))
            lossD.backward(); optD.step()
            # --- forger's turn (fool detective + stay near reality) ---
            z = torch.randn(len(idx), ZDIM)
            optG.zero_grad()
            fake = G(x, z)
            lossG = mse(D(x,fake), torch.ones(len(idx),1)) + 0.5*mse(fake, y)
            lossG.backward(); optG.step()
        # practice score: accuracy of the mean of 10 dreams
        G.eval()
        with torch.no_grad():
            dreams = torch.stack([G(Xva, torch.randn(len(Xva), ZDIM)) for _ in range(10)])
            vl = mse(dreams.mean(0), Yva).item()
        if vl < best - 1e-4:
            best, wait = vl, 0; torch.save(G.state_dict(), gpath)
        else:
            wait += 1
            if wait >= 5: break
    print(f"[{TARGET}] GAN: stopped epoch {epoch}, best practice loss {best:.4f} "
          f"({time.time()-t0:.0f}s)", flush=True)

todo = sys.argv[1:] if len(sys.argv)>1 else TARGETS
for t in todo: run(t)
