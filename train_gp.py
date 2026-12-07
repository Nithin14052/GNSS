"""Step 7a: learn GP kernel knobs from training windows (per target, per orbit class)."""
import pandas as pd, numpy as np, json, time, warnings
warnings.filterwarnings('ignore')
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ExpSineSquared, ConstantKernel as C

np.random.seed(42)
TARGETS = ['Radial_error_m','AlongTrack_error_m','CrossTrack_error_m','Clock_error_ns']
SEQ = 96
TRAIN_END = pd.Timestamp('2020-11-12')
N_WINDOWS = 24                       # sample windows per (target, orbit class)

cols = ['Satellite_ID','Timestamp_UTC','data_valid','is_MEO'] + TARGETS
df = pd.read_csv('gnss_features.csv', usecols=cols, parse_dates=['Timestamp_UTC'])
df = df.sort_values(['Satellite_ID','Timestamp_UTC'])

knobs = {}
t0 = time.time()
for TARGET in TARGETS:
    scalers = json.load(open(f'scaler_{TARGET}.json'))
    for cls, period in [('MEO', 45.0), ('GEOGSO', 96.0)]:   # orbit rhythm in 15-min steps
        sub = df[(df['is_MEO']==1) if cls=='MEO' else (df['is_MEO']==0)]
        wins = []
        for sid, g in sub.groupby('Satellite_ID'):
            g = g[(g['Timestamp_UTC'] < TRAIN_END)].reset_index(drop=True)
            mu, sd = scalers[sid]
            v = ((g[TARGET]-mu)/sd).to_numpy(dtype=float)
            ok = g['data_valid'].to_numpy()
            idxs = [i for i in range(SEQ, len(g), 200) if ok[i-SEQ:i].min()==1]
            for i in idxs: wins.append(v[i-SEQ:i])
        np.random.shuffle(wins); wins = wins[:N_WINDOWS]
        X = np.arange(SEQ, dtype=float)[:,None]
        params = []
        kernel = (C(0.5)*RBF(length_scale=20) +
                  C(0.3)*ExpSineSquared(length_scale=10, periodicity=period,
                                        periodicity_bounds=(period*0.8, period*1.2)) +
                  WhiteKernel(0.1))
        for w in wins:
            gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=0, alpha=1e-6)
            gp.fit(X, w - w.mean())
            params.append(gp.kernel_.theta)               # log-space knob values
        knobs[f'{TARGET}|{cls}'] = np.median(np.stack(params), axis=0).tolist()
        print(f"{TARGET} {cls}: knobs learned from {len(wins)} windows ({time.time()-t0:.0f}s)", flush=True)

json.dump(knobs, open('gp_knobs.json','w'))
print("Saved gp_knobs.json")
