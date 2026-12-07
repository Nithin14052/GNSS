"""Step 7b: grade the GP on the same exam. Also check honesty of its 95% bands."""
import pandas as pd, numpy as np, json, time, warnings
warnings.filterwarnings('ignore')
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ExpSineSquared, ConstantKernel as C

TARGETS = ['Radial_error_m','AlongTrack_error_m','CrossTrack_error_m','Clock_error_ns']
SEQ, HOR = 96, 96
SPLIT = pd.Timestamp('2020-11-26')
H_MARKS = {'15min':1,'30min':2,'1h':4,'2h':8,'6h':24,'12h':48,'24h':96}

knobs = json.load(open('gp_knobs.json'))
cols = ['Satellite_ID','Timestamp_UTC','data_valid','history_valid','is_MEO'] + TARGETS
df = pd.read_csv('gnss_features.csv', usecols=cols, parse_dates=['Timestamp_UTC'])
df = df.sort_values(['Satellite_ID','Timestamp_UTC'])

Xh = np.arange(SEQ, dtype=float)[:,None]            # history time axis: 0..95
Xf = np.arange(SEQ, SEQ+HOR, dtype=float)[:,None]   # future time axis: 96..191

rows, cover = [], []
t0=time.time()
for TARGET in TARGETS:
    scalers = json.load(open(f'scaler_{TARGET}.json'))
    for sid, g in df.groupby('Satellite_ID'):
        g = g.reset_index(drop=True)
        cls = 'MEO' if g['is_MEO'].iloc[0]==1 else 'GEOGSO'
        period = 45.0 if cls=='MEO' else 96.0
        kernel = (C(0.5)*RBF(20) +
                  C(0.3)*ExpSineSquared(10, period, periodicity_bounds=(period*0.8,period*1.2)) +
                  WhiteKernel(0.1))
        kernel.theta = np.array(knobs[f'{TARGET}|{cls}'])   # frozen knobs
        mu, sd = scalers[sid]
        v = ((g[TARGET]-mu)/sd).to_numpy(dtype=float)
        test_idx = g.index[(g['Timestamp_UTC'] >= SPLIT)]
        if len(test_idx)==0: continue
        launches = [i for i in test_idx[::24]
                    if i+HOR < len(g) and g.loc[i,'history_valid']==1
                    and g.loc[i:i+HOR,'data_valid'].min()==1]
        for i in launches:
            w = v[i-SEQ+1:i+1]; wm = w.mean()
            gp = GaussianProcessRegressor(kernel=kernel, optimizer=None, alpha=1e-6)
            gp.fit(Xh, w - wm)
            pm, ps = gp.predict(Xf, return_std=True)
            pred = (pm + wm)*sd + mu
            band = ps*sd*1.96
            actual = g.loc[i+1:i+HOR, TARGET].to_numpy()
            for hname, h in H_MARKS.items():
                e = pred[:h]-actual[:h]
                rows.append(dict(sat=sid, target=TARGET, model='GP', horizon=hname,
                                 rmse=float(np.sqrt(np.mean(e**2))), mae=float(np.mean(np.abs(e)))))
            cover.append(dict(target=TARGET,
                              inside=float(np.mean(np.abs(pred-actual) <= band))))
    print(f"done {TARGET} ({time.time()-t0:.0f}s)", flush=True)

gp_res = pd.DataFrame(rows)
gp_res.to_csv('gp_results_raw.csv', index=False)
cov = pd.DataFrame(cover).groupby('target')['inside'].mean().round(3)

gp_board = gp_res.groupby(['target','horizon'])['rmse'].mean().unstack('horizon')[list(H_MARKS.keys())].round(3)
old = pd.read_csv('scoreboard_step6.csv', index_col=[0,1])
for t in TARGETS:
    print(f"\n=== {t} (RMSE) ===")
    prev = old.loc[t].loc[['B1_persistence','B3_habit','LSTM','GRU','Transformer']]
    print(prev.to_string())
    print("GP             ", "  ".join(f"{v:.3f}" for v in gp_board.loc[t].values))
print("\nHonesty check - fraction of reality inside the GP's 95% band:")
print(cov.to_string())
gp_board.to_csv('gp_board.csv')
