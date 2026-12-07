"""Step 9b: calibrate GP bands on the practice window, verify on the exam window."""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ExpSineSquared, ConstantKernel as C

TARGETS = ['Radial_error_m','AlongTrack_error_m','CrossTrack_error_m','Clock_error_ns']
SEQ, HOR = 96, 96
VAL_START, SPLIT = pd.Timestamp('2020-11-12'), pd.Timestamp('2020-11-26')
knobs = json.load(open('gp_knobs.json'))
cols = ['Satellite_ID','Timestamp_UTC','data_valid','history_valid','is_MEO'] + TARGETS
df = pd.read_csv('gnss_features.csv', usecols=cols, parse_dates=['Timestamp_UTC'])
df = df.sort_values(['Satellite_ID','Timestamp_UTC'])
Xh = np.arange(SEQ, dtype=float)[:,None]; Xf = np.arange(SEQ, SEQ+HOR, dtype=float)[:,None]

def gp_pass(target, lo, hi):
    """Run GP launches with launch time in [lo,hi); return |err| and sigma arrays."""
    scalers = json.load(open(f'scaler_{target}.json'))
    E, S = [], []
    for sid, g in df.groupby('Satellite_ID'):
        g = g.reset_index(drop=True)
        cls = 'MEO' if g['is_MEO'].iloc[0]==1 else 'GEOGSO'
        period = 45.0 if cls=='MEO' else 96.0
        kernel = (C(0.5)*RBF(20) + C(0.3)*ExpSineSquared(10, period,
                  periodicity_bounds=(period*0.8,period*1.2)) + WhiteKernel(0.1))
        kernel.theta = np.array(knobs[f'{target}|{cls}'])
        mu, sd = scalers[sid]
        v = ((g[target]-mu)/sd).to_numpy(dtype=float)
        idx = g.index[(g['Timestamp_UTC']>=lo)&(g['Timestamp_UTC']<hi)]
        if len(idx)==0: continue
        launches = [i for i in idx[::24] if i+HOR < len(g)
                    and g.loc[i,'history_valid']==1 and g.loc[i:i+HOR,'data_valid'].min()==1]
        for i in launches:
            w = v[i-SEQ+1:i+1]; wm = w.mean()
            gp = GaussianProcessRegressor(kernel=kernel, optimizer=None, alpha=1e-6)
            gp.fit(Xh, w-wm)
            pm, ps = gp.predict(Xf, return_std=True)
            pred = (pm+wm)*sd+mu
            act = g.loc[i+1:i+HOR, target].to_numpy()
            E.append(np.abs(pred-act)); S.append(ps*sd)
    return np.concatenate(E), np.concatenate(S)

factors, report = {}, []
for T in TARGETS:
    Ev, Sv = gp_pass(T, VAL_START, SPLIT)               # practice window
    c = float(np.quantile(Ev/(1.96*Sv + 1e-12), 0.95))  # widen so 95% fits
    factors[T] = round(c, 3)
    Et, St = gp_pass(T, SPLIT, pd.Timestamp('2100-01-01'))
    before = float((Et <= 1.96*St).mean())
    after  = float((Et <= c*1.96*St).mean())
    report.append(dict(target=T, widen_factor=factors[T],
                       coverage_before=round(before,3), coverage_after=round(after,3)))
    print(f"{T}: widen x{factors[T]} | coverage {before:.1%} -> {after:.1%}", flush=True)

json.dump(factors, open('gp_calibration.json','w'))
pd.DataFrame(report).to_csv('gp_calibration_report.csv', index=False)
