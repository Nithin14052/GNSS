"""Step 3: three baselines + frozen exam definition -> baseline_results_raw.csv"""
import pandas as pd, numpy as np

df = pd.read_csv('gnss_features.csv', parse_dates=['Timestamp_UTC'])
df = df.sort_values(['Satellite_ID','Timestamp_UTC']).reset_index(drop=True)
TARGETS = ['Radial_error_m','AlongTrack_error_m','CrossTrack_error_m','Clock_error_ns']
SPLIT, HORIZON = pd.Timestamp('2020-11-26'), 96
H_MARKS = {'15min':1,'30min':2,'1h':4,'2h':8,'6h':24,'12h':48,'24h':96}

train_v = df[(df['Timestamp_UTC'] < SPLIT) & (df['data_valid']==1)].copy()
train_v['age_bin'] = (train_v['Time_Since_Upload'] // 900).astype(int)
habit = train_v.groupby(['Satellite_ID','age_bin'])[TARGETS].mean()

results = []
for sid, g in df.groupby('Satellite_ID'):
    g = g.reset_index(drop=True)
    test_idx = g.index[(g['Timestamp_UTC'] >= SPLIT)]
    if len(test_idx)==0: continue
    launches = [i for i in test_idx[::24] if i+HORIZON < len(g)
                and g.loc[i,'history_valid']==1 and g.loc[i:i+HORIZON,'data_valid'].min()==1]
    for i in launches:
        past2h = g.loc[i-7:i, TARGETS]
        future = g.loc[i+1:i+HORIZON, TARGETS].reset_index(drop=True)
        fut_age = (g.loc[i+1:i+HORIZON, 'Time_Since_Upload'] // 900).astype(int).values
        for t in TARGETS:
            b1 = np.full(HORIZON, g.loc[i, t])
            b2 = np.full(HORIZON, past2h[t].mean())
            hc = habit[t].get(sid, pd.Series(dtype=float))
            b3 = np.array([hc.get(a, hc.mean() if len(hc) else 0.0) for a in fut_age])
            actual = future[t].values
            for name, pred in [('B1_persistence',b1),('B2_smoothed',b2),('B3_habit',b3)]:
                for hname, h in H_MARKS.items():
                    e = pred[:h] - actual[:h]
                    results.append(dict(sat=sid, target=t, model=name, horizon=hname,
                                        rmse=np.sqrt(np.mean(e**2)), mae=np.mean(np.abs(e))))
res = pd.DataFrame(results)
res.to_csv('baseline_results_raw.csv', index=False)
board = res.groupby(['target','model','horizon'])['rmse'].mean().unstack('horizon')[list(H_MARKS)].round(3)
board.to_csv('baseline_scoreboard.csv'); print(board.to_string())
