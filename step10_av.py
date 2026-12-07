"""Step 10: translate predictions into autonomous-vehicle positioning payoff."""
import pandas as pd, numpy as np, json

TARGETS = ['Radial_error_m','AlongTrack_error_m','CrossTrack_error_m','Clock_error_ns']
SEQ, HOR = 96, 96
SPLIT = pd.Timestamp('2020-11-26')
C_NS = 0.299792458            # meters per nanosecond of clock error
PDOP = 1.5                    # good open-sky geometry multiplier

cols = ['Satellite_ID','Timestamp_UTC','data_valid','history_valid','is_MEO'] + TARGETS
df = pd.read_csv('gnss_features.csv', usecols=cols, parse_dates=['Timestamp_UTC'])
df = df.sort_values(['Satellite_ID','Timestamp_UTC'])

# rebuild actual error matrices with the SAME launch order used for residuals
acts = {t: [] for t in TARGETS}; meo_flags = []
for sid, g in df.groupby('Satellite_ID'):
    g = g.reset_index(drop=True)
    test_idx = g.index[g['Timestamp_UTC'] >= SPLIT]
    if len(test_idx)==0: continue
    launches = [i for i in test_idx[::24]
                if i+HOR < len(g) and g.loc[i,'history_valid']==1
                and g.loc[i:i+HOR,'data_valid'].min()==1]
    for i in launches:
        for t in TARGETS:
            acts[t].append(g.loc[i+1:i+HOR, t].to_numpy())
        meo_flags.append(g['is_MEO'].iloc[0]==1)
A = {t: np.stack(acts[t]) for t in TARGETS}
meo = np.array(meo_flags)
R = np.load('ensemble_residuals.npz')
assert R[TARGETS[0]].shape == A[TARGETS[0]].shape, "launch alignment mismatch"

def sisre(rad, alo, cro, clk_ns, is_meo):
    """Signal-in-space range error; constellation-dependent weights."""
    clk = clk_ns*C_NS
    a  = np.where(is_meo[:,None], 0.98, 0.99)      # radial weight
    b2 = np.where(is_meo[:,None], 1/49., 1/126.)   # along/cross weight^2
    return np.sqrt((a*rad - clk)**2 + b2*(alo**2 + cro**2))

world_A = sisre(A['Radial_error_m'], A['AlongTrack_error_m'],
                A['CrossTrack_error_m'], A['Clock_error_ns'], meo)
world_B = sisre(R['Radial_error_m'], R['AlongTrack_error_m'],
                R['CrossTrack_error_m'], R['Clock_error_ns'], meo)

steps = np.arange(1, HOR+1)
rmsA = np.sqrt((world_A**2).mean(axis=0))
rmsB = np.sqrt((world_B**2).mean(axis=0))
posA, posB = PDOP*rmsA, PDOP*rmsB

H_MARKS = {'15min':1,'30min':2,'1h':4,'2h':8,'6h':24,'12h':48,'24h':96}
tab = pd.DataFrame({
    'horizon': list(H_MARKS),
    'range_err_no_corr_m':  [rmsA[h-1].round(3) for h in H_MARKS.values()],
    'range_err_with_pred_m':[rmsB[h-1].round(3) for h in H_MARKS.values()],
})
tab['reduction_%'] = ((1 - tab['range_err_with_pred_m']/tab['range_err_no_corr_m'])*100).round(1)
tab['pos_err_no_corr_m']   = (PDOP*tab['range_err_no_corr_m']).round(3)
tab['pos_err_with_pred_m'] = (PDOP*tab['range_err_with_pred_m']).round(3)
print(tab.to_string(index=False))
tab.to_csv('av_payoff_table.csv', index=False)

# tunnel endurance: minutes until satellite-side position error crosses thresholds
print("\nTunnel story (PDOP=1.5, satellite-side only):")
for thr in (0.6, 0.8, 1.0):
    okB = np.where(posB > thr)[0]
    tB = (okB[0] if len(okB) else HOR)*0.25
    okA = np.where(posA > thr)[0]
    tA = (okA[0] if len(okA) else HOR)*0.25
    print(f"  stay under {thr:.1f} m: raw broadcast {tA:.2f} h vs with our predictions {tB:.2f} h")

np.savez('av_curves.npz', steps=steps, rmsA=rmsA, rmsB=rmsB)
