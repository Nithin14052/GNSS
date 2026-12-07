"""Step 1: raw CSV -> clean 15-min grid with outage masking -> gnss_clean_15min.csv"""
import pandas as pd, numpy as np

RAW = 'GNSS_Dataset_Cleaned.csv'          # the original competition dataset
df = pd.read_csv(RAW)
df['Timestamp_UTC'] = pd.to_datetime(df['Timestamp_UTC'], format='%d-%m-%Y %H:%M')
df = df.sort_values(['Satellite_ID','Timestamp_UTC'])

TARGETS = ['Radial_error_m','AlongTrack_error_m','CrossTrack_error_m','Clock_error_ns']
EXTRAS  = ['SISRE','Ephemeris_error_m','Time_Since_Upload','Clock_spike',
           'Solar_activity_index','Ionospheric_param','Tropospheric_param',
           'Clock_bias_af0_s','Clock_drift_af1_s_s']
META    = ['Constellation','Orbit_type']
MAX_BRIDGE = pd.Timedelta(minutes=45)

cleaned, outage_report = [], []
for sid, g in df.groupby('Satellite_ID'):
    g = g.set_index('Timestamp_UTC').sort_index()
    meta = {m: g[m].iloc[0] for m in META}
    num = g[TARGETS + EXTRAS].groupby(level=0).mean()
    grid = pd.date_range(num.index.min().ceil('15min'), num.index.max().floor('15min'), freq='15min')
    ts = num.index.to_series(); gaps = ts.diff()
    long_gaps = [(ts.iloc[i-1], ts.iloc[i]) for i in np.where(gaps > MAX_BRIDGE)[0]]
    if long_gaps: outage_report.append((sid, len(long_gaps), str(max(gaps.dropna()))))
    union = num.index.union(grid)
    on_grid = num.reindex(union).interpolate(method='time').reindex(grid)
    valid = pd.Series(True, index=grid)
    for start, end in long_gaps: valid[(grid > start) & (grid < end)] = False
    on_grid.loc[~valid, TARGETS + EXTRAS] = np.nan
    on_grid['data_valid'] = valid.astype(int)
    on_grid['Clock_spike'] = (on_grid['Clock_spike'].fillna(0) > 0).astype(int)
    on_grid['Satellite_ID'] = sid
    for m, v in meta.items(): on_grid[m] = v
    cleaned.append(on_grid.reset_index().rename(columns={'index':'Timestamp_UTC'}))

out = pd.concat(cleaned, ignore_index=True)
out.to_csv('gnss_clean_15min.csv', index=False)
print("Cleaned:", out.shape, "| valid:", f"{out['data_valid'].mean()*100:.1f}%")
print(pd.DataFrame(outage_report, columns=['Satellite','Num_outages','Longest']).to_string(index=False))
