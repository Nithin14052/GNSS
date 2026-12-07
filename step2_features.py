"""Step 2: clean grid -> hint features (orbit phase, rhythms, lags, rolling) -> gnss_features.csv"""
import pandas as pd, numpy as np

# --- bring orbital phase (Mean Anomaly) safely onto the grid as sin/cos ---
raw = pd.read_csv('GNSS_Dataset_Cleaned.csv',
                  usecols=['Satellite_ID','Timestamp_UTC','Mean_Anomaly_M_deg'])
raw['Timestamp_UTC'] = pd.to_datetime(raw['Timestamp_UTC'], format='%d-%m-%Y %H:%M')
ang = np.deg2rad(raw['Mean_Anomaly_M_deg'])
raw['orbit_sin'], raw['orbit_cos'] = np.sin(ang), np.cos(ang)

clean = pd.read_csv('gnss_clean_15min.csv', parse_dates=['Timestamp_UTC'])
pieces = []
for sid, g in raw.groupby('Satellite_ID'):
    g = g.set_index('Timestamp_UTC').sort_index()
    sc = g[['orbit_sin','orbit_cos']].groupby(level=0).mean()
    grid = clean.loc[clean['Satellite_ID']==sid, 'Timestamp_UTC']
    union = sc.index.union(pd.DatetimeIndex(grid))
    on_grid = sc.reindex(union).interpolate(method='time').reindex(pd.DatetimeIndex(grid))
    on_grid['Satellite_ID'] = sid
    pieces.append(on_grid.reset_index().rename(columns={'index':'Timestamp_UTC'}))
orbit = pd.concat(pieces, ignore_index=True)
norm = np.sqrt(orbit['orbit_sin']**2 + orbit['orbit_cos']**2).replace(0, np.nan)
orbit['orbit_sin'] /= norm; orbit['orbit_cos'] /= norm
df = clean.merge(orbit, on=['Satellite_ID','Timestamp_UTC'], how='left')
df = df.sort_values(['Satellite_ID','Timestamp_UTC']).reset_index(drop=True)

TARGETS = ['Radial_error_m','AlongTrack_error_m','CrossTrack_error_m','Clock_error_ns']
hours = df['Timestamp_UTC'].dt.hour + df['Timestamp_UTC'].dt.minute/60
df['tod_sin'], df['tod_cos'] = np.sin(2*np.pi*hours/24), np.cos(2*np.pi*hours/24)
df['halfday_sin'], df['halfday_cos'] = np.sin(2*np.pi*hours/12), np.cos(2*np.pi*hours/12)
df['upload_age'] = df['Time_Since_Upload'] / 86400.0

LAGS = {'lag_15m':1, 'lag_30m':2, 'lag_1h':4, 'lag_24h':96}
feats = []
for sid, g in df.groupby('Satellite_ID', sort=False):
    g = g.sort_values('Timestamp_UTC').copy()
    for t in TARGETS:
        for name, k in LAGS.items(): g[f'{t}__{name}'] = g[t].shift(k)
        g[f'{t}__roll2h_mean'] = g[t].rolling(8,  min_periods=8).mean()
        g[f'{t}__roll2h_std']  = g[t].rolling(8,  min_periods=8).std()
        g[f'{t}__roll6h_mean'] = g[t].rolling(24, min_periods=24).mean()
    g['history_valid'] = (g['data_valid'].rolling(97, min_periods=97).min() == 1).astype(int)
    feats.append(g)
df = pd.concat(feats, ignore_index=True)
df['is_MEO'] = (df['Orbit_type']=='MEO').astype(int)
df['is_GEO'] = (df['Orbit_type']=='GEO').astype(int)
df['is_GSO'] = (df['Orbit_type']=='GSO').astype(int)
df['sat_code'] = df['Satellite_ID'].astype('category').cat.codes
df.to_csv('gnss_features.csv', index=False)
usable = ((df['data_valid']==1)&(df['history_valid']==1)).mean()*100
print("Features:", df.shape, f"| fully usable rows: {usable:.1f}%")
