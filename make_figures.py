"""Regenerate the final scoreboard and every report figure from the result files.
Run after the pipeline:  python make_figures.py   ->  figures/*.png, scoreboard_final.csv
"""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

os.makedirs('figures', exist_ok=True)
TARGETS = ['Radial_error_m','AlongTrack_error_m','CrossTrack_error_m','Clock_error_ns']
UNITS = dict(zip(TARGETS, ['m','m','m','ns']))
H = ['15min','30min','1h','2h','6h','12h','24h']; HH = [0.25,0.5,1,2,6,12,24]
XT = ['15m','30m','1h','2h','6h','12h','24h']
BASE = ['B1_persistence','B2_smoothed','B3_habit']
AI = [('LSTM','tab:red','o-'),('GRU','tab:purple','o-'),('Transformer','tab:orange','o-'),
      ('GP','tab:green','s-'),('GAN','tab:brown','d-')]

def have(*files): return all(os.path.exists(f) for f in files)

# ---------- 1. final scoreboard (all models, all horizons) ----------
parts = [f for f in ['baseline_results_raw.csv','neural_results_raw.csv',
                     'gp_results_raw.csv','gan_results_raw.csv'] if os.path.exists(f)]
raw = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True)
board = raw.groupby(['target','model','horizon'])['rmse'].mean().unstack('horizon')[H].round(3)
board.to_csv('scoreboard_final.csv')
print("scoreboard_final.csv written")

fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
for ax, t in zip(axes.flat, TARGETS):
    b = board.loc[t]
    ax.plot(HH, b.loc[[m for m in BASE if m in b.index]].min(), '.--', color='gray', label='best baseline')
    for m, c, st in AI:
        if m in b.index: ax.plot(HH, b.loc[m], st, color=c, label=m, lw=1.6, ms=4)
    ax.set_xscale('log'); ax.set_xticks(HH); ax.set_xticklabels(XT)
    ax.set_title(t); ax.set_ylabel(f'RMSE ({UNITS[t]})'); ax.grid(alpha=0.3); ax.legend(fontsize=7)
plt.suptitle('All models vs best baseline (test window, 1,078 launch points)')
plt.tight_layout(); plt.savefig('figures/scoreboard_all_models.png', dpi=110, bbox_inches='tight'); plt.close()

# improvement of best AI model over best baseline
rows = []
for t in TARGETS:
    b = board.loc[t]
    if not any(m in b.index for m in BASE) or all(m in BASE for m in b.index): continue
    bb = b.loc[[m for m in BASE if m in b.index]].min()
    ai = b.drop(index=[m for m in BASE if m in b.index])
    rows.append([t] + list(((bb - ai.min())/bb*100).round(1)) + [ai.loc[:, '24h'].idxmin()])
pd.DataFrame(rows, columns=['target']+H+['champion_24h']).to_csv('improvement_over_baseline.csv', index=False)

# ---------- 2. data availability map ----------
if have('gnss_clean_15min.csv'):
    d = pd.read_csv('gnss_clean_15min.csv', usecols=['Satellite_ID','Timestamp_UTC','data_valid'],
                    parse_dates=['Timestamp_UTC'])
    piv = d.pivot_table(index='Satellite_ID', columns=d['Timestamp_UTC'].dt.date,
                        values='data_valid', aggfunc='mean')
    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(piv.values, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index, fontsize=7)
    xt = np.linspace(0, piv.shape[1]-1, 12).astype(int)
    ax.set_xticks(xt); ax.set_xticklabels([str(piv.columns[i]) for i in xt], fontsize=7, rotation=45)
    ax.set_title('Data availability per satellite per day'); plt.colorbar(im, label='fraction valid')
    plt.tight_layout(); plt.savefig('figures/availability_map.png', dpi=100); plt.close()

# ---------- 3. normality of ensemble residuals at 24 h ----------
if have('ensemble_residuals.npz'):
    R = np.load('ensemble_residuals.npz')
    fig, axes = plt.subplots(4, 2, figsize=(10, 13))
    for row, t in enumerate(TARGETS):
        z = R[t][:, 95]; z = (z - z.mean())/z.std()
        W, _ = stats.shapiro(np.random.default_rng(0).choice(z, min(len(z), 5000), replace=False))
        a = axes[row, 0]
        a.hist(z, bins=45, density=True, alpha=0.65, color='tab:blue')
        xs = np.linspace(-4, 4, 200); a.plot(xs, stats.norm.pdf(xs), 'r-', lw=2, label='normal')
        a.set_title(f'{t} @24h residuals (Shapiro W={W:.3f})', fontsize=9); a.legend(fontsize=7)
        stats.probplot(z, dist='norm', plot=axes[row, 1])
        axes[row, 1].set_title(f'{t} @24h Q-Q plot', fontsize=9)
    plt.tight_layout(); plt.savefig('figures/normality_24h.png', dpi=95, bbox_inches='tight'); plt.close()

# ---------- 4. GP calibration ----------
if have('gp_calibration_report.csv'):
    c = pd.read_csv('gp_calibration_report.csv')
    x = np.arange(len(c)); fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x-0.2, c['coverage_before']*100, 0.4, label='before calibration', color='tab:red')
    ax.bar(x+0.2, c['coverage_after']*100, 0.4, label='after calibration', color='tab:green')
    ax.axhline(95, color='k', ls='--', lw=1, label='95% target')
    ax.set_xticks(x); ax.set_xticklabels(c['target'], fontsize=8); ax.set_ylabel('Coverage of 95% band (%)')
    ax.set_title('GP uncertainty calibration (test window)'); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='y')
    plt.tight_layout(); plt.savefig('figures/gp_calibration.png', dpi=100); plt.close()

# ---------- 5. autonomous-vehicle payoff ----------
if have('av_curves.npz'):
    a = np.load('av_curves.npz'); hrs = a['steps']*0.25; PDOP = 1.5
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(hrs, a['rmsA'], 'tab:red', lw=2, label='raw broadcast')
    axes[0].plot(hrs, a['rmsB'], 'tab:green', lw=2, label='with predicted corrections')
    axes[0].set_ylabel('Satellite-side range error RMS (m)'); axes[0].set_title('Range error')
    axes[1].plot(hrs, PDOP*a['rmsA'], 'tab:red', lw=2, label='raw broadcast')
    axes[1].plot(hrs, PDOP*a['rmsB'], 'tab:green', lw=2, label='with predicted corrections')
    for thr in (0.6, 0.8, 1.0): axes[1].axhline(thr, color='gray', ls=':', lw=0.8)
    axes[1].set_ylabel(f'Position error, PDOP={PDOP} (m)'); axes[1].set_title('Tunnel story: coasting on predictions')
    for ax in axes: ax.set_xlabel('Hours since last data / corrections'); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig('figures/av_payoff.png', dpi=100, bbox_inches='tight'); plt.close()

print("Figures written to figures/:", sorted(os.listdir('figures')))
