"""Fit clock forecast fusion on validation only; report retrospective test scores."""
from evaluate_transformer_v2_fixed import ROOT, TARGET, FEATURES, HORIZONS, PatchTransformer
import json
import numpy as np
import pandas as pd
import torch


def collect(df, models, scalers, split):
    chunks = []
    with torch.inference_mode():
        for sid, g in df.groupby('Satellite_ID'):
            g = g.sort_values('Timestamp_UTC').reset_index(drop=True)
            ts = g.Timestamp_UTC
            raw = g[FEATURES].to_numpy(dtype=np.float32)
            mu, sd = scalers[sid]
            f = raw.copy(); f[:, 0] = (f[:, 0] - mu) / sd
            valid = g.data_valid.eq(1).to_numpy() & np.isfinite(f).all(axis=1)
            X, Y = [], []
            for i in range(671, len(g)-96, 12):
                start, end = ts.iloc[i+1], ts.iloc[i+96]
                if split == 'validation':
                    # Exclude first day to avoid V1 training labels crossing cutoff.
                    if not (pd.Timestamp('2020-11-13') <= start and end < pd.Timestamp('2020-11-26')): continue
                elif start < pd.Timestamp('2020-11-26'): continue
                w = slice(i-671, i+97)
                if not valid[w].all(): continue
                if not ts.iloc[w].diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all(): continue
                X.append(f[i-671:i+1]); Y.append(raw[i+1:i+97,0])
            print(f'{split}: {sid}: {len(X)} windows', flush=True)
            if not X: continue
            x = torch.from_numpy(np.stack(X))
            y = np.stack(Y).astype(float)
            p = [np.concatenate([m(b[:,-seq:,:]).numpy() for b in x.split(16)]).astype(float)*sd+mu for m,seq in zip(models,[96,672])]
            if not all(np.isfinite(a).all() for a in p): raise ValueError(f'Nonfinite prediction: {sid}')
            persistence = np.broadcast_to((x[:,-1,0].numpy().astype(float)*sd+mu)[:,None],y.shape)
            chunks.append((sid,y,*p,persistence))
    if not chunks: raise RuntimeError(f'No {split} windows')
    return chunks


def fit_weights(chunks):
    y,a,b = [np.concatenate([c[i] for c in chunks]) for i in (1,2,3)]
    # One bounded least-squares weight per fixed forecast band.
    weights = np.zeros(96)
    lo = 0
    for label, hi in HORIZONS.items():
        d = b[:,lo:hi]-a[:,lo:hi]
        denom = np.square(d).sum()
        alpha = np.clip(((y[:,lo:hi]-a[:,lo:hi])*d).sum()/denom,0,1) if denom > 0 else 0.5
        weights[lo:hi] = alpha
        print(f'Steps {lo+1}-{hi}: V1={1-alpha:.4f}, V2={alpha:.4f}')
        lo = hi
    return weights


def evaluate(chunks, weights, split):
    rows = []
    for sid,y,a,b,p in chunks:
        for name,pred in [('V1',a),('V2',b),('Persistence',p),('Hybrid',a+(b-a)*weights)]:
            for h,n in HORIZONS.items():
                err = pred[:,:n]-y[:,:n]
                rows.append(dict(Satellite=sid,Model=name,Horizon=h,Windows=len(y),Points=err.size,SSE=np.square(err).sum(),SAE=np.abs(err).sum()))
    sat = pd.DataFrame(rows)
    overall = sat.groupby(['Model','Horizon'],as_index=False)[['Windows','Points','SSE','SAE']].sum()
    for table in (sat,overall):
        table['RMSE_ns'] = np.sqrt(table.SSE/table.Points)
        table['MAE_ns'] = table.SAE/table.Points
    print(f'\n===== {split.upper()} ({sum(len(c[1]) for c in chunks)} windows) =====')
    for metric in ('RMSE_ns','MAE_ns'):
        print(metric)
        print(overall.pivot(index='Model',columns='Horizon',values=metric).reindex(columns=HORIZONS).round(4).to_string())
    sat.to_csv(ROOT/f'hybrid_{split}_satellites.csv',index=False)
    overall.to_csv(ROOT/f'hybrid_{split}_results.csv',index=False)


def main():
    torch.set_num_threads(4)
    models = []
    for seq, filename in [(96,'Transformer_Clock_error_ns.pt'),(672,'Transformer_V2_Clock_error_ns.pt')]:
        model = PatchTransformer(seq)
        model.load_state_dict(torch.load(ROOT/filename,map_location='cpu',weights_only=True))
        models.append(model.eval())
    print('Both checkpoints loaded.',flush=True)
    with open(ROOT/f'scaler_{TARGET}.json') as f: scalers = json.load(f)
    df = pd.read_csv(ROOT/'gnss_features.csv',usecols=['Satellite_ID','Timestamp_UTC','data_valid']+FEATURES,parse_dates=['Timestamp_UTC'])
    val = collect(df,models,scalers,'validation')
    print('\n===== VALIDATION FITTED WEIGHTS =====')
    weights = fit_weights(val)
    with open(ROOT/'hybrid_clock_weights.json','w') as f:
        json.dump({'target':TARGET,'validation_start':'2020-11-13','validation_end_exclusive':'2020-11-26','v2_weights':weights.tolist()},f,indent=2)
    evaluate(val,weights,'validation')
    test = collect(df,models,scalers,'test')
    evaluate(test,weights,'test')
    print('Saved weights and CSV results. Test results are retrospective, not a fresh holdout.')

if __name__ == '__main__':
    main()
