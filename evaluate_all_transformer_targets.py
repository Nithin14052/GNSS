"""Fit target-specific forecast fusion on validation only; report retrospective test scores."""
from evaluate_transformer_v2_fixed import ROOT, HINTS, HORIZONS, PatchTransformer
import argparse
import json
import numpy as np
import pandas as pd
import torch


def collect(df, models, scalers, split, target):
    FEATURES = [target] + HINTS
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
                elif start < pd.Timestamp('2020-11-27'): continue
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
            history = x[:,:,0].numpy().astype(float)*sd+mu
            chunks.append((sid,y,*p,persistence,np.broadcast_to(history.mean(axis=1,keepdims=True),y.shape),np.tile(history[:,-96:],(1,1))))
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


def evaluate(chunks, weights, split, target):
    unit = "ns" if target == "Clock_error_ns" else "m"
    rows = []
    for sid,y,a,b,p,mean,seasonal in chunks:
        for name,pred in [('V1',a),('V2',b),('Persistence',p),('Zero',np.zeros_like(y)),('Historical mean (7d)',mean),('Seasonal naive (24h)',seasonal),('Hybrid',a+(b-a)*weights)]:
            for h,n in HORIZONS.items():
                err = pred[:,:n]-y[:,:n]
                rows.append(dict(Satellite=sid,Model=name,Horizon=h,Windows=len(y),Points=err.size,SSE=np.square(err).sum(),SAE=np.abs(err).sum()))
    sat = pd.DataFrame(rows)
    overall = sat.groupby(['Model','Horizon'],as_index=False)[['Windows','Points','SSE','SAE']].sum()
    for table in (sat,overall):
        table[f'RMSE_{unit}'] = np.sqrt(table.SSE/table.Points)
        table[f'MAE_{unit}'] = table.SAE/table.Points
    print(f'\n===== {split.upper()} ({sum(len(c[1]) for c in chunks)} windows) =====')
    for metric in (f'RMSE_{unit}',f'MAE_{unit}'):
        print(metric)
        print(overall.pivot(index='Model',columns='Horizon',values=metric).reindex(columns=HORIZONS).round(4).to_string())
    sat.to_csv(ROOT/f'unified_{target}_{split}_satellites.csv',index=False)
    overall.to_csv(ROOT/f'unified_{target}_{split}_results.csv',index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=["Clock_error_ns","Radial_error_m","AlongTrack_error_m","CrossTrack_error_m"])
    target = parser.parse_args().target
    FEATURES = [target] + HINTS
    torch.set_num_threads(4)
    models = []
    for seq, filename in [(96,f'Transformer_{target}.pt'),(672,f'Transformer_V2_{target}.pt')]:
        model = PatchTransformer(seq)
        model.load_state_dict(torch.load(ROOT/filename,map_location='cpu',weights_only=True))
        models.append(model.eval())
    print('Both checkpoints loaded.',flush=True)
    with open(ROOT/f'scaler_{target}.json') as f: scalers = json.load(f)
    df = pd.read_csv(ROOT/'gnss_features.csv',usecols=['Satellite_ID','Timestamp_UTC','data_valid']+FEATURES,parse_dates=['Timestamp_UTC'])
    val = collect(df,models,scalers,'validation',target)
    print('\n===== VALIDATION FITTED WEIGHTS =====')
    weights = fit_weights(val)
    with open(ROOT/f'unified_{target}_weights.json','w') as f:
        json.dump({'target':target,'validation_start':'2020-11-13','validation_end_exclusive':'2020-11-26','v2_weights':weights.tolist()},f,indent=2)
    evaluate(val,weights,'validation',target)
    test = collect(df,models,scalers,'test',target)
    evaluate(test,weights,'test',target)
    print('Saved weights and CSV results. Test results are retrospective, not a fresh holdout.')

if __name__ == '__main__':
    main()
