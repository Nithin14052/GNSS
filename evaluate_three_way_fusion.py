"""Exploratory three-way convex fusion, fitted only on validation forecasts."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from evaluate_all_transformer_targets import collect, fit_weights, ROOT, HINTS, HORIZONS, PatchTransformer

TARGETS = ['Clock_error_ns','Radial_error_m','AlongTrack_error_m','CrossTrack_error_m']

def simplex_fit(y, x):
    # Exact constrained least squares: check vertices, edges and interior.
    candidates = list(np.eye(3))
    for i,j in [(0,1),(0,2),(1,2)]:
        d = x[:,j]-x[:,i]
        den = d@d
        t = np.clip(d@(y-x[:,i])/den,0,1) if den > 0 else 0.
        w = np.zeros(3); w[i]=1-t; w[j]=t
        candidates.append(w)
    d = x[:,1:]-x[:,[0]]
    t = np.linalg.lstsq(d,y-x[:,0],rcond=None)[0]
    w = np.r_[1-t.sum(),t]
    if np.all(w >= -1e-10):
        w = np.maximum(w,0); candidates.append(w/w.sum())
    return min(candidates,key=lambda w: np.square(x@w-y).sum())

def fit_three(chunks):
    y,a,b,p = [np.concatenate([c[i] for c in chunks]) for i in (1,2,3,4)]
    weights = np.zeros((96,3)); lo=0
    for label,hi in HORIZONS.items():
        x = np.column_stack([v[:,lo:hi].ravel() for v in (a,b,p)])
        w = simplex_fit(y[:,lo:hi].ravel(),x)
        weights[lo:hi] = w
        print(f'Steps {lo+1}-{hi}: V1={w[0]:.4f}, V2={w[1]:.4f}, Persistence={w[2]:.4f}')
        lo=hi
    return weights

def evaluate(chunks, two, three, split, target):
    unit = 'ns' if target == 'Clock_error_ns' else 'm'
    rows=[]
    for sid,y,a,b,p,mean,seasonal in chunks:
        predictions = {'V1':a,'V2':b,'Persistence':p,'Zero':np.zeros_like(y),
                       'Historical mean (7d)':mean,'Seasonal naive (24h)':seasonal,
                       'Hybrid':a+(b-a)*two,
                       'Three-way':a*three[:,0]+b*three[:,1]+p*three[:,2]}
        for name,pred in predictions.items():
            for h,n in HORIZONS.items():
                err=pred[:,:n]-y[:,:n]
                rows.append(dict(Satellite=sid,Model=name,Horizon=h,Windows=len(y),Points=err.size,SSE=np.square(err).sum(),SAE=np.abs(err).sum()))
    sat=pd.DataFrame(rows)
    overall=sat.groupby(['Model','Horizon'],as_index=False)[['Windows','Points','SSE','SAE']].sum()
    for table in (sat,overall):
        table[f'RMSE_{unit}']=np.sqrt(table.SSE/table.Points)
        table[f'MAE_{unit}']=table.SAE/table.Points
    print(f'\n===== {split.upper()} ({sum(len(c[1]) for c in chunks)} windows) =====')
    for metric in (f'RMSE_{unit}',f'MAE_{unit}'):
        print(metric)
        print(overall.pivot(index='Model',columns='Horizon',values=metric).reindex(columns=HORIZONS).round(4).to_string())
    sat.to_csv(ROOT/f'three_way_{target}_{split}_satellites.csv',index=False)
    overall.to_csv(ROOT/f'three_way_{target}_{split}_results.csv',index=False)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('target',choices=TARGETS)
    target=parser.parse_args().target
    torch.set_num_threads(4)
    models=[]
    for seq,filename in [(96,f'Transformer_{target}.pt'),(672,f'Transformer_V2_{target}.pt')]:
        model=PatchTransformer(seq)
        model.load_state_dict(torch.load(ROOT/filename,map_location='cpu',weights_only=True))
        models.append(model.eval())
    print('Both checkpoints loaded.',flush=True)
    with open(ROOT/f'scaler_{target}.json') as f: scalers=json.load(f)
    df=pd.read_csv(ROOT/'gnss_features.csv',usecols=['Satellite_ID','Timestamp_UTC','data_valid',target]+HINTS,parse_dates=['Timestamp_UTC'])
    val=collect(df,models,scalers,'validation',target)
    print('\n===== TWO-WAY VALIDATION WEIGHTS ====='); two=fit_weights(val)
    print('\n===== THREE-WAY VALIDATION WEIGHTS ====='); three=fit_three(val)
    assert np.all(three>=0) and np.allclose(three.sum(axis=1),1)
    with open(ROOT/f'three_way_{target}_weights.json','w') as f:
        json.dump({'target':target,'validation_start':'2020-11-13','validation_end_exclusive':'2020-11-26','test_start':'2020-11-27','model_order':['V1','V2','Persistence'],'weights':three.tolist(),'two_way_v2_weights':two.tolist()},f,indent=2)
    evaluate(val,two,three,'validation',target)
    test=collect(df,models,scalers,'test',target)
    evaluate(test,two,three,'test',target)
    print('Saved separate three-way weights and CSVs. Retrospective test, not a fresh holdout.')

if __name__=='__main__': main()
