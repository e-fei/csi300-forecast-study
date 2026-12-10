"""Independent raw-quote labels, ridge normal equations, model replay and ranking reconciliation."""
import argparse
import json
import re
import warnings
from pathlib import Path
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from development_panel import slice_bars
from fetch_model_history import C, ROOT, STOCK_ZIP, input_sources, sha
from run_tdx_intake import now, write_json


def reference_arrays(date,symbol):
    days = input_sources()[0]; names = np.unique(symbol)
    ix = pd.Index(days); dx = ix.get_indexer(date); sx=pd.Index(names).get_indexer(symbol)
    opens=np.full((len(days)+6,len(names)),np.nan); closes=opens.copy()
    with ZipFile(STOCK_ZIP) as z:
        paths={n.replace('\\','/').lower():n for n in z.namelist()}
        for i,s in enumerate(names):
            seq=slice_bars(z.read(paths[f'{s[:2]}/lday/{s}.day']),days)
            usable=[(d,b) for d,b in seq.items() if b.status()=='usable']
            rows=ix.get_indexer([d for d,_ in usable]); opens[rows,i]=[b.open/100 for _,b in usable]; closes[rows,i]=[b.close/100 for _,b in usable]
    assert (dx>=0).all() and (sx>=0).all()
    return np.array(days+['9999']*6),dx,closes[dx,sx],closes[dx+5,sx],opens[dx+1,sx],opens[dx+6,sx]


def ridge_normal_equations(x,y,xt):
    # No fitted scaler, sklearn solver, or BLAS matrix multiplication from the training path is reused.
    center, scale=x.mean(axis=0),x.std(axis=0); scale[scale==0]=1; z=(x-center)/scale; mu=y.mean()
    lhs=np.einsum('ij,ik->jk',z,z,optimize=False); lhs.flat[::len(center)+1]+=C['ridge_alpha_per_sample']*len(y)
    rhs=np.einsum('ij,i->j',z,y-mu,optimize=False); coef=solve(lhs,rhs,assume_a='pos')
    return np.einsum('ij,j->i',(xt-center)/scale,coef,optimize=False)+mu,coef


def check(pub,private,out):
    m=json.loads((pub/'manifest.json').read_bytes()); assert m['status']=='success'
    for root,k in [(ROOT,'source_sha256'),(pub,'public_sha256'),(private,'private_sha256')]:
        for name,v in m[k].items():
            if sha(root/name)!=v: raise ValueError('modified file: '+name)
    with np.load(private/'factor-panel.npz',allow_pickle=False) as f:
        X, date, symbol, fs = (f[k] for k in ('X','date','symbol','features'))
    days,dx,close,price,a,b=reference_arrays(date,symbol)
    truth={'price':price/close-1,'rank':b/a-1}; horizons={'price':5,'rank':6}
    prices=pd.read_csv(pub/'price-by-year.csv').set_index(['year','model']); ranks=pd.read_csv(pub/'rank-by-year.csv').set_index(['year','model'])
    folds=pd.read_csv(pub/'folds.csv').set_index(['year','head']); report=[]; importance=[]; events=[]
    fgroups=pd.read_csv(pub/'factor-dictionary.csv').set_index('factor')['group']
    watch=[]
    for year in C['validation_years']:
        valid=np.char.startswith(date,str(year)); before=f'{year}-01-01'; until=f'{year}-12-31'
        v=pd.read_csv(private/'issued'/f'{year}.csv.gz'); top=pd.read_csv(private/'top10'/f'{year}.csv.gz')
        assert np.array_equal(v.date,date[valid]) and np.array_equal(v.symbol,symbol[valid]); np.testing.assert_allclose(v.close,close[valid])
        forecasts={}; check_values={}
        for head in ['price','rank']:
            in_year=days[dx+horizons[head]]<=until; actual=truth[head][valid].copy(); actual[~in_year[valid]]=np.nan; check_values[head]=actual
            np.testing.assert_allclose(v[head+'_y'],actual,rtol=1e-10,atol=2e-12,equal_nan=True)
            expected=np.where(~in_year[valid],'outside_window',np.where(np.isfinite(actual),'scored','missing_quote'))
            if not np.array_equal(v[head+'_status'],expected): raise AssertionError('label status mismatch')
            subset=np.flatnonzero((days[dx+horizons[head]]<before) & (date<before) & np.isfinite(truth[head]))
            assert len(subset)==folds.loc[(year,head),'train']
            held=X[valid].astype(np.float64); refcoef=None
            ref,refcoef=ridge_normal_equations(X[subset].astype(np.float64),truth[head][subset],held)
            rr=json.loads((private/'models'/f'{year}-{head}-ridge.json').read_bytes())
            np.testing.assert_allclose(rr['coef'],refcoef,rtol=1e-8,atol=1e-11)
            ref=ref if head=='rank' else (1+ref)*v.close.to_numpy(); col=f'ridge__{"rank_score" if head=="rank" else "price_yuan"}'
            diff=np.abs(v[col]-ref).max(); np.testing.assert_allclose(v[col],ref,rtol=1e-10,atol=1e-10)
            report.append(dict(year=year,head=head,model='ridge',predictions=len(v),max_abs_output_diff=diff,
                               max_abs_coef_diff=np.max(np.abs(refcoef-rr['coef']))))
            if head=='rank': forecasts['ridge']=v[col].to_numpy() # archived stream is authoritative for tie breaks
            for model in ['lightgbm',*['without_'+g for g in C['groups']]]:
                tree=lgb.Booster(model_file=str(private/'models'/f'{year}-{head}-{model}.txt'))
                cols=tree.feature_name(); pred=tree.predict(held[:,pd.Index(fs).get_indexer(cols)],num_threads=C['threads'])
                pred_y=pred if head=='rank' else (1+pred)*v.close.to_numpy(); col=model+('__rank_score' if head=='rank' else '__price_yuan')
                np.testing.assert_allclose(v[col],pred_y,rtol=1e-10,atol=1e-10)
                if head=='rank': forecasts[model]=pred
                elif model=='lightgbm': forecasts['price_head']=pred
                report.append(dict(year=year,head=head,model=model,predictions=len(v),max_abs_output_diff=np.abs(v[col]-pred_y).max(),max_abs_coef_diff=None))
                if model=='lightgbm':
                    split=tree.feature_importance('split'); gain=tree.feature_importance('gain')
                    for group in C['groups']:
                        k=fgroups.loc[cols].eq(group).to_numpy(); importance.append(dict(year=year,head=head,group=group,splits=int(split[k].sum()),
                                                                       training_split_gain_pct=100*gain[k].sum()/gain.sum()))
            if year==C['validation_years'][0] and head=='price':
                # Reproduce host's math-library warnings and record unidentifying file/line only.
                from sklearn.preprocessing import StandardScaler
                from sklearn.linear_model import Ridge
                with warnings.catch_warnings(record=True) as ws:
                    warnings.simplefilter('always'); scaler=StandardScaler(); z=scaler.fit_transform(X[subset].astype(float))
                    rr=Ridge(alpha=C['ridge_alpha_per_sample']*len(z),solver='cholesky').fit(z,truth[head][subset]); rr.predict(scaler.transform(held))
                    watch=[{'category':w.category.__name__,'file':Path(w.filename).name,'line':w.lineno,'message':str(w.message)} for w in ws]
        forecasts['momentum20']=X[valid,list(fs).index('ret20')].astype(float)
        mask=np.isfinite(check_values['price']); real=price[valid][mask]; c=close[valid][mask]
        for model, row in prices.loc[year].iterrows():
            err=np.abs(v.loc[mask,model+'__price_yuan'].to_numpy()-real); np.testing.assert_allclose([err.mean(),(100*err/c).mean()],
                                  [row.mae_yuan,row.norm_mae_pct],rtol=1e-9); assert mask.sum()==row.scored
        by_day=v.groupby('date').indices; key=v.symbol.to_numpy(); act=check_values['rank']; checked=0
        for model,pred in forecasts.items():
            obs=top[top.model.eq(model)].groupby('date').symbol.agg(list); ics=[]
            for dat,idx in by_day.items():
                selected=idx[np.lexsort((key[idx],-pred[idx]))[:C['top_k']]]
                if obs[dat]!=key[selected].tolist(): raise ValueError(f'top10 discrepancy: {model} {dat}')
                scoring=idx[np.isfinite(act[idx])]; checked+=1
                if len(scoring)>=C['rank_min_names'] and np.unique(pred[scoring]).size>1:
                    ics.append(spearmanr(pred[scoring],act[scoring]).statistic)
            row=ranks.loc[(year,model)]; assert len(ics)==row.days_ic
            np.testing.assert_allclose(np.mean(ics),row.mean_rank_ic,rtol=0,atol=5e-9)
        events.append(dict(year=year,rows=len(v),top10_lists_checked=checked,price_scores=int(mask.sum()),rank_scores=int(np.isfinite(act).sum())))
    pd.DataFrame(report).to_csv(out/'model-replay.csv',index=False); pd.DataFrame(importance).to_csv(out/'split-gain.csv',index=False)
    pd.DataFrame(events).to_csv(out/'rechecked.csv',index=False); write_json(out/'ridge-warnings.json',{'replay':watch,'scope':'first ridge price fit; coefficients and predictions for all six fits independently checked'})
    return dict(checked_forecasts=sum(e['rows'] for e in events),checked_rank_lists=sum(e['top10_lists_checked'] for e in events),replayed_models=len(report),
                max_ridge_coef_diff=float(pd.DataFrame(report).max_abs_coef_diff.max()),warnings_in_sample=len(watch))


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('run_id'); ap.add_argument('--audit-id',required=True); args=ap.parse_args()
    if not all(re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}',x) for x in [args.run_id,args.audit_id]): ap.error('invalid run id')
    pub=ROOT/'evidence'/args.run_id; out=pub.with_name(args.audit_id); out.mkdir(exist_ok=False)
    m=dict(run_id=args.audit_id,parent=args.run_id,start=now(),device='CPU',source_sha256=sha(Path(__file__)),parent_manifest_sha256=sha(pub/'manifest.json'),
           command=f'python scripts/verify_development.py {args.run_id} --audit-id {args.audit_id}')
    try:
        with threadpool_limits(limits=C['threads']): m['result']=check(pub,ROOT/'private_runs'/args.run_id,out)
        m.update(status='success',exit=0); print(m['result'])
    except Exception as e: m.update(status='failed',exit=1,error=repr(e)); raise
    finally:
        m['end']=now(); m['outputs']={f.name:sha(f) for f in out.iterdir() if f.is_file()}; write_json(out/'verification.json',m)


if __name__=='__main__': main()
