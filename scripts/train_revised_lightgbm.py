"""Same factors and tree. Fit three alternative labels on identical, strictly historical rows."""
import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from account_common import AC, ROOT, recorded
from build_lightgbm_labels import checked, save, sealed
from development_eval import daily_rank
from development_panel import FEATURES
from fetch_lightgbm_actions import CONFIG, V
from fetch_model_history import C
from run_tdx_intake import now,write_json

HEADS=('raw_matched','gross','relative')
SOURCES=[CONFIG,'configs/development-model-v1.json','configs/development-env-v1.txt','scripts/train_revised_lightgbm.py',
         'scripts/build_lightgbm_labels.py','scripts/fetch_lightgbm_actions.py','scripts/development_eval.py','scripts/development_panel.py',
         'scripts/fetch_model_history.py','scripts/fetch_tdx_intake.py','scripts/run_tdx_intake.py']


def fit_targets(f,year):
    cutoff=f'{year}-01-01'; mask=f.date.lt(cutoff)&f.exit.lt(cutoff)&f.status.eq('ok')&f.gross.notna()
    fit=f.loc[mask,['date','raw','gross']].copy();g=fit.groupby('date').gross
    fit['relative']=(g.rank(method='average')-.5)/g.transform('size')-.5
    if fit.isna().any().any() or not np.isfinite(fit[['raw','gross','relative']].to_numpy()).all():raise ValueError('unusable training target')
    return mask,fit.rename(columns={'raw':'raw_matched'})


def score(exam,head,year):
    # Sort every issued name first. Only after ranks are fixed do we look up an answer.
    x=exam[['date','symbol',head]].rename(columns={head:'score'}).sort_values(['date','score','symbol'],ascending=[True,False,True])
    x['position']=x.groupby('date').cumcount()+1; x['actual']=exam['actual'];ok=x.actual.notna(); s=x.loc[ok];g=x.groupby('date');top=x[x.position<=V['top']].groupby('date')
    daily=g.size().to_frame('issued');daily['scored']=g.actual.count();daily['rank_ic']=daily_rank(s,10);daily['top_scored']=top.actual.count()
    daily['pool_pct']=g.actual.mean()*100;daily['top_pct']=top.actual.mean()*100;daily['spread_pp']=daily.top_pct-daily.pool_pct
    boundary=x[x.position.isin([10,11])].pivot(index='date',columns='position',values='score');daily['tied']=boundary[10].eq(boundary[11]);daily['distinct']=g.score.nunique()
    return daily.reset_index().assign(year=year,model=head),dict(year=year,model=head,issued=len(x),scored=int(ok.sum()),days=len(daily),
        ic_days=daily.rank_ic.count(),mean_rank_ic=daily.rank_ic.mean(),top_minus_pool_pp=daily.spread_pp.mean(),boundary_ties=int(daily.tied.sum()))


def run(rid,labels):
    with recorded(rid,SOURCES,V['scope']) as (out,local,m,log):
        pm,m['original_model_manifest']=sealed(V['model_parent']); raw=ROOT/'private_runs'/V['model_parent'];lm,m['label_manifest']=sealed(labels)
        sm,m['signals_manifest']=sealed(AC['parent']);sched=pd.read_csv(checked(ROOT/'evidence'/AC['parent']/'schedule.csv',sm['public_outputs']['schedule.csv']))
        m.update(labels=labels,seed=V['seed'],device='CPU',tree_rounds=C['rounds'],threads=C['threads'],versions={'lightgbm':lgb.__version__,'numpy':np.__version__,'pandas':pd.__version__})
        write_json(out/'manifest.json',m)
        f=pd.read_csv(checked(ROOT/'private_runs'/labels/'labels.csv.gz',lm['private_files']['labels.csv.gz']),dtype={'exit':str,'entry':str})
        with np.load(checked(raw/'factor-panel.npz',pm['private_sha256']['factor-panel.npz']),allow_pickle=False) as z:
            if not np.array_equal(f.date,z['date']) or not np.array_equal(f.symbol,z['symbol']) or list(z['features'])!=FEATURES:raise ValueError('feature-key mismatch')
            X=z['X'];assert np.isfinite(X).all()
        params=dict(C['tree_params'],seed=V['seed'],num_threads=C['threads'],objective='regression',metric='l2',device_type='cpu')
        curve=[];fits=[];metrics=[];daily=[];importance=[]
        for year in V['years']:
            mask,train=fit_targets(f,year);test=f.date.str.startswith(str(year));joined=f.loc[test].reset_index(drop=True); ar=X[test]
            exam=joined[['date','symbol','close']].copy(); oldkey=f'issued/{year}.csv.gz';old=pd.read_csv(checked(raw/oldkey,pm['private_sha256'][oldkey]))
            if not exam[['date','symbol']].equals(old[['date','symbol']]):raise ValueError('legacy target keys')
            np.testing.assert_allclose(old.close,exam.close,rtol=0,atol=1e-10)
            np.testing.assert_allclose(old.rank_y,joined.raw.where(joined.exit.le(f'{year}-12-31')),rtol=2e-10,atol=2e-12,equal_nan=True)
            exam['legacy']=old.lightgbm__rank_score
            for head in HEADS:
                t=time.monotonic();start=now(); hist={};dataset=lgb.Dataset(X[mask],label=train[head],feature_name=FEATURES)
                tree=lgb.train(params,dataset,num_boost_round=C['rounds'],valid_sets=[dataset],valid_names=['in_sample'],callbacks=[lgb.record_evaluation(hist)])
                filename=local/f'{year}-{head}.txt';tree.save_model(str(filename)); pred=tree.predict(ar,num_threads=C['threads'])
                np.testing.assert_array_equal(pred,lgb.Booster(model_file=str(filename)).predict(ar,num_threads=C['threads']));exam[head]=pred
                fits.append(dict(year=year,head=head,start=start,end=now(),seconds=round(time.monotonic()-t,4),train=len(train),train_dates=train.date.nunique(),
                                 first_signal=train.date.min(),last_signal=train.date.max(),latest_training_answer=f.loc[mask,'exit'].max(),first_eval=exam.date.min(),issued=len(exam)))
                curve.extend(dict(year=year,model=head,round=i,training_mse=v) for i,v in enumerate(hist['in_sample']['l2'],1))
                importance.extend(dict(year=year,model=head,feature=k,gain=v) for k,v in zip(FEATURES,tree.feature_importance('gain')))
                log(f'{year} {head}: {len(train):,} fit rows, {len(exam):,} predictions; saved-tree replay equal')
            save(exam,local/f'scores-{year}.csv.gz'); sch=sched[sched.year.eq(year)].set_index('signal_date').next_open_date
            weekly=exam[exam.date.isin(sch.index)].copy();weekly['next_open']=weekly.date.map(sch)
            save(weekly[['date','next_open','symbol','close',*V['selection_heads']]],local/f'orders-input-{year}.csv.gz')
            exam['actual']=joined.gross.where(joined.exit.le(f'{year}-12-31'))
            for head in ('legacy',*HEADS):
                d,r=score(exam,head,year);daily.append(d);metrics.append(r)
        for name,table in [('fits',pd.DataFrame(fits)),('rank-by-year',pd.DataFrame(metrics)),('rank-daily',pd.concat(daily)),('train-curves',pd.DataFrame(curve)),('feature-gain',pd.DataFrame(importance))]:save(table,out/(name+'.csv'))
        m['refits']=len(fits);m['methods_with_legacy']=1+len(HEADS);log('No fit on validation outcomes and no change to RMB price forecasts.')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--labels',required=True);a.add_argument('--run-id',required=True);args=a.parse_args()
    with threadpool_limits(limits=C['threads']):run(args.run_id,args.labels)
