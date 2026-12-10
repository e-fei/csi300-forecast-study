"""Fit the preregistered two-head baseline, preserve fitted models, all issues and factor ablations."""
import argparse
import difflib
import json
import platform
import re
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from development_eval import prepare_exam, score_year, training_rows
from development_panel import FACTORS, FEATURES, build_panel
from fetch_model_history import C, LOCK, PROBE_SHA, ROOT, sha
from run_tdx_intake import now, write_json


SOURCES = ('configs/development-model-v1.json','configs/development-input-lock-v1.json','configs/tdx-intake-v1.json',
           'configs/development-env-v1.txt','scripts/development_panel.py','scripts/development_eval.py',
           'scripts/train_development.py','scripts/fetch_model_history.py','scripts/tdx_daily.py','scripts/fetch_tdx_intake.py',
           'scripts/run_tdx_intake.py','scripts/plot_tdx_intake.py','tests/test_development_model.py')
MODELS = ['ridge','lightgbm',*['without_'+g for g in C['groups']]]
PRICE_MODELS = ['unchanged',*MODELS]; RANK_MODELS = ['momentum20',*MODELS,'price_head']


def save(frame,path):
    compression={'method':'gzip','compresslevel':2,'mtime':0} if path.suffix=='.gz' else None
    frame.to_csv(path,index=False,float_format='%.12g',compression=compression)


def fit_one(name, head, train, test, year, private):
    group = name.removeprefix('without_') if name.startswith('without_') else ''
    cols = [f for f,g,_ in FACTORS if g!=group]
    x = train[cols].to_numpy(dtype=np.float64 if name=='ridge' else np.float32); y=train[head+'_y'].to_numpy()
    xt = test[cols].to_numpy(dtype=x.dtype); base = private/'models'/f'{year}-{head}-{name}'
    start=now(); t=time.monotonic(); curve=[]
    if name=='ridge':
        scaler = StandardScaler(); x=scaler.fit_transform(x); xt=scaler.transform(xt)
        alpha=C['ridge_alpha_per_sample']*len(y); reg=Ridge(alpha=alpha,solver='cholesky').fit(x,y)
        pred=reg.predict(xt)
        write_json(base.with_suffix('.json'),dict(features=cols,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                   coef=reg.coef_.tolist(),intercept=float(reg.intercept_),alpha=alpha))
    else:
        params=dict(C['tree_params'],seed=C['seed'],num_threads=C['threads'],objective='regression',metric='l2',device_type='cpu')
        ds=lgb.Dataset(x,label=y,feature_name=cols); result={}
        reg=lgb.train(params,ds,num_boost_round=C['rounds'],valid_sets=[ds],valid_names=['train'],
                      callbacks=[lgb.record_evaluation(result)])
        pred=reg.predict(xt,num_threads=C['threads']); reg.save_model(str(base.with_suffix('.txt')))
        curve=[dict(year=year,head=head,model=name,iteration=i,train_mse=v) for i,v in enumerate(result['train']['l2'],1)]
    return pred,dict(year=year,head=head,model=name,n_train=len(y),n_issued=len(test),n_features=len(cols),
                     start=start,end=now(),seconds=round(time.monotonic()-t,3)),curve


def run(out,private,log):
    start=time.monotonic(); panel,cov=build_panel(out,private); log(f'{len(panel):,} eligible training/validation rows, {len(FEATURES)} factors; panel ready in {time.monotonic()-start:.1f}s')
    metrics={k:[] for k in ('price-by-year','rank-by-year','rank-daily','rank-quintiles','price-daily','ablations','folds','fits','train-curves')}
    (private/'models').mkdir(); (private/'issued').mkdir(); (private/'top10').mkdir()
    for year in C['validation_years']:
        test=panel.loc[panel.date.str.startswith(str(year))].copy().reset_index(drop=True); exam=prepare_exam(test,year)
        exam['unchanged__price_yuan']=test.close; exam['momentum20__rank_score']=test.ret20.astype(float)
        log(f'{year}: predicting {len(test):,} eligible rows on {test.date.nunique()} exchange sessions')
        for head in ('price','rank'):
            mask=training_rows(panel,year,head); train=panel.loc[mask]; prior=panel.date.lt(f'{year}-01-01')
            dates=panel[head+'_date'].fillna('9999'); prior_inside=prior & dates.lt(f'{year}-01-01')
            metrics['folds'].append(dict(year=year,head=head,first_train_signal=train.date.min(),last_train_signal=train.date.max(),
                  last_train_answer=train[head+'_date'].max(),first_exam_signal=test.date.min(),last_exam_signal=test.date.max(),
                  train=len(train),train_excluded_cross_boundary=int((prior & ~prior_inside).sum()),
                  train_excluded_no_quote=int((prior_inside & panel[head+'_y'].isna()).sum()),issued=len(exam)))
            assert train[head+'_date'].max() < exam.date.min()
            for name in MODELS:
                pred,fit,curve=fit_one(name,head,train,test,year,private); metrics['fits'].append(fit); metrics['train-curves'].extend(curve)
                if head=='price':
                    exam[name+'__price_yuan']=test.close*(1+pred)
                    if name=='lightgbm': exam['price_head__rank_score']=pred
                else: exam[name+'__rank_score']=pred
                log(f'{year} {head} {name}: fitted {len(train):,} samples, {fit["n_features"]} features in {fit["seconds"]:.2f}s')
        p,r,d,q,top,pdly=score_year(exam,PRICE_MODELS,RANK_MODELS,year)
        save(exam,private/'issued'/f'{year}.csv.gz'); save(top,private/'top10'/f'{year}.csv.gz')
        for name,frame in [('price-by-year',p),('rank-by-year',r),('rank-daily',d),('rank-quintiles',q),('price-daily',pdly)]:
            metrics[name].extend(frame.to_dict('records'))
        mainp=p.set_index('model'); mainr=r.set_index('model')
        for g in C['groups']:
            name='without_'+g
            metrics['ablations'].append(dict(year=year,removed=g,price_mae_delta_yuan=mainp.loc[name,'mae_yuan']-mainp.loc['lightgbm','mae_yuan'],
                norm_mae_delta_pp=mainp.loc[name,'norm_mae_pct']-mainp.loc['lightgbm','norm_mae_pct'],
                rank_ic_delta=mainr.loc[name,'mean_rank_ic']-mainr.loc['lightgbm','mean_rank_ic']))
        if year==C['showcase_year']:
            sel=exam.loc[exam.symbol.eq(C['showcase_symbol']),['date','symbol','close','price_date','price_status','future_close','unchanged__price_yuan','ridge__price_yuan','lightgbm__price_yuan']]
            save(sel,private/'showcase.csv')
        log(f'{year}: all forecasts, eight daily selection lists and both sets of scores saved')
    for key,rows in metrics.items(): save(pd.DataFrame(rows),out/(key+('.csv.gz' if key.endswith('-daily') else '.csv')))
    log('Three development folds complete. No formal interval evaluated.')
    return dict(panel_rows=len(panel),member_days=int(cov.member_days.sum()),validation_issued=sum(row['issued'] for row in metrics['price-by-year'] if row['model']=='unchanged'),
                fitted_models=len(metrics['fits']),training_curve_rows=len(metrics['train-curves']),n_factors=len(FEATURES))


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--run-id', required=True); rid=ap.parse_args().run_id
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',rid): ap.error('invalid run id')
    pub=ROOT/'evidence'/rid; private=ROOT/'private_runs'/rid
    if pub.exists() or private.exists(): ap.error('used run id')
    files={f:sha(ROOT/f) for f in SOURCES}; lock=json.loads(LOCK.read_bytes()); pub.mkdir(parents=True); private.mkdir(parents=True)
    patch=''.join(line for f in SOURCES for line in difflib.unified_diff([], (ROOT/f).read_text().splitlines(keepends=True),fromfile='/dev/null',tofile='b/'+f))
    (private/'source.patch').write_text(patch,encoding='utf8')
    m=dict(run_id=rid,start=now(),status='running',device='CPU',seed=C['seed'],threads=C['threads'],source_sha256=files,
           code_snapshot_sha256=sha(private/'source.patch'),input_lock_sha256=sha(LOCK),zip_sha256=lock['zip_sha256'],quote_probe_sha256=PROBE_SHA,
           python=sys.version.split()[0],platform=[platform.system(),platform.release(),platform.machine()],packages={k:version(k) for k in ('lightgbm','numpy','pandas','scipy','scikit-learn','threadpoolctl')},
           command=f'env DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs .venv/bin/python scripts/train_development.py --run-id {rid}',
           train_start=C['first_signal'],last_date=C['last_date'],years=C['validation_years'],scope='development only; raw quotes, no account, dividends or costs')
    write_json(pub/'manifest.json',m)
    with (pub/'run.log').open('w',encoding='utf8') as stream:
        def log(msg):
            line=now()+' '+msg; print(line,file=stream,flush=True); print(line,flush=True)
        try:
            with threadpool_limits(limits=C['threads']): m['summary']=run(pub,private,log)
            m.update(status='success',exit=0)
        except Exception as err:
            log(traceback.format_exc()); m.update(status='failed',exit=1,error=f'{type(err).__name__}: {err}'); raise
        finally:
            stream.flush(); m['end']=now(); m['public_sha256']={p.name:sha(p) for p in sorted(pub.iterdir()) if p.name!='manifest.json'}
            m['private_sha256']={str(p.relative_to(private)):sha(p) for p in sorted(private.rglob('*')) if p.is_file()}
            write_json(pub/'manifest.json',m)


if __name__=='__main__': main()
