"""Fit the registered price controls and repaired stock ranker. No test predictions or scoring."""
import argparse
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from account_common import AC, RAW, ROOT, recorded, sha, write_json
from build_lightgbm_labels import checked, corporate_events, one_symbol, save, sealed
from development_panel import FEATURES, aligned, labels, market_features, monthly_members, slice_bars, stock_features
from fetch_cutoff_actions import CACHE, CUTOFF, GAP, inputs
from fetch_model_history import BASE, C, LOCK, STOCK_ZIP, canonical_name, input_sources, prev_month
from historical_gap_quotes import NAMES, prices
from stage_formal_inputs import STORE, month_snapshots

CONFIG='configs/cutoff-fit-v1.json'; CFG=json.loads((ROOT/CONFIG).read_bytes())
CODE=[CONFIG,'configs/development-model-v1.json','configs/development-input-lock-v1.json','configs/tdx-intake-v1.json',
      'configs/development-env-v1.txt','scripts/train_cutoff_candidates.py','scripts/fetch_cutoff_actions.py','scripts/fetch_account_data.py',
      'scripts/stage_formal_inputs.py','scripts/fetch_model_history.py','scripts/development_panel.py','scripts/tdx_daily.py',
      'scripts/build_lightgbm_labels.py','scripts/historical_gap_quotes.py','scripts/fetch_tdx_intake.py','scripts/run_tdx_intake.py',
      'tests/test_cutoff_candidates.py']


def calendars():
    old,snaps,missing,lock=input_sources(); inv=json.loads(checked(STORE/'inventory.json',CFG['bridge_inventory']).read_bytes())['files']
    if missing or lock!=json.loads(LOCK.read_bytes()): raise ValueError('original calendar/stock pool changed')
    def read(name): return json.loads(checked(ROOT/inv[name]['file'],inv[name]['sha256']).read_bytes())
    bridge=[r['day'] for r in read('calendar-bridge.json')['rows']]; days=old+bridge
    if (old[-1],bridge[0],days[-1])!=('2024-12-31','2025-01-02',CUTOFF) or days!=sorted(set(days)): raise ValueError('training calendar boundary')
    latest=prev_month(CUTOFF)
    for name in ('pool-2024.json','pool-2025.json'):
        rows=[r for r in read(name)['rows'] if r['day'][:7]<=latest]
        for month,(stamp,members) in month_snapshots({'rows':rows}).items():
            if month in snaps or stamp not in days: raise ValueError('overlapping/non-session monthly input')
            snaps[month]=(stamp,sorted(canonical_name(v) for v in members))
    active,_=monthly_members(days,snaps)
    bench=read('h00300-bridge.json')['data']; benchmap={r['tradeDate']:float(r['close']) for r in bench if r['indexCode']=='H00300'}
    history={};hist,hh=sealed(CFG['history_run']);market_run='account-data-20261128-c';mm,mh=sealed(market_run)
    if hh!=CFG['history_manifest'] or hist['market_manifest']!=mh: raise ValueError('risk benchmark source mismatch')
    all_files=json.loads(checked(ROOT/'evidence'/market_run/'sources.json',mm['public_files']['sources.json']).read_bytes())
    for y in range(2017,2025):
        f=f'idx-H00300-{y}.json';doc=json.loads(checked(RAW/f,all_files[f]['sha256']).read_bytes());history.update({r['tradeDate']:float(r['close']) for r in doc['data'] if r['indexCode']=='H00300'})
    levels=pd.Series([(history if d<=old[-1] else benchmap)[d.replace('-','')] for d in days],index=days)
    if not np.isfinite(levels).all() or levels.le(0).any(): raise ValueError('invalid benchmark levels')
    typical=float(levels.pct_change(fill_method=None).rolling(20).std(ddof=0).loc['2018-01-01':CUTOFF].median())
    return old,days,active,typical


def historical_targets():
    hm,hhash=sealed(CFG['history_run']);lm,lhash=sealed(CFG['labels_run']);pm,phash=sealed(CFG['panel_run'])
    if (hhash,hm['labels_manifest'],phash,lm['model_manifest'])!=(CFG['history_manifest'],lhash,CFG['panel_manifest'],phash): raise ValueError('training parent mismatch')
    def load(run,meta,file,cols):
        return pd.read_csv(checked(ROOT/'private_runs'/run/file,meta['private_files'][file]),usecols=cols,float_precision='round_trip')
    cols=['date','symbol','exit','gross','status'];original=load(CFG['labels_run'],lm,'labels.csv.gz',cols).set_index(['date','symbol'],verify_integrity=True)
    patch=load(CFG['history_run'],hm,'label-patch.csv.gz',cols).set_index(['date','symbol'],verify_integrity=True)
    keep=original.index.get_level_values('symbol').isin(NAMES)
    if not original.index[keep].equals(patch.index) or not original.loc[keep,'exit'].equals(patch.exit): raise ValueError('incorrect historical correction keys')
    original.loc[keep,['gross','status']]=patch[['gross','status']]
    if not original.gross.notna().equals(original.status.eq('ok')): raise ValueError('inconsistent historical outcomes')
    events=load(CFG['labels_run'],lm,'entitlements.csv.gz',['symbol','record','ex','cash','stock','validated'])
    path=checked(ROOT/'private_runs'/CFG['panel_run']/'factor-panel.npz',pm['private_sha256']['factor-panel.npz'])
    return original.reset_index(),events,path


def secondary(tail,names,gap_rows):
    symbols={s[2:]+'.'+s[:2].upper():s for s in names};parts=[];cols=['open','close','prev_close']
    path=checked(RAW/'daily-source.csv',AC['hf_sha256'])
    for g in pd.read_csv(path,usecols=['code','date',*cols],chunksize=240000):
        take=g.date.between(tail[0],CUTOFF)&g.code.isin(symbols);parts.append(g.loc[take].copy())
    frame=pd.concat(parts,ignore_index=True);frame['symbol']=frame.code.map(symbols)
    if frame.duplicated(['date','symbol']).any(): raise ValueError('duplicated independent quote')
    by={s:g.set_index('date')[cols].reindex(tail).to_numpy() for s,g in frame.groupby('symbol')}
    extra={r.split(',',1)[0]:[v/100 if v is not None else np.nan for v in prices(r)] for r in gap_rows}
    if GAP in by: raise ValueError('overlapping replacement for gap name')
    by[GAP]=pd.DataFrame.from_dict(extra,orient='index',columns=cols).reindex(tail).to_numpy();return by


def build(m,log):
    old,days,active,typical=calendars();m['risk_median_20d']=typical;m['risk_calibration_asof']=CUTOFF
    old_labels,events,panelpath=historical_targets();source,gap_rows=inputs();checked(CACHE/'inventory.json',CFG['actions_inventory'])
    first_new=old[-CFG['rank_exit']];tail=days[len(old)-22:];ix=pd.Index(tail);names=sorted(set().union(*active.values()))
    recent=set().union(*(v for k,v in active.items() if k>=first_new[:7]));other=secondary(tail,recent,gap_rows)
    if set(NAMES)&recent!={GAP}: raise ValueError('review coverage of previously missing names')
    notices=corporate_events([(CACHE,source)],recent)
    for r in events[events.record.ge(tail[0])].fillna({'ex':''}).itertuples(): notices[r.symbol].append((r.record,r.ex,r.cash,r.stock,r.validated))
    chunks=[];ranks=[];lookup=np.asarray([d[:7] for d in days]); rank_dates=np.array(tail+['9999']*6)
    with ZipFile(checked(STOCK_ZIP,BASE['archive_sha256'])) as z:
        paths={v.replace('\\','/').lower():v for v in z.namelist()}
        def bars(s): return aligned(slice_bars(z.read(paths[f'{s[:2]}/lday/{s}.day']),days),days)
        market=market_features(bars(BASE['price_index']).close)
        for s in names:
            q=bars(s);x=stock_features(q,market);member=np.isin(lookup,[k for k,v in active.items() if s in v]);ok=member & q.close.rolling(21).count().eq(21) & ~market.isna().any(axis=1)
            if x[ok].isna().any().any(): raise ValueError('eligible features missing '+s)
            price=labels(q)[['price_date','price_y']];chunks.append(x[ok].astype('float32').join(price.loc[ok]).assign(symbol=s))
            idx=q.index[ok & (q.index>=first_new)]
            if len(idx):
                qt=q.loc[tail];_,gross,status,_=one_symbol(tail,qt.open.to_numpy(),qt.close.to_numpy(),other.get(s,np.full((len(ix),3),np.nan)),notices.get(s,[]));j=ix.get_indexer(idx)
                ranks.append(pd.DataFrame({'date':idx,'symbol':s,'exit':rank_dates[j+6],'gross':gross[j],'status':status[j]}))
    frame=pd.concat(chunks).rename_axis('date').reset_index().sort_values(['date','symbol'],ignore_index=True)
    legacy=frame[frame.date.le(old[-1])]; key=['date','symbol']
    if not legacy[key].equals(old_labels[key]): raise ValueError('historical universe drift')
    with np.load(panelpath,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['features'],FEATURES);np.testing.assert_array_equal(z['date'],legacy.date);np.testing.assert_array_equal(z['symbol'],legacy.symbol)
        np.testing.assert_array_equal(legacy[FEATURES].to_numpy(),z['X'])
    if not old_labels.loc[old_labels.date.ge(first_new),'status'].eq('end_outside_archive').all(): raise ValueError('would replace a known historical outcome')
    new=pd.concat(ranks,ignore_index=True);answers=pd.concat([old_labels[old_labels.date.lt(first_new)],new],ignore_index=True)
    f=frame.merge(answers,on=key,how='outer',validate='one_to_one',indicator=True)
    if not f._merge.eq('both').all() or not f.gross.notna().equals(f.status.eq('ok')): raise ValueError('unmatched training rows')
    m.update(historical_rows_exact=len(legacy),panel_rows=len(f),first_new_rank_signal=first_new,previous_year_end_answers_recovered=int(new.loc[new.date.le(old[-1]),'gross'].notna().sum()),
             bridge_rank_status={k:int(v) for k,v in new.status.value_counts().items()})
    log(f'{len(legacy):,} historical feature rows identical to archive; {len(f):,} eligible rows through cutoff, no later features.');return f,days


def mature(f,days,horizon,target,endpoint,*,cutoff=CUTOFF):
    dates=pd.Index(days);s=dates.get_indexer(f.date);inside=s+horizon<len(days)
    if min(s)<0 or days[-1]!=cutoff: raise ValueError('off-calendar or wrong cutoff')
    end=f[endpoint].fillna('9999').astype(str).to_numpy();expected=np.array(days+['9999']*horizon)[s+horizon]
    if not np.array_equal(expected,end) or f.loc[~inside,target].notna().any(): raise ValueError('misaligned or premature label')
    return pd.Series(inside,index=f.index) & f[target].notna()


def fit(f,days,local):
    import lightgbm as lgb
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    price=mature(f,days,CFG['price_horizon'],'price_y','price_date');rank=mature(f,days,CFG['rank_exit'],'gross','exit')
    if not rank.equals(f.status.eq('ok')): raise ValueError('unverified training label')
    rows=[];params=dict(C['tree_params'],seed=C['seed'],num_threads=C['threads'],device_type='cpu',objective='regression',metric='l2')
    for task,mask,endpoint in [('price',price,'price_date'),('ranking',rank,'exit')]:
        g=f.loc[mask];x=g[FEATURES].to_numpy(dtype=np.float32)
        if task=='price': label=g.price_y
        else:
            daily=g.groupby('date').gross;label=(daily.rank(method='average')-.5)/daily.transform('size')-.5
        if not np.isfinite(x).all() or not np.isfinite(label).all() or not (g.date.min()==CFG['first_train_session'] and g[endpoint].max()==CUTOFF): raise ValueError('training bounds/values')
        stats=dict(task=task,training_rows=len(g),first_signal=g.date.min(),last_signal=g.date.max(),last_known_answer=g[endpoint].max(),seed=C['seed'])
        probe=x[::max(1,len(x)//32)]; tree=lgb.train(params,lgb.Dataset(x,label=label,feature_name=FEATURES),num_boost_round=C['rounds']); fname=task+'-lightgbm.txt';tree.save_model(str(local/fname))
        loader=lgb.Booster(model_file=str(local/fname));np.testing.assert_array_equal(tree.predict(probe,num_threads=C['threads']),loader.predict(probe,num_threads=C['threads']))
        rows.append(dict(**stats,model='lightgbm',weights_sha256=sha(local/fname)))
        if task=='price':
            xd=x.astype('float64');scale=StandardScaler();zz=scale.fit_transform(xd);alpha=C['ridge_alpha_per_sample']*len(g);reg=Ridge(alpha=alpha,solver='cholesky').fit(zz,label)
            fname=local/'price-ridge.json';write_json(fname,dict(features=FEATURES,mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),coef=reg.coef_.tolist(),intercept=float(reg.intercept_),alpha=alpha))
            w=json.loads(fname.read_bytes());xx=probe.astype('float64');np.testing.assert_allclose(((xx-w['mean'])/w['scale'])@w['coef']+w['intercept'],reg.predict(scale.transform(xx)),rtol=1e-12,atol=1e-14)
            rows.append({**stats,'model':'ridge','seed':None,'weights_sha256':sha(fname)})
    return pd.DataFrame([dict(task='price',model='unchanged',training_rows=0),*rows])


def run(rid):
    import lightgbm as lgb
    from sklearn import __version__ as sklearn_version
    with recorded(rid,CODE,'Cutoff-only fitting of fixed candidates; no formal-period issues, predictions or returns') as (out,local,m,log):
        if CFG['cutoff']!=CUTOFF or (CFG['price_horizon'],CFG['rank_entry'],CFG['rank_exit'])!=tuple(C['targets'][k] for k in ('price_close_horizon','rank_entry_open','rank_exit_open')) or (CFG['rounds'],CFG['seed'])!=(C['rounds'],C['seed']): raise ValueError('parameter drift')
        m.update(cutoff=CUTOFF,seed=C['seed'],years=list(range(2018,2026)),formal_scores_generated=0,raw_tdx_sha256=BASE['archive_sha256'],
                 bridge_inventory_sha256=CFG['bridge_inventory'],actions_inventory_sha256=CFG['actions_inventory'],secondary_sha256=AC['hf_sha256'],
                 history_manifest=CFG['history_manifest'],panel_manifest=CFG['panel_manifest'],versions={'lightgbm':lgb.__version__,'sklearn':sklearn_version,'numpy':np.__version__,'pandas':pd.__version__})
        f,days=build(m,log);stats=fit(f,days,local);save(stats,out/'training.csv');log('Two price estimators and a relative-rank tree fitted and reloaded. Unchanged-price control needs no weights.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);a=p.parse_args()
    with threadpool_limits(limits=C['threads']):run(a.run_id)
