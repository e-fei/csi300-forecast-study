"""Repair nine historical label series and compare three strictly prefunded development portfolios."""
import argparse
from collections import defaultdict
from functools import partial
import json
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from account_common import AC, ROOT, recorded
from account_market import Market, check_inputs
from build_lightgbm_labels import checked, one_symbol, save, sealed
from check_development_account import verify_tables
from development_eval import daily_rank
from development_panel import FEATURES, slice_bars
from fetch_issuer_halts import resolve
from fetch_lightgbm_actions import V
from fetch_model_history import BASE, C, LOCK, STOCK_ZIP, input_sources
from historical_gap_quotes import END, NAMES, SNAP, disclosures, prices, query, snapshot
from plot_history_repair import render
from rebalance_signals import schedule, select_limited
from run_development_account import SOURCES, corporate_evidence, one, summarize
from train_revised_lightgbm import fit_targets

CONFIG='configs/history-repair-v1.json'
P=json.loads((ROOT/CONFIG).read_bytes())
MODELS=('momentum20','original_labels','repaired_labels')
CODE=[*SOURCES,CONFIG,'configs/development-model-v1.json','configs/lightgbm-revision-v1.json','configs/development-env-v1.txt',
      'scripts/historical_gap_quotes.py','scripts/run_history_repair.py','scripts/build_lightgbm_labels.py','scripts/train_revised_lightgbm.py',
      'scripts/fetch_issuer_halts.py','scripts/fetch_lightgbm_actions.py','scripts/check_development_account.py','scripts/development_eval.py',
      'scripts/plot_history_repair.py','scripts/plot_development.py']


def local(run,meta,file,**kwargs):
    paths=meta.get('private_files',meta.get('private_sha256'))
    return pd.read_csv(checked(ROOT/'private_runs'/run/file,paths[file]),float_precision='round_trip',**kwargs)


def repair(f,events,days,quotes):
    missing=set(f.symbol)-set(f.loc[f.status.eq('ok'),'symbol'])
    if missing!=set(NAMES) or not f.gross.notna().equals(f.status.eq('ok')): raise ValueError('baseline coverage drift')
    ix=pd.Index(days); summary=[]; g=f[f.symbol.isin(NAMES)]
    with ZipFile(checked(STOCK_ZIP,BASE['archive_sha256'])) as z:
        paths={v.replace('\\','/').lower():v for v in z.namelist()}
        for s,group in g.groupby('symbol'):
            raw=slice_bars(z.read(paths[f'{s[:2]}/lday/{s}.day']),days)
            bars={d:b for d,b in raw.items() if b.status()=='usable'}
            op=np.full(len(ix),np.nan); cl=op.copy(); other=np.full((len(ix),3),np.nan)
            for d,b in bars.items():
                i=ix.get_loc(d);op[i]=b.open/100;cl[i]=b.close/100
            for wire in quotes[s]:
                d=wire.split(',',1)[0]; o,c,ref=prices(wire)
                other[ix.get_loc(d)]=[o/100,c/100,ref/100 if ref is not None else np.nan]
            ok_both=np.isfinite(op)&np.isfinite(other[:,0]); identical=ok_both&(op==other[:,0])&(cl==other[:,1]); ev=events[events.symbol.eq(s)]
            raw_y,gross,status,actions=one_symbol(days,op,cl,other,list(ev[['record','ex','cash','stock','validated']].fillna({'ex':''}).itertuples(index=False,name=None)))
            idx=ix.get_indexer(group.date)
            if (idx<0).any(): raise ValueError('off-calendar signal')
            np.testing.assert_allclose(raw_y[idx],group.raw,rtol=1e-11,atol=1e-12,equal_nan=True)
            np.testing.assert_array_equal(actions[idx],group.actions)
            f.loc[group.index,'gross']=gross[idx];f.loc[group.index,'status']=status[idx]
            counts=pd.Series(status[idx]).value_counts();summary.append(dict(symbol=s,quote_sessions=len(quotes[s]),common_quotes=int(ok_both.sum()),
                    matching_opens_and_closes=int(identical.sum()),signals=len(group),recovered=int(counts.get('ok',0)),
                    remaining=len(group)-int(counts.get('ok',0)),remaining_reasons=json.dumps({k:int(v) for k,v in counts.items() if k!='ok'},sort_keys=True)))
    if not f.gross.notna().equals(f.status.eq('ok')): raise ValueError('invalid repair mask')
    return pd.DataFrame(summary)


def decision_table(scores,dates):
    if list(scores.columns)!=['date','symbol','close',*MODELS] or scores.duplicated(['date','symbol']).any(): raise ValueError('bad score table')
    if not np.isfinite(scores[['close',*MODELS]]).all().all() or scores.close.le(0).any(): raise ValueError('missing score/quote')
    weekly=scores[scores.date.isin(dates)].copy()
    if set(weekly.date)!=set(dates): raise ValueError('missing decision date')
    weekly['next_open']=weekly.date.map(dates);info={}
    for model in MODELS:
        ordered=weekly.sort_values(['date',model,'symbol'],ascending=[True,False,True])
        for d,g in ordered.groupby('date'): info[model,d]=dates[d],list(zip(g.symbol,range(1,len(g)+1),g.close))
    return info


def fit_and_issue(f,features,days,old,trained,folder,log):
    info={}; quality={}; diagnostics=[]; all_scores=[]
    for y in P['years']:
        full_key='issued/'+str(y)+'.csv.gz'; orig=local(V['model_parent'],old,full_key,usecols=['date','symbol','momentum20__rank_score'])
        frozen=local(P['training_run'],trained,f'scores-{y}.csv.gz',usecols=['date','symbol','close','relative'])
        test=f.date.str.startswith(str(y)); exam=f.loc[test].reset_index(drop=True)
        if not all(exam[['date','symbol']].equals(t[['date','symbol']]) for t in (orig,frozen)): raise ValueError('unaligned predictions')
        np.testing.assert_allclose(exam.close,frozen.close,rtol=0,atol=1e-10)
        mask,answers=fit_targets(f,y);latest=f.loc[mask,'exit'].max()
        if latest>=exam.date.min(): raise ValueError('future training outcome')
        tree=lgb.train(dict(C['tree_params'],seed=P['seed'],num_threads=C['threads'],device_type='cpu',objective='regression',metric='l2'),
            lgb.Dataset(features[mask],label=answers.relative,feature_name=FEATURES),num_boost_round=P['rounds'])
        model_file=folder/f'relative-{y}.txt'; tree.save_model(str(model_file)); pred=tree.predict(features[test],num_threads=C['threads'])
        np.testing.assert_array_equal(pred,lgb.Booster(model_file=str(model_file)).predict(features[test],num_threads=C['threads']))
        scores=exam[['date','symbol','close']].assign(momentum20=orig.momentum20__rank_score,original_labels=frozen.relative,repaired_labels=pred)
        dates=schedule([d for d in days if d.startswith(str(y))]);info.update(decision_table(scores,dates));all_scores.append(scores)
        # Answers join only after all scores and the complete order list have been issued.
        actual=exam.gross.where(exam.exit.le(f'{y}-12-31'))
        for model in MODELS:
            frame=scores[['date',model]].rename(columns={model:'score'}).assign(actual=actual).dropna()
            quality[y,model]=float(daily_rank(frame,10).mean())
        diagnostics.append(dict(year=y,training_rows=len(answers),added_training_answers=int((mask & f.symbol.isin(NAMES)).sum()),last_training_answer=latest,
                                first_evaluation=exam.date.min(),issued=len(exam),scored=int(actual.notna().sum())))
        log(f'{y}: {len(answers):,} prior training answers; {len(exam):,} scores.')
    save(pd.concat(all_scores,ignore_index=True),folder/'issued.csv.gz');return info,quality,diagnostics


def run(rid):
    with recorded(rid,CODE,P['scope']) as (out,folder,m,log):
        if not (P['years']==V['years']==AC['years'] and P['seed']==V['seed']==C['seed'] and P['rounds']==C['rounds']
                and P['turnover_limit']==V['turnover_limit'] and P['slippage_bp']==AC['slippage_bp']): raise ValueError('configuration drift')
        days,_,missing,lock=input_sources()
        if missing or days[-1]!=END or lock!=json.loads(LOCK.read_bytes()): raise ValueError('development period lock')
        quotes=snapshot(); checked(SNAP,P['quote_sha256']); lm,lh=sealed(P['label_run']); tm,th=sealed(P['training_run']); pm,ph=sealed(V['model_parent'])
        if lh!=tm['label_manifest'] or th!=P['training_manifest'] or ph!=lm['model_manifest']: raise ValueError('unaligned archived inputs')
        m.update(seed=P['seed'],execution='prefunded',train_manifest=th,labels_manifest=lh,market_manifest=check_inputs(V['data_parent']),
                 quote_sha256=P['quote_sha256'],quote_sources={s:query(s) for s in NAMES},versions={'lightgbm':lgb.__version__,'numpy':np.__version__,'pandas':pd.__version__})
        if m['market_manifest']!=lm['data_manifest']: raise ValueError('wrong market input')
        f=local(P['label_run'],lm,'labels.csv.gz',dtype={'entry':str,'exit':str});events=local(P['label_run'],lm,'entitlements.csv.gz')
        coverage=repair(f,events,days,quotes);save(coverage,out/'coverage.csv');save(f.loc[f.symbol.isin(NAMES)],folder/'label-patch.csv.gz')
        log(f'{coverage.recovered.sum():,}/{coverage.signals.sum():,} previously missing answers recovered; no exchange price bands inferred.')
        with np.load(checked(ROOT/'private_runs'/V['model_parent']/'factor-panel.npz',pm['private_sha256']['factor-panel.npz']),allow_pickle=False) as panel:
            np.testing.assert_array_equal(f.date,panel['date']);np.testing.assert_array_equal(f.symbol,panel['symbol']);np.testing.assert_array_equal(FEATURES,panel['features'])
            info,quality,m['folds']=fit_and_issue(f,panel['X'],days,pm,tm,folder,log)
        market=Market(info); listing,halts=corporate_evidence(market.calendar,V['notices_parent']);hm,m['halt_manifest']=sealed(P['halts_run'])
        path=checked(ROOT/'evidence'/P['halts_run']/'verified.json',hm['public_files']['verified.json']);halts.update(resolve(market,json.loads(path.read_bytes())['intervals']))
        disclosures(P);halts.update(resolve(market,P['valuation_only_halts']))
        ref=json.loads(checked(ROOT/'evidence/teacher-execution-v1.json',P['stress_sha256']).read_bytes())
        stress={r['year']:r for r in ref['scenarios'] if r['execution']=='prefunded_cash_and_slots' and r['per_side_slippage_bp']==P['slippage_bp']}
        if len(stress)!=len(P['years']): raise ValueError('missing strict reference')
        outputs=defaultdict(list); result=[]
        for y in P['years']:
            for name in MODELS:
                account=one(market,y,name,listing,halts,partial(select_limited,cap=P['turnover_limit']))
                stats=summarize(account);o=pd.DataFrame(account['orders']);gap=o[o.symbol.isin(NAMES)]
                if gap.filled.ne(0).any(): raise ValueError('fill without published trading bands')
                if name=='original_labels' and (stats['final_yuan'],stats['frictions_yuan'])!=(stress[y]['final_yuan'],stress[y]['costs_yuan']):
                    raise ValueError('pre-repair strict result differs from D30')
                result.append(dict(year=y,model=name,**stats,rank_ic=quality[y,name],missing_bands_orders=int(o.reason.eq('missing_published_limits').sum()),
                                   gap_buy_rejections=int((gap.side.eq('buy') & gap.filled.eq(0)).sum())))
                for k,rows in account.items(): outputs[k].extend(dict(year=y,model=name,**r) for r in rows)
        metrics=pd.DataFrame(result); tables={k:pd.DataFrame(rows) for k,rows in outputs.items() if rows}
        for k,t in tables.items():save(t,folder/(k+'.csv.gz'))
        save(metrics,out/'comparison.csv');m['reconciliation']=verify_tables(*(tables[k] for k in ('days','orders','positions','equities')),metrics,prefunded=True)
        render(out/'comparison.csv',out/'comparison.svg',rid);log(f'{len(metrics)} accounts, {len(tables["days"])} closing balances and {len(tables["orders"])} orders independently verified.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);a=p.parse_args()
    with threadpool_limits(limits=C['threads']):run(a.run_id)
