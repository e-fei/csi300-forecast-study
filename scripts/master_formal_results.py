"""Seal the two registered formal candidates, then score and independently reconcile their accounts."""
import json
from collections import defaultdict
from functools import partial

import numpy as np
import pandas as pd
import torch

from account_common import ROOT
from build_lightgbm_labels import checked, one_symbol, sealed
from check_development_account import verify_tables
from development_eval import daily_rank
from formal_market import EX, parent
from issue_formal import format_file, positions
from master_cutoff_data import EFINAL, FINAL, formal_view
from master_matrix_data import EVID, PLAN, PLAN_FILE
from master_matrix_fit import atom, digest, utc
from master_matrix_issue import checked_result, ensemble, ledger, percentiles, predict_pair
from rebalance_signals import schedule, select_limited
from run_development_account import date_range, summarize
from run_formal_ledgers import CF, check_uncorroborated_splits, prepare
from seal_formal_display import DIGEST, LEDGER


def formal_issue():
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True); weights={}; receipts={}; devices={}
    for s in PLAN['seeds']:
        for t in PLAN['tasks']:
            p,m=checked_result(FINAL,'cutoff','full',s,t); weights[m['job']]=m['weights_sha256']
            receipts[m['job']]=digest(p.parent/'result.json'); devices[m['job']]=m['device']
    budget=json.loads((FINAL/'fixed-epochs.json').read_bytes()); assert budget['history_seal_sha256']==digest(EVID/'historical-seal.json') and len(weights)==10
    atom(EFINAL/'weights-seal.json',dict(weights=weights,training_receipts=receipts,devices=devices,cutoff='2025-10-10',plan_sha256=digest(PLAN_FILE),history=budget['history_seal_sha256'],scaler_sha256=digest(FINAL/'cutoff/scaler.json')))
    formal_view()
    for s in PLAN['seeds']: predict_pair(FINAL,'cutoff','full',s)
    master=ensemble(FINAL,'cutoff','full'); sm,sp=parent('signals_run','signals_manifest'); path=checked(sp/'issued.csv.gz',sm['private_files']['issued.csv.gz']); d=pd.read_csv(path,float_precision='round_trip')
    pd.testing.assert_frame_equal(d[['date','symbol','close']],master[['date','symbol','close_yuan']].rename(columns={'close_yuan':'close'}),check_exact=True)
    d['master_yuan']=master.predicted_close_t5_yuan; d['master_score']=master.rank_score; d['fusion_yuan']=(d.lightgbm_yuan+d.master_yuan)/2
    d['fusion_score']=(percentiles(d,'repaired_score')+d.master_score)/2
    for k in ['master','fusion']: d[k+'_rank']=positions(d,k+'_score')
    assert len(d)==61895 and d.date.nunique()==252 and np.isfinite(d[['master_yuan','fusion_yuan','master_score','fusion_score']]).all().all() and (d[['master_yuan','fusion_yuan']]>0).all().all()
    out=FINAL/'issued.csv.gz'; ledger(out,d); atom(EFINAL/'forecasts-seal.json',dict(run_id=PLAN['final_id'],created_utc=utc(),weights=digest(EFINAL/'weights-seal.json'),tree_issues=digest(path),issued_sha256=digest(out),rows=len(d),sessions=d.date.nunique(),period=[d.date.min(),d.date.max()]))


def price_rank(raw, market, warnings, prices):
    cal=market.calendar; events=defaultdict(list); ex_by_sym=defaultdict(set); previous=dict(zip(cal[1:],cal)); ranks=[]
    for date,evts in market.events.items():
        for ev in evts:
            s=ev['symbol']; ex=ev['ex']; events[s].append((date,ex,float(ev['cash']),float(ev['bonus']+ev['cap']),not bool(ev.get('problem')))); ex_by_sym[s].add(ex)
    for sym,ex in warnings:
        if ex in previous: events[sym].append((previous[ex],ex,0.,0.,False)); ex_by_sym[sym].add(ex)
    for sym,sub in prices.groupby('symbol'):
        q=sub.set_index('date').reindex(cal); a=q[['tdx_open','tdx_close','rq_open','rq_close','rq_prev']].to_numpy(dtype=float)/100
        a[a<=0]=np.nan; a[q.halt.fillna(False).to_numpy(dtype=bool)]=np.nan
        _,gross,status,_=one_symbol(cal,a[:,0],a[:,1],a[:,2:],events.get(sym,[])); ranks.append(pd.DataFrame({'date':cal,'symbol':sym,'gross':gross,'status':status}))
    r=raw.merge(pd.concat(ranks),on=['date','symbol'],how='left',validate='one_to_one'); assert r.status.notna().all() and r.gross.notna().equals(r.status.eq('ok'))
    rank=[]
    for k in ['momentum20','price_head','repaired','master','fusion']:
        ok=r.gross.notna(); vals=daily_rank(r.loc[ok,['date',k+'_score','gross']].rename(columns={k+'_score':'score','gross':'actual'}),10).dropna(); rank.append(dict(model=k,scored=int(ok.sum()),days=len(vals),mean_daily_rank_ic=vals.mean()))
    comparable=prices.loc[~prices.halt & prices.tdx_close.gt(0) & prices.tdx_close.eq(prices.rq_close),['date','symbol','rq_close']].rename(columns={'date':'target_date_in_period'}); target=raw.date.map(dict(zip(cal,cal[5:]))); assert target.equals(raw.target_date_in_period)
    f=raw[target.notna()].merge(comparable,on=['target_date_in_period','symbol'],validate='one_to_one'); assert len(f)==60635
    action=np.array([any(ex and d<ex<=end for ex in ex_by_sym[s]) for d,s,end in zip(f.date,f.symbol,f.target_date_in_period)])
    rows=[]
    for k in ['unchanged','ridge','lightgbm','master','fusion']:
        err=(f[k+'_yuan']-f.rq_close/100).abs()
        for label,mask in [('all',np.ones(len(f),bool)),('ex_action',action),('no_ex_action',~action)]:
            v=err[mask];rows.append(dict(model=k,subset=label,common_stock_days=len(v),mae_yuan=v.mean(),median_abs_error_yuan=v.median(),p90_abs_error_yuan=v.quantile(.9)))
    p=pd.DataFrame(rows); oldrun='formal-display-20261129-a'; oldm,_=sealed(oldrun); oldp=checked(ROOT/'private_runs'/oldrun/'five-day-price-sealed.csv',oldm['private_files']['five-day-price-sealed.csv']); old=pd.read_csv(oldp).set_index('model'); new=p[p.subset.eq('all')].set_index('model')
    for k in old.index: np.testing.assert_allclose(old.loc[k].to_numpy(float),new.loc[k,old.columns].to_numpy(float),rtol=0,atol=1e-12)
    format_file(p,FINAL/'five-day-price.csv'); format_file(pd.DataFrame(rank),FINAL/'rank-scores.csv')


def formal_score():
    seal=json.loads((EFINAL/'forecasts-seal.json').read_bytes()); f=pd.read_csv(checked(FINAL/'issued.csv.gz',seal['issued_sha256']),float_precision='round_trip'); market,listing,halts,warnings,independent,_=prepare(); cal=market.calendar
    qm,qh=sealed(CF['quote_run']); assert qh==CF['quote_manifest']; qp=checked(ROOT/'private_runs'/CF['quote_run']/'quote-projection.csv.gz',qm['private_files']['quote-projection.csv.gz']); prices=pd.read_csv(qp)
    price_rank(f,market,warnings,prices); rows={}; sums=[]
    for k in ['master','fusion']:
        for d,n in schedule(cal).items():
            group=f[f.date.eq(d)].sort_values(k+'_rank'); assert set(group.next_rebalance_open)=={n};market.info[k,d]=(n,list(zip(group.symbol,group[k+'_rank'],group.close)))
        r=date_range(market,cal[0],cal[-1],2025,k,listing,halts,partial(select_limited,cap=EX['ranking_exit_cap'])); check_uncorroborated_splits(pd.DataFrame(r['positions']),cal,warnings)
        for name,data in r.items(): rows.setdefault(name,[]).extend(dict(**row,model=k,account='formal') for row in data)
        sums.append(dict(account='formal',model=k,**summarize(r)))
    tb={k:pd.DataFrame(v) for k,v in rows.items() if v}; sums=pd.DataFrame(sums)
    if 'equities' not in tb: tb['equities']=pd.DataFrame(columns=['date','symbol','event','units','cash_cent','due_cent','shares','model','account'])
    checks=pd.DataFrame(verify_tables(*(tb[k] for k in ('days','orders','positions','equities')),sums,prefunded=True,group_key='account',market_inputs=independent)); assert len(checks)==2 and checks.days.sum()==504 and checks.max_nav_difference_cent.max()==0
    for k,df in tb.items(): ledger(FINAL/(k+'.csv.gz'),df)
    format_file(checks,EFINAL/'reconciliation.csv'); lm,lh=sealed(LEDGER); assert lh==DIGEST
    old=ROOT/'private_runs'/LEDGER; orig=pd.read_csv(checked(old/'comparison-sealed.csv',lm['private_files']['comparison-sealed.csv'])); od=pd.read_csv(checked(old/'days.csv.gz',lm['private_files']['days.csv.gz'])); days=pd.concat([od,tb['days']],ignore_index=True)
    summary=pd.concat([orig,sums],ignore_index=True); sharp={}
    for k,g in days.groupby('model'):
        ret=g.sort_values('date').nav_cent.pct_change().dropna(); sharp[k]=ret.mean()/ret.std(ddof=1)*np.sqrt(252)
    summary['sharpe_daily_rf0']=summary.model.map(sharp); format_file(summary,FINAL/'five-accounts.csv')
    required=['issued.csv.gz','five-day-price.csv','rank-scores.csv','five-accounts.csv',*[k+'.csv.gz' for k in tb]]
    atom(EFINAL/'result.json',dict(run_id=PLAN['final_id'],status='success',end_utc=utc(),forecasts_seal_sha256=digest(EFINAL/'forecasts-seal.json'),reconciled_closes=int(checks.days.sum()),reconciled_orders=int(checks.orders.sum()),max_nav_difference_cent=0,private_files={n:digest(FINAL/n) for n in required},reconciliation_sha256=digest(EFINAL/'reconciliation.csv')))
    return summary
