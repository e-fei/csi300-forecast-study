"""Run three registered continuous formal accounts, reconcile them, and keep comparative returns private."""
import argparse
from collections import defaultdict
from decimal import Decimal
from functools import partial
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
from pypdf import PdfReader

from account_common import ROOT, recorded
from account_market import Market, OpeningQuote
from build_lightgbm_labels import checked, save, sealed
from check_development_account import issue_inputs, verify_tables
from formal_market import EX, F, index_total, iso, key, parent, rq_files, sources
from portfolio_policies import budget_fraction
from rebalance_signals import schedule, select_limited
from resolve_account_notices import listing_date
from run_development_account import date_range, summarize
from run_formal_open import CODE as OPEN_CODE
from stage_formal_actions import CACHE, LOCK, collect
from stage_formal_inputs import STORE
from stage_rq_bundle import DEST

CONFIG='configs/formal-ledger-v1.json'; CF=json.loads((ROOT/CONFIG).read_bytes())
CODE=[*OPEN_CODE,CONFIG,'scripts/run_formal_ledgers.py','scripts/stage_formal_actions.py','scripts/check_development_account.py',
      'scripts/resolve_account_notices.py','tests/test_formal_ledger.py']


def authoritative_actions(cal,symbols):
    checked(LOCK,CF['actions_inventory']);_,pays,_=collect();evs=Market.load_events(symbols,CACHE);known={};listing={};warn_splits=[]
    for group in evs.values():
        for e in group:known[e['symbol'],e['record']]=e
    for p in pays:
        filename=CACHE/(p['INFO_CODE']+'.pdf');s=p['SECUCODE'][-2:].lower()+p['SECUCODE'][:6]
        if not filename.exists() or s not in symbols:continue
        record=p['EQUITY_RECORD_DATE'][:10];ex=p['EX_DIVIDEND_DATE'][:10];date,_=listing_date(PdfReader(filename),p['SECUCODE'][-2:])
        if p['NOTICE_DATE'][:10]>record or p['ASSIGN_PROGRESS']!='实施方案' or not date or not record<ex<=date:raise ValueError('unresolved issuer stock-share date '+s)
        listing[s,ex]=date
    vint=rq_files();cash_seen=set();split_seen=set();days=set(cal)
    with h5py.File(checked(DEST/'dividends.h5',vint['dividends.h5']),'r') as cash, h5py.File(checked(DEST/'split_factor.h5',vint['split_factor.h5']),'r') as split:
        for s in sorted(symbols):
            k=key(s)
            if k in cash:
                for row in cash[k][:]:
                    if row['book_closure_date']<=0:continue
                    rec=iso(row['book_closure_date'])
                    if rec not in days:continue
                    amount=Decimal(str(row['dividend_cash_before_tax']))/Decimal(str(row['round_lot'])); ex=iso(row['ex_dividend_date']) if row['ex_dividend_date']>0 else None;pay=iso(row['payable_date']) if row['payable_date']>0 else None
                    pair=(s,rec);e=known.get(pair)
                    if e is None:
                        e=dict(symbol=s,record=rec,ex=ex,pay=pay,cash=amount,bonus=0,cap=0,problem='missing second source for cash entitlement',notice='RQ dividend');evs[rec].append(e);known[pair]=e
                    if pair in cash_seen or (ex,pay)!=(e['ex'],e['pay']) or abs(amount-e['cash'])>Decimal('0.00000001'):
                        e['problem']='independent dividend amount/date conflict'
                    cash_seen.add(pair)
            if k in split:
                for row in split[k][:]:
                    ex=iso(row['ex_date']);ratio=Decimal(str(row['split_factor']))-1
                    if ex not in days or ratio==0:continue
                    match=[e for e in known.values() if e['symbol']==s and e['ex']==ex]
                    if len(match)!=1 or abs(ratio-(match[0]['cap']+match[0]['bonus']))>Decimal('0.00000001'):
                        warn_splits.append((s,ex))
                    split_seen.add((s,ex))
    for pair,e in known.items():
        if e['cash'] and pair not in cash_seen:e['problem']='unconfirmed cash action'
        if e['cap']+e['bonus'] and ((e['symbol'],e['ex']) not in split_seen or (e['symbol'],e['ex']) not in listing):e['problem']='unconfirmed public share-credit event'
    return evs,listing,warn_splits


def check_uncorroborated_splits(positions,cal,warnings):
    held={(r.symbol,r.date) for r in positions.itertuples() if r.shares>0}; previous=dict(zip(cal[1:],cal))
    for s,d in warnings:
        if (s,previous.get(d)) in held:raise ValueError('unverified split on a carried holding: '+s+' '+d)


def prepare():
    qm,qhash=sealed(CF['quote_run']); qp=ROOT/'private_runs'/CF['quote_run'];sig,sp=parent('signals_run','signals_manifest');train,th=sealed(F['train_run'])
    if qhash!=CF['quote_manifest'] or th!=F['train_manifest_sha256']:raise ValueError('incorrect account parents')
    def private(name):return checked(qp/name,qm['private_files'][name])
    quotes=pd.read_csv(private('quote-projection.csv.gz'));sigdata=pd.read_csv(checked(sp/'issued.csv.gz',sig['private_files']['issued.csv.gz']),float_precision='round_trip')
    cal,inv,pool,_=sources();total=index_total(inv,cal);tvol=total.pct_change(fill_method=None).rolling(20).std(ddof=0)
    price_doc=json.loads(checked(STORE/CF['price_index'],CF['price_index_sha256']).read_bytes());price={iso(r['tradeDate']):float(r['close']) for r in price_doc['data'] if r['indexCode']=='000300'}
    if sorted(price)!=cal or len(price)!=len(price_doc['data']) or min(price.values())<=0:raise ValueError('price-index calendar')
    m=SimpleNamespace(calendar=cal,pool=pool,total=total.to_dict(),price=price,bands={},bars=defaultdict(dict),opens=defaultdict(dict),info={})
    m.fraction=lambda _,d:budget_fraction(train['risk_median_20d'],tvol.at[d]); independent_quotes={};halts=set()
    for r in quotes.itertuples():
        s,d=r.symbol,r.date
        if r.halt:halts.add((s,d));continue # Explicit suspension overrides all price placeholders.
        if r.tdx_open>0:m.opens[s][d]=OpeningQuote(r.tdx_open)
        if r.tdx_close>0:m.bars[s][d]=SimpleNamespace(close=r.tdx_close)
        if r.rq_row:m.bands[s,d]=(r.rq_open,r.rq_close,r.rq_prev,r.hi,r.lo)
        if r.rq_close>0:independent_quotes[s,d]=(r.rq_open,r.rq_close,r.hi/100,r.lo/100)
    for d,n in schedule(cal).items():
        group=sigdata[sigdata.date.eq(d)]
        if set(group.next_rebalance_open)!={n}:raise ValueError('mismatched frozen schedule')
        for k in F['rank']:
            g=group.sort_values(k+'_rank');m.info[k,d]=(n,list(zip(g.symbol,g[k+'_rank'],g.close)))
    m.events,listing,warnings=authoritative_actions(cal,set(quotes.symbol));rates,pay=issue_inputs(CACHE)
    # This second pass marks the account using RQ close, not the simulation's TongdaXin close.
    independent=(independent_quotes,rates,pay,lambda s,d:s[2:] in pool[d],lambda code,d:total.at[d] if code=='H00300' else price[d])
    return m,listing,halts,warnings,independent,pd.read_csv(private('opening-orders.csv.gz'))


def run(rid):
    with recorded(rid,CODE,'Three continuous formal ledgers; privately sealed outcomes, no model comparison opened') as (out,local,m,log):
        if not __debug__:raise RuntimeError('audits need assertions')
        market,listing,halts,warnings,independent,first=prepare(); cal=market.calendar; rows={};metrics=[];issues=[]
        for k in F['rank']:
            try:
                r=date_range(market,cal[0],cal[-1],2025,k,listing,halts,partial(select_limited,cap=EX['ranking_exit_cap']))
                check_uncorroborated_splits(pd.DataFrame(r['positions']),cal,warnings)
                for name,table in r.items(): rows.setdefault(name,[]).extend(dict(**t,account='formal',model=k) for t in table)
                metrics.append(dict(account='formal',model=k,**summarize(r)))
            except ValueError as err:issues.append((k,str(err)))
        if issues:raise ValueError('Held events or quotes need review; comparative outcomes not released: '+str(issues))
        tb={name:pd.DataFrame(v) for name,v in rows.items() if v}; totals=pd.DataFrame(metrics)
        if 'equities' not in tb:tb['equities']=pd.DataFrame(columns=['date','symbol','event','units','cash_cent','due_cent','shares','model','account'])
        initial=tb['orders'].loc[tb['orders'].date.eq(cal[1]),first.columns].sort_values(['model','rank']).reset_index(drop=True)
        pd.testing.assert_frame_equal(initial,first.sort_values(['model','rank']).reset_index(drop=True),check_dtype=False,check_exact=True)
        checks=verify_tables(*(tb[k] for k in ('days','orders','positions','equities')),totals,prefunded=True,group_key='account',market_inputs=independent)
        for k,t in tb.items():save(t,local/(k+'.csv.gz'))
        save(totals,local/'comparison-sealed.csv');save(pd.DataFrame(checks)[['model','days','orders','ex_events','max_nav_difference_cent']],out/'reconciliation.csv')
        m.update(years=[2025,2026],seed=73,period=[cal[0],cal[-1]],signals_parent=EX['signals_manifest'],quotes_parent=CF['quote_manifest'],
            corporate_inventory=CF['actions_inventory'],models=F['rank'],sealed_comparative_outcomes=True,first_auction_orders_matched=len(initial),
            reconciled_closes=sum(c['days'] for c in checks),reconciled_orders=sum(c['orders'] for c in checks),max_nav_error_cent=max(c['max_nav_difference_cent'] for c in checks))
        log(f'{len(checks)} continuous accounts / {m["reconciled_closes"]} reconciled closes. Comparative metrics private. No model reselected.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);run(p.parse_args().run_id)
