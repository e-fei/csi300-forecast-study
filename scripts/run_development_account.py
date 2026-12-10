"""Run three independent historical years, never the formal test period."""
import argparse
import json
import math
from collections import Counter
from decimal import Decimal as D

import pandas as pd

from account_common import AC, RAW, ROOT, recorded, sha
from account_ledger import Book, PrefundedBook, reserve_orders, suspended_ex_mark
from account_market import Market, check_inputs
from event_ledger import rounded
from rebalance_signals import schedule, select_targets

SOURCES=['scripts/run_development_account.py','scripts/account_ledger.py','scripts/account_market.py','scripts/rebalance_signals.py',
         'scripts/development_panel.py','scripts/fetch_account_data.py','scripts/fetch_model_history.py','scripts/tdx_daily.py',
         'scripts/fetch_tdx_intake.py','scripts/run_tdx_intake.py','scripts/event_ledger.py','configs/development-input-lock-v1.json']
EXTRA=ROOT/'configs/account-action-evidence-v1.json'


def drawdown(series):
    peak=series.cummax(); falls=1-series/peak; trough=falls.idxmax(); high=peak.loc[trough]
    before=series.loc[:trough]; p=before[before==high].index[-1]; later=series.loc[trough:]; recovered=later[later>=high]
    return float(falls.loc[trough])*100,p,trough,(recovered.index[0] if len(recovered) else None)


def plan(market,book,year,model,date,selector=select_targets):
    next_day,raw=market.info[model,date]; kept=[(s,p) for s,_,p in raw if s[2:] in market.pool[date]]
    ordered=[s for s,_ in kept]; keep,add,exit_=selector(ordered,book.holds(),AC['slots'],AC['hold_buffer']); want=set(keep+add)
    ranked={s:i+1 for i,s in enumerate(ordered)}; frac=market.fraction(year,date); budget=book.valuation()*frac/AC['slots']
    orders=[]; decisions=[]
    for s in sorted(want|set(exit_),key=lambda k:(ranked.get(k,10000),k)):
        n=book.qty(s); bar=market.bars[s].get(date); cl=bar.close if bar else book.marks.get(s,0)
        if not cl: raise ValueError('no prior mark for sizing')
        if s in want and abs(dict(kept)[s]*100-cl)>0.01: raise ValueError('signal vs raw close disagree')
        target=math.floor(budget/(100*cl))*100 if s in want else 0; delta=target-n
        status='order' if delta else ('below_one_lot' if not target and not n else 'unchanged')
        decisions.append(dict(signal_date=date,execution_date=next_day,symbol=s,rank=ranked.get(s),held=n,target=target,close_cent=cl,state=status,
                              selection=('keep' if s in keep else 'add' if s in add else 'rank_exit' if s in ranked else 'ineligible_exit'),
                              eligible_count=len(ordered),monthly_count=len(raw),fraction=frac,budget_cent=round(budget,4)))
        if delta>0: delta=delta//100*100
        if delta: orders.append(dict(signal_date=date,symbol=s,rank=ranked.get(s,10000),side='buy' if delta>0 else 'sell',requested=abs(delta)))
    return sorted(orders,key=lambda o:(o['side']=='buy',o['rank'],o['symbol'])),decisions,next_day


def one(m,year,model,listing,halts,selector=select_targets,*,execution='prefunded'):
    dates=[d for d in m.calendar if d[:4]==str(year)]
    if not dates: raise ValueError('year missing from calendar')
    return date_range(m,dates[0],dates[-1],year,model,listing,halts,selector,execution=execution)


def date_range(m,start,end,calibration,model,listing,halts,selector=select_targets,*,execution='prefunded',interval=5):
    """One initial deposit, one decision clock and one risk calibration over the whole interval."""
    dates=[d for d in m.calendar if start<=d<=end]
    if len(dates)<2 or (dates[0],dates[-1])!=(start,end): raise ValueError('range endpoints must be trading sessions')
    appointments=schedule(dates,interval)
    supplied={d:m.info[model,d][0] for d in dates if (model,d) in m.info}
    if supplied!=appointments: raise ValueError('signals must follow the configured session schedule and next open')
    if execution not in ('prefunded','legacy_sell_first'): raise ValueError('unknown execution policy')
    b=PrefundedBook() if execution=='prefunded' else Book()
    pending={}; orders=[]; decisions=[]; days=[]; positions=[]; marks=[]
    for d in dates:
        opening_holds=b.holds(); b.ex(d,listing)
        for o in pending.pop(d,[]):
            s=o['symbol']; quote=m.opens[s].get(d); band=m.bands.get((s,d)); member=s[2:] in m.pool[d]
            if o['side']=='buy' and s not in b.holds() and len(b.holds())>=AC['slots']:
                r=dict(**o,date=d,filled=0,reason='positions_full',open_cent=quote.open if quote else 0,gross_cent=0,commission_cent=0,transfer_cent=0,
                       stamp_cent=0,slippage_cent=0,dividend_tax_cent=0,cash_after_cent=b.cash,shares_after=b.qty(s))
            else: r=b.transact(d,o,quote,band,member)
            orders.append(r)
        for s in set(opening_holds)|set(b.holds()):
            quote=m.bars[s].get(d); band=m.bands.get((s,d)); prev=b.marks.get(s)
            if quote:
                if band and band[1]!=quote.close: raise ValueError(f'close cross-source mismatch: {s} {d} {quote.close}/{band[1]}')
                if prev and s in opening_holds and band and abs(band[2]-prev)>1 and not any(ev['symbol']==s and ev['ex']==d for ev,_ in b.earned):
                    raise ValueError(f'unexplained ex reference on held shares: {s} {d} {prev}/{band[2]}')
                b.marks[s]=quote.close
            elif s in b.holds():
                if not prev or (s,d) not in halts: raise ValueError(f'held share needs confirmed suspension: {s} {d}')
                events=[ev for ev,_ in b.earned if ev['symbol']==s and ev['ex']==d]; b.marks[s]=suspended_ex_mark(prev,events)
                marks.append(dict(date=d,symbol=s,reason='suspended_ex_rights' if events else 'documented_suspension',prior_cent=prev,close_cent=b.marks[s]))
        b.pay(d)
        for ev in m.events[d]: b.register(d,ev)
        nav=b.valuation(); value=sum(n*b.marks[s] for s,n in b.holds().items())
        if nav!=b.cash+value+sum(b.dues.values()) or len(b.holds())>AC['slots']: raise ValueError('daily valuation/position constraint')
        days.append(dict(date=d,cash_cent=b.cash,receivable_cent=sum(b.dues.values()),stock_cent=value,nav_cent=nav,n_holdings=len(b.holds()),
                         h00300=m.total[d],price_index=m.price[d],exposure_pct=100*value/nav))
        positions.extend(dict(date=d,symbol=s,shares=n,close_cent=b.marks[s],market_cent=n*b.marks[s]) for s,n in b.holds().items())
        if d in appointments:
            p,dd,nxt=plan(m,b,calibration,model,d,selector)
            if execution=='prefunded':
                notes={}; p=reserve_orders(p,{r['symbol']:r['close_cent'] for r in dd},b.cash,b.holds(),nxt,notes)
                for row in dd:
                    if row['symbol'] in notes: row.update(notes[row['symbol']])
            pending[nxt]=p; decisions+=dd
    if pending: raise ValueError('order escaped account period')
    return dict(days=days,orders=orders,decisions=decisions,positions=positions,equities=b.equity_log,stale_marks=marks)


def summarize(data):
    d=pd.DataFrame(data['days']).set_index('date'); o=pd.DataFrame(data['orders']); e=pd.DataFrame(data['equities']); origin=AC['initial_cent']
    ret=100*(d.nav_cent.iloc[-1]/origin-1); ix=100*(d.h00300.iloc[-1]/d.h00300.iloc[0]-1); dd,peak,trough,recovered=drawdown(d.nav_cent)
    fee=o[['commission_cent','transfer_cent','stamp_cent','slippage_cent','dividend_tax_cent']].sum()
    return dict(start=d.index[0],end=d.index[-1],sessions=len(d),final_yuan=d.nav_cent.iloc[-1]/100,return_pct=ret,benchmark_pct=ix,excess_pp=ret-ix,
                price_index_pct=100*(d.price_index.iloc[-1]/d.price_index.iloc[0]-1),max_dd_pct=dd,peak=peak,trough=trough,recovered=recovered,
                benchmark_max_dd_pct=drawdown(d.h00300)[0],exposure_pct=d.exposure_pct.mean(),orders=len(o),filled_orders=int(o.filled.gt(0).sum()),
                rejected=int(o.filled.eq(0).sum()),partially_filled=int((o.filled.gt(0)&(o.filled<o.requested)).sum()),
                frictions_yuan=fee.sum()/100,**{k.replace('_cent','_yuan'):v/100 for k,v in fee.items()},
                gross_dividends_yuan=(0 if e.empty else e.cash_cent.sum()/100),
                turnover_oneway_pct=100*o.gross_cent.sum()/(2*d.nav_cent.mean()),
                below_one_lot=sum(v['state']=='below_one_lot' for v in data['decisions']))


def corporate_evidence(calendar,notices):
    extra=json.loads(EXTRA.read_bytes()) if EXTRA.exists() else {}
    listing={(r['symbol'],r['ex']):r['listing'] for r in extra.get('stock_dates',[])}
    halts={(r['symbol'],d) for r in extra.get('halts',[]) for d in calendar if r['start']<=d<=r['end']}
    if notices:
        path=ROOT/'evidence'/notices/'manifest.json'; note=json.loads(path.read_bytes()); ent=ROOT/'private_runs'/notices/'listing.json'
        if note['status']!='success' or sha(ent)!=note['private_files']['listing.json']: raise ValueError('notices integrity')
        listing.update({(r['symbol'],r['ex']):r['listing'] for r in json.loads(ent.read_bytes())})
        directory=ROOT/'evidence'/note['event_run']; sl=directory/'suspensions.json'; sm=json.loads((directory/'manifest.json').read_bytes())
        if sha(sl)!=sm['public_files']['suspensions.json'] or sha(directory/'manifest.json')!=note['issuer_source']: raise ValueError('suspension source')
        for filename,desc in json.loads(sl.read_bytes()).items():
            f=RAW/filename
            if sha(f)!=desc['sha256']: raise ValueError('changed suspension table')
            for r in json.loads(f.read_bytes())['result']['data']:
                start,end=r['SUSPEND_START_TIME'],r['SUSPEND_END_TIME']
                if not start or not end: continue
                code,exch=r['SECUCODE'].split('.'); symbol=exch.lower()+code
                halts.update((symbol,d) for d in calendar if start<=d+' 09:30:00' and end>=d+' 15:00:00')
    return listing,halts


def run(source,rid,notices=None):
    with recorded(rid,SOURCES+([str(EXTRA.relative_to(ROOT))] if EXTRA.exists() else []),'Three historical years x two stock-selection rules; gross dividends and explicit costs; no final test') as (out,local,m,log):
        m['input_manifest']=check_inputs(source);m['source_run']=source;market=Market()
        listing,halts=corporate_evidence(market.calendar,notices)
        if notices: m['notice_source']=dict(run=notices,sha256=sha(ROOT/'evidence'/notices/'manifest.json'))
        summary=[]; outputs={}; issues=[]
        for year in AC['years']:
            for model in AC['models']:
                try: data=one(market,year,model,listing,halts,execution='legacy_sell_first')
                except ValueError as e:
                    issues.append(dict(year=year,model=model,issue=str(e)));log(f'{year} {model}: {e}');continue
                for k,rows in data.items():
                    bucket=outputs.setdefault(k,[]);bucket.extend(dict(year=year,model=model,**r) for r in rows)
                summary.append(dict(year=year,model=model,**summarize(data)));log(f'{year} {model}: {len(data["days"])} sessions processed')
        if issues:
            pd.DataFrame(issues).to_csv(local/'input-issues.csv',index=False)
            raise ValueError('unresolved held-position evidence; no comparative returns released')
        for k,rows in outputs.items():
            if rows: pd.DataFrame(rows).to_csv(local/(k+'.csv.gz'),index=False,compression={'method':'gzip','compresslevel':3,'mtime':0})
        pd.DataFrame(summary).to_csv(out/'comparison.csv',index=False,float_format='%.9f'); pd.DataFrame(market.extra,columns=['index','discarded_closed_date']).to_csv(out/'index-calendar-filter.csv',index=False)
        reason=pd.DataFrame(outputs['orders']).groupby(['year','model','reason']).size().reset_index(name='orders');reason.to_csv(out/'order-status.csv',index=False)
        m['train_vol_medians']={str(k):float(v) for k,v in market.typical.items()};m['development_accounts']=len(summary)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',required=True);ap.add_argument('--notices');ap.add_argument('--run-id',required=True);args=ap.parse_args();run(args.source,args.run_id,args.notices)
