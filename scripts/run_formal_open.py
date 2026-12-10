"""Place the three fixed first-close plans, execute them at the next opening, and reconcile each cent."""
import argparse
from fractions import Fraction
from functools import partial
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd

from account_common import AC, ROOT, recorded
from account_ledger import PrefundedBook, reserve_orders
from account_market import OpeningQuote
from build_lightgbm_labels import checked, save, sealed
from formal_market import CONFIG, EX, F, coverage, index_total, parent, projection, sources
from issue_formal import CODE as ISSUE_CODE
from plot_development import BLUE, GRAY, INK, LINE, MUTED, TEAL, Fig
from portfolio_policies import budget_fraction
from rebalance_signals import select_limited
from run_development_account import SOURCES, plan

CODE=[*ISSUE_CODE,*SOURCES,CONFIG,'scripts/run_formal_open.py','scripts/formal_market.py','scripts/stage_rq_bundle.py',
      'scripts/portfolio_policies.py','scripts/plot_development.py','tests/test_formal_open.py']


def at_open(q):
    # Only these fields exist in the execution view. Whole-day volume and the closing print are never passed in.
    if q.halt or q.tdx_open<=0: return None,None
    quote=OpeningQuote(int(q.tdx_open))
    return quote, (int(q.rq_open),0,0,int(q.hi),int(q.lo)) if q.hi>q.lo>0 else None


def halfup(value):
    f=Fraction(value);return (2*f.numerator+f.denominator)//(2*f.denominator)


def independently_check(orders,decisions,first,opening):
    cash=10000000; shares={}; total_fees=0; reserved=0
    targets={r['symbol']:r for r in decisions}; placed={o['symbol'] for o in orders}
    if {s for s,r in targets.items() if r.get('submitted',0)}!=placed: raise ValueError('submitted order set changed')
    for o in orders:
        s=o['symbol']; row=targets[s]; quote=opening.loc[s]; n=o['requested'];cap=(11*int(first.at[s,'tdx_close'])+9)//10
        if not(o['signal_date']==F['cutoff'] and o['date']=='2025-10-13' and n==row['submitted'] and n>0 and n%100==0 and o['buy_cap_cent']==cap):raise ValueError('prior-night order mismatch')
        def charge(g): return (max(500,halfup(Fraction(3*g,10000))),halfup(Fraction(g,100000)),halfup(Fraction(g,2000))) if g else (0,0,0)
        g=n*cap;reserved+=g+sum(charge(g)); amount=0
        if (quote.member and not quote.halt and 0<quote.tdx_open==quote.rq_open<=cap and 0<quote.lo<=quote.rq_open<quote.hi):amount=n
        if amount!=o['filled'] or s in shares: raise ValueError('independent opening fill')
        gross=amount*int(quote.rq_open); cs,tr,sl=charge(gross)
        if (gross,cs,tr,sl,0,0)!=(o['gross_cent'],o['commission_cent'],o['transfer_cent'],o['slippage_cent'],o['stamp_cent'],o['dividend_tax_cent']):raise ValueError('independent fees')
        cash-=gross+cs+tr+sl; total_fees+=cs+tr+sl
        if amount:shares[s]=amount
        if o['cash_after_cent']!=cash or o['shares_after']!=amount: raise ValueError('independent cash/units')
    if cash<0 or reserved>10000000 or len(shares)>10: raise ValueError('overcommitted capital')
    return cash,shares,total_fees


def render(tab,rid,dest):
    d=tab;f=Fig('正式测试   /   数据与成交','哪些股票日能核实开盘交易条件？',f'{d.date.iloc[0]} 至 {d.date.iloc[-1]}　·　只计当日沪深 300 主板成分；单位：只股票。',530)
    mx=int(d.member.max());lo=max(0,int(d.bands.min())-4);hi=mx+3
    x=lambda i:98+1050*i/(len(d)-1);y=lambda v:367-150*(v-lo)/max(hi-lo,1)
    f.key(60,177,'当日主板成分',GRAY);f.key(318,177,'非停牌且有可用上下限',TEAL)
    step=max(1,(hi-lo)//4)
    for n in range(lo,hi+1,step):f.line(95,y(n),1150,y(n),LINE);f.text(82,y(n)+4,str(n),13,MUTED,anchor='end')
    f.poly([(x(i),y(v)) for i,v in enumerate(d.member)],GRAY,3);f.poly([(x(i),y(v)) for i,v in enumerate(d.bands)],TEAL,2)
    for i in [0,len(d)//2,len(d)-1]:f.text(x(i),401,d.date.iloc[i],14,MUTED,anchor='middle')
    f.line(42,434,1198,434);f.text(43,463,'人数差异按停牌和缺数据分别入表；有上下限不等于一定成交。',16,INK)
    f.text(43,496,rid+'  |  行情覆盖图，不表示利润或回撤；费用不适用。',13,MUTED)
    dest.write_text('\n'.join([*f.svg,'</g>','</svg>'])+'\n')


def run(rid):
    with recorded(rid,CODE,'Formal intake and first auction, no formal investment-period performance') as (out,local,m,log):
        sm,sp=parent('opening_run','opening_manifest');parent('signals_run','signals_manifest'); train,hh=sealed(F['train_run'])
        if hh!=F['train_manifest_sha256'] or AC['initial_cent']!=EX['initial_cash_cent'] or AC['slippage_bp']!=EX['single_side_slip_bp']:raise ValueError('trading configuration')
        cal,inv,pool,roster_log=sources();signal,nxt=cal[:2];matrix=projection(cal,pool);cov,duplicates=coverage(matrix)
        if cov.date.tolist()!=cal or (cov.bands<=0).any():raise ValueError('no usable session coverage')
        first=matrix[matrix.date.eq(signal)].set_index('symbol');opening=matrix[matrix.date.eq(nxt)].set_index('symbol')
        pred=pd.read_csv(checked(sp/'issued.csv.gz',sm['private_files']['issued.csv.gz']),float_precision='round_trip')
        # Sizing uses only the trailing index through signal, never the next open or the day's later close.
        levels=index_total(inv,cal).loc[:signal]; vol=levels.pct_change(fill_method=None).iloc[-20:].std(ddof=0)
        frac=budget_fraction(train['risk_median_20d'],vol);all_orders=[]; all_dec=[]; totals=[]
        for strategy in F['rank']:
            ranked=pred.sort_values(strategy+'_rank');book=PrefundedBook()
            market=SimpleNamespace(info={(strategy,signal):(nxt,list(zip(ranked.symbol,ranked[strategy+'_rank'],ranked.close)))},pool={signal:pool[signal]},
                bars={s:{signal:SimpleNamespace(close=int(first.at[s,'tdx_close']))} for s in ranked.symbol},fraction=lambda _y,_d:frac)
            prior,dec,date=plan(market,book,2025,strategy,signal,partial(select_limited,cap=EX['ranking_exit_cap']));notes={}
            pending=reserve_orders(prior,dict(first.tdx_close),book.cash,book.holds(),date,notes)
            for r in dec:r.update(notes.get(r['symbol'],dict(submitted=0,reservation=r['state'])))
            for o in pending:
                q=opening.loc[o['symbol'],['halt','tdx_open','rq_open','hi','lo','member']]; op,band=at_open(q)
                trade=book.transact(date,o,op,band,bool(q.member));all_orders.append(dict(**trade,model=strategy))
            batch=[o for o in all_orders if o['model']==strategy];cash,positions,fees=independently_check(batch,dec,first,opening)
            if cash!=book.cash or positions!=book.holds():raise ValueError('ledger not reconciled')
            all_dec.extend(dict(**v,model=strategy) for v in dec)
            totals.append(dict(model=strategy,signal_date=signal,opening_date=date,targets=len(dec),below_one_lot=sum(r['state']=='below_one_lot' for r in dec),
                placed=len(batch),filled=sum(o['filled']>0 for o in batch),shares=sum(positions.values()),cash_after_open_yuan=cash/100,
                purchases_yuan=sum(o['gross_cent'] for o in batch)/100,opening_cost_yuan=fees/100))
        save(matrix,local/'quote-projection.csv.gz');save(pd.DataFrame(all_dec),local/'opening-plans.csv.gz');save(pd.DataFrame(all_orders),local/'opening-orders.csv.gz')
        save(pd.DataFrame(totals),out/'first-auction.csv');save(cov,out/'coverage.csv');render(cov,rid,out/'coverage.svg')
        m.update(years=[2025,2026],seed=train['seed'],opening_parent=EX['opening_manifest'],signals_parent=EX['signals_manifest'],risk_fraction=float(frac),
            roster=roster_log,rq_inventory=EX['rq_inventory'],versions=dict(h5py=h5py.__version__,pandas=pd.__version__,numpy=np.__version__),
            scope_dates=[cal[0],cal[-1]],execution_dates=[nxt],names_including_removed=int(matrix.symbol.nunique()),
            old_comparable_sessions=int(cov.old_band_comparable.gt(0).sum()),coverage_totals={c:int(cov[c].sum()) for c in cov.columns if c!='date'},
            old_source_identical_duplicates_collapsed=duplicates,independently_reconciled_cash_difference_cent=0,order_count=len(all_orders),full_performance_calculated=False)
        log(f'{len(cal)} sessions projected; three first auctions processed and independently reconciled. No investment-period returns opened.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);run(p.parse_args().run_id)
