"""Independent cash/units verifier. Does not import the execution, market or fee implementation."""
import argparse
import calendar
import json
import re
import subprocess
import sys
from collections import defaultdict
from fractions import Fraction as F

import pandas as pd

from account_common import AC, RAW, ROOT, recorded, sha, write_json


def rnd(v):
    v=F(v); return (2*v.numerator+v.denominator)//(2*v.denominator)


def issue_inputs(folder=RAW):
    events={}; pay={}
    for path in sorted(folder.glob('ratios-*.json')):
        for r in json.loads(path.read_bytes())['result']['data']:
            code,x=r['SECUCODE'].split('.'); key=(x.lower()+code,r['EQUITY_RECORD_DATE'][:10]);events[key]=tuple(F(str(r[k] or 0))/10 for k in ('PRETAX_BONUS_RMB','BONUS_RATIO','IT_RATIO'))
    for path in sorted(folder.glob('payments-*.json')):
        for r in json.loads(path.read_bytes())['result']['data']:
            if not r['EX_DIVIDEND_DATE'] or r['ASSIGN_PROGRESS']!='实施方案': continue
            code,x=r['SECUCODE'].split('.');key=x.lower()+code,r['EQUITY_RECORD_DATE'][:10];pay[key]=(r['EX_DIVIDEND_DATE'][:10],(r['PAY_CASH_DATE'] or '')[:10])
            if key not in events and (mat:=re.fullmatch(r'10派([\d.]+)元(?:\(含税\))?',r['IMPL_PLAN_PROFILE'] or '')): events[key]=(F(mat[1])/10,F(0),F(0))
    return events,pay


def verify(run):
    root=ROOT/'private_runs'/run; meta=json.loads((ROOT/'evidence'/run/'manifest.json').read_bytes())
    if meta['status']!='success' or sha(ROOT/'evidence'/run/'comparison.csv')!=meta['public_files']['comparison.csv']: raise ValueError('unsealed account results')
    for name,digest in meta['private_files'].items():
        if sha(root/name)!=digest: raise ValueError('changed original file: '+name)
    daydf=pd.read_csv(root/'days.csv.gz'); trades=pd.read_csv(root/'orders.csv.gz'); positions=pd.read_csv(root/'positions.csv.gz'); equities=pd.read_csv(root/'equities.csv.gz')
    metrics=pd.read_csv(ROOT/'evidence'/run/'comparison.csv')
    if 'source_run' in metrics:
        # Corrected comparisons can also display unchanged controls held in their original run.
        metrics=metrics.loc[metrics.source_run.eq(run)]
    if 'multiplier' in metrics and 'scenarios' in meta:
        scenarios={s[0]:(s[1],s[2]) for s in meta['scenarios']}
        assert all(scenarios[m.scenario]==(m.interval,m.multiplier) for m in metrics.itertuples())
        audits=[]
        for scale,group in metrics.groupby('multiplier'):
            accounts=set(group.account)
            subset=[f.loc[f.account.isin(accounts)] for f in (daydf,trades,positions,equities)]
            assert all(f.multiplier.eq(scale).all() for f in subset)
            audits.extend(verify_tables(*subset,group,prefunded=True,group_key='account',commission_slippage_multiplier=int(scale)))
        return audits
    return verify_tables(daydf,trades,positions,equities,metrics,prefunded=meta.get('execution')=='prefunded',
                         group_key=meta.get('account_group','year'))


def benchmark_at(code,date):
    data=json.loads((RAW/f'idx-{code}-{date[:4]}.json').read_bytes())['data']
    rows=[r for r in data if r['tradeDate']==date.replace('-','') and r['indexCode']==code]
    if len(rows)!=1: raise ValueError(f'nonunique or missing {code} close: {date}')
    return float(rows[0]['close'])


def verify_tables(daydf,trades,positions,equities,metrics,*,prefunded=False,group_key='year',market_inputs=None,commission_slippage_multiplier=1):
    if not __debug__: raise RuntimeError('cash/units audit requires assertions')
    if commission_slippage_multiplier not in (1, 2): raise ValueError('unsupported cost scenario')
    def discretionary_fees(gross):
        scale = commission_slippage_multiplier
        commission = max(500 * scale, rnd(F(3 * scale * gross, 10000)))
        return commission, rnd(F(scale * gross, 2000))
    if group_key not in ('year','account'): raise ValueError('invalid account key')
    if market_inputs is None:
        external=pd.read_csv(RAW/'daily-trading.csv.gz');external['symbol']=external.code.str[-2:].str.lower()+external.code.str[:6]
        quotes={(r.symbol,r.date):(round(100*r.open),round(100*r.close),r.high_limit,r.low_limit) for r in external.itertuples()}
        rates,payment=issue_inputs();level=benchmark_at
        def in_pool(s,d): return s[2:] in {q['stockCode'] for q in json.loads((RAW/f'pcf-{d}.json').read_bytes())['data']['stockResponseList']}
    else: quotes,rates,payment,in_pool,level=market_inputs
    results=[];metrics=metrics.set_index([group_key,'model'],verify_integrity=True)
    assert set(metrics.index)==set(daydf.groupby([group_key,'model']).groups)
    for (account,model),days in daydf.groupby([group_key,'model']):
        assert list(days.date)==sorted(set(days.date))
        pick=lambda f: f[(f[group_key]==account)&(f.model==model)]
        order_by={k:list(g.itertuples()) for k,g in pick(trades).groupby('date')}; rights_by={k:list(g.itertuples()) for k,g in pick(equities).groupby('date')}; pos_by={k:dict(zip(g.symbol,g.shares)) for k,g in pick(positions).groupby('date')}
        units=defaultdict(int);lots=defaultdict(list);cash=10000000;due=0;claim={};marks={};max_nav_error=0;checked=0;prev_day=None;numfees=0;series=[]
        session_set=set(days.date)
        assert set(order_by)|set(pos_by)|set(rights_by)<=session_set
        assert days.cash_cent.iloc[0]==10000000 and days.nav_cent.iloc[0]==10000000
        for row in days.itertuples():
            date=row.date;actions=rights_by.get(date,[]);change={}
            if prefunded:
                buys=[o for o in order_by.get(date,[]) if o.side=='buy']; prior_names={s for s,n in units.items() if n}
                reserve=0
                for o in buys:
                    cap=int(o.buy_cap_cent); assert cap>0 and o.requested%100==0
                    gross=cap*o.requested
                    commission, slip = discretionary_fees(gross)
                    reserve+=gross+commission+rnd(F(gross,50000 if date<'2022-04-29' else 100000))+slip
                    assert not o.filled or o.open_cent<=cap
                assert reserve<=cash and len(prior_names|{o.symbol for o in buys})<=10, (date,'prior cash/slots')
            for ev in (e for e in actions if e.event=='ex'):
                s=ev.symbol;record,owned,expected_ex,expected_pay=claim[s]; assert date==expected_ex and ev.units==owned
                c,b,k=rates[s,record];credit=rnd(c*100*owned);extra=owned*(b+k)
                assert credit==ev.due_cent and extra==ev.shares;due+=credit;change[s]=(c,b+k)
                for lot in lots[s]: lot[2]+=100*(c+b)
                if extra: lots[s].append([date,int(extra),F(0)]);units[s]+=int(extra)
            for o in order_by.get(date,[]):
                assert o.signal_date==prev_day and 0<=o.filled<=o.requested
                n=o.filled;s=o.symbol; gross=o.gross_cent; tax=F(0)
                if n:
                    opening,_,hi,lo=quotes[s,date];assert n*opening==gross and opening==o.open_cent
                    assert (opening<round(hi*100) and in_pool(s,date)) if o.side=='buy' else opening>round(lo*100)
                    if o.side=='buy':
                        assert n%100==0;lots[s].append([date,n,F(0)]); units[s]+=n
                    else:
                        left=n
                        for lot in lots[s]:
                            q=min(left,lot[1]);left-=q;lot[1]-=q;start=pd.Timestamp(lot[0]);sell=pd.Timestamp(date)
                            tax+=q*lot[2]*(F(1,5) if sell<=start+pd.DateOffset(months=1) else F(1,10) if sell<=start+pd.DateOffset(years=1) else 0)
                            if not left: break
                        assert left==0;lots[s]=[l for l in lots[s] if l[1]];units[s]-=n
                else: assert gross==0
                cs,sl=discretionary_fees(gross) if n else (0,0)
                tr=rnd(F(gross,50000 if date<'2022-04-29' else 100000));st=rnd(F(gross,1000 if date<'2023-08-28' else 2000)) if o.side=='sell' else 0
                assert (cs,tr,st,sl,rnd(tax))==(o.commission_cent,o.transfer_cent,o.stamp_cent,o.slippage_cent,o.dividend_tax_cent)
                cost=cs+tr+st+sl+rnd(tax);numfees+=cost;cash+=(gross if o.side=='sell' else -gross)-cost
                assert cash==o.cash_after_cent and units[s]==o.shares_after and cash>=0;checked+=1
            for ev in (e for e in actions if e.event=='pay'):
                rec,n,_,pday=claim[ev.symbol];assert date==pday and ev.cash_cent==rnd(n*rates[ev.symbol,rec][0]*100);cash+=ev.cash_cent;due-=ev.cash_cent
            for ev in (e for e in actions if e.event=='record'):
                assert units[ev.symbol]==ev.units;claim[ev.symbol]=(date,ev.units,*payment[ev.symbol,date])
            held={s:n for s,n in units.items() if n};assert held==pos_by.get(date,{})
            for s in held:
                if (s,date) in quotes: marks[s]=quotes[s,date][1]
                elif s in change: c,stock=change[s];marks[s]=rnd((marks[s]-100*c)/(1+stock))
            market=sum(n*marks[s] for s,n in held.items());nav=cash+market+due;delta=abs(nav-row.nav_cent);max_nav_error=max(delta,max_nav_error)
            assert (cash,due,market,nav)==(row.cash_cent,row.receivable_cent,row.stock_cent,row.nav_cent),(account,model,date)
            series.append(nav);prev_day=date
        high=0; worst=F(0)
        for nav in series: high=max(high,nav);worst=max(worst,1-F(nav,high))
        m=metrics.loc[account,model];assert (m.start,m.end)==(days.date.iloc[0],days.date.iloc[-1]);assert abs(100*float(worst)-m.max_dd_pct)<1e-8 and round(m.final_yuan*100)==series[-1] and numfees==round(m.frictions_yuan*100)
        benchmark=100*(level('H00300',m.end)/level('H00300',m.start)-1);excess=100*(series[-1]/series[0]-1)-benchmark
        assert abs(benchmark-m.benchmark_pct)<1e-8 and abs(excess-m.excess_pp)<1e-8
        results.append({group_key:int(account) if group_key=='year' else account,**dict(model=str(model),days=len(series),orders=int(checked),ex_events=sum(e.event=='ex' for v in rights_by.values() for e in v),final_cent=int(series[-1]),frictions_cent=int(numfees),max_nav_difference_cent=int(max_nav_error),drawdown_pct=100*float(worst))})
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('parent');parser.add_argument('--run-id',required=True);a=parser.parse_args()
    if not __debug__: raise RuntimeError('assertions must be on')
    with recorded(a.run_id,['scripts/check_development_account.py',*[str(p.relative_to(ROOT)) for p in sorted((ROOT/'tests').glob('test_*.py'))]],'Independent replay, using rational fee arithmetic and second-source marks') as (out,local,m,log):
        rows=verify(a.parent);pd.DataFrame(rows).to_csv(out/'reconciliation.csv',index=False);m['parent']=a.parent;m['account_manifest']=sha(ROOT/'evidence'/a.parent/'manifest.json')
        p=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=ROOT,capture_output=True,text=True);(out/'tests.log').write_text(p.stdout+p.stderr);p.check_returncode()
        log(f'{len(rows)} accounts, {sum(r["days"] for r in rows)} closes, {sum(r["orders"] for r in rows)} orders verified; all tests passed')
