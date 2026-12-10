"""Export the historical account's decision-time-only input; carry no future truth to the allocator."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_model_history import C, ROOT, input_sources, sha
from run_tdx_intake import now, write_json


MODELS=('lightgbm','price_head','ridge','momentum20','without_trend','without_risk','without_activity','without_market')
COLS=['date','symbol','close',*[m+'__rank_score' for m in MODELS]]


def select_targets(ordered, held, k=10, buffer=20):
    """Outputs target names, not artificial sales or fills; holdings come from the actual previous ledger."""
    if k<1 or buffer<k or len(ordered)!=len(set(ordered)): raise ValueError('invalid ranking or buffer')
    held=set(held); keep=[s for s in ordered[:buffer] if s in held][:k]
    add=[s for s in ordered[:k] if s not in held][:k-len(keep)]
    return keep,add,sorted(held.difference(keep))


def select_limited(ordered, held, k=10, buffer=20, *, cap=2):
    """Ineligible names must leave; sell the worst `cap` ranked laggards first."""
    held=set(held)
    if k<1 or buffer<k or cap<0 or len(held)>k or len(ordered)!=len(set(ordered)):
        raise ValueError('invalid limited selection')
    ranked_exits=[s for s in reversed(ordered[buffer:]) if s in held][:cap]
    exits=(held-set(ordered))|set(ranked_exits)
    keep=[s for s in ordered if s in held and s not in exits]
    add=[s for s in ordered[:k] if s not in held][:k-len(keep)]
    return keep,add,sorted(exits)


def schedule(days, interval=5):
    if days!=sorted(set(days)): raise ValueError('calendar invalid')
    if not isinstance(interval, int) or interval < 1: raise ValueError('interval must be positive')
    return {days[i]:days[i+1] for i in range(0,len(days)-1,interval)}


def export(parent, rid):
    pub=ROOT/'evidence'/parent; raw=ROOT/'private_runs'/parent; out=pub.with_name(rid); local=raw.with_name(rid)
    if out.exists() or local.exists(): raise ValueError('new run id required')
    out.mkdir(); local.mkdir(); before=json.loads((pub/'manifest.json').read_bytes()); days=input_sources()[0]
    m=dict(run_id=rid,start=now(),parent=parent,parent_manifest_sha256=sha(pub/'manifest.json'),device='CPU',rng=None,
           source_sha256=sha(Path(__file__)),schedule='first session then every fifth session, separately in each validation account; next open',
           command=f'python scripts/rebalance_signals.py {parent} --run-id {rid}',scope='signals only; no execution, no account returns')
    try:
        years=[]; example=[]; ledger_dates=[]; signals=0
        for yr in C['validation_years']:
            key=f'issued/{yr}.csv.gz'; ktop=f'top10/{yr}.csv.gz'
            if any(sha(raw/k)!=before['private_sha256'][k] for k in (key,ktop)): raise ValueError('input changed')
            pred=pd.read_csv(raw/key,usecols=COLS); expected=pd.read_csv(raw/ktop); cal=[d for d in days if d.startswith(str(yr))]
            appointments=schedule(cal)
            if sorted(pred.date.unique())!=cal: raise ValueError('an exchange day has no signals')
            week=pred[pred.date.isin(appointments)].copy(); results=[]
            for model in MODELS:
                score=model+'__rank_score'; ordered=week[['date','symbol','close',score]].sort_values(['date',score,'symbol'],ascending=[True,False,True]);
                ordered['rank']=ordered.groupby('date').cumcount()+1; ordered['next_open_date']=ordered.date.map(appointments)
                ordered=ordered.rename(columns={'date':'signal_date','close':'signal_close_yuan',score:'score'}).assign(model=model)
                ref=expected[expected.model.eq(model)&expected.date.isin(appointments)].sort_values(['date','position'])
                if not np.array_equal(ref.symbol.to_numpy(),ordered[ordered['rank'].le(C['top_k'])].symbol.to_numpy()): raise ValueError('weekly list drift')
                results.append(ordered[['signal_date','next_open_date','model','symbol','rank','score','signal_close_yuan']]); signals+=len(ordered)
                if model=='lightgbm':
                    first=ordered[ordered.signal_date.eq(cal[0])]; keep,add,exit_=select_targets(first.symbol.tolist(),[])
                    if keep or exit_: raise AssertionError('initial holdings must be empty')
                    example+=first[first.symbol.isin(add)].to_dict('records')
            final=pd.concat(results,ignore_index=True)
            final.to_csv(local/f'{yr}-ranked-signals.csv.gz',index=False,float_format='%.12g',compression={'method':'gzip','compresslevel':2,'mtime':0})
            for sig,exe in appointments.items(): ledger_dates.append(dict(year=yr,signal_date=sig,next_open_date=exe,eligible=int((week.date==sig).sum())))
            years.append(dict(year=yr,signal_dates=len(appointments),first_signal=cal[0],first_next_open=appointments[cal[0]],last_signal=list(appointments)[-1],
                              last_next_open=list(appointments.values())[-1],models=len(MODELS),stock_date_rows_per_model=len(week)))
        pd.DataFrame(example).to_csv(local/'first-targets.csv',index=False); pd.DataFrame(years).to_csv(out/'summary.csv',index=False)
        pd.DataFrame(ledger_dates).to_csv(out/'schedule.csv',index=False); m.update(status='success',exit=0,decision_dates=len(ledger_dates),rows_all_methods=signals)
    except Exception as e: m.update(status='failed',exit=1,error=repr(e)); raise
    finally:
        m['public_outputs']={p.name:sha(p) for p in out.iterdir()}; m['private_outputs']={p.name:sha(p) for p in local.iterdir()}; m['end']=now(); write_json(out/'manifest.json',m)
    print(f"{len(ledger_dates)} rebalance dates, {len(MODELS)} alternatives, {signals:,} decision-time rows")


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('parent'); ap.add_argument('--run-id',required=True); a=ap.parse_args()
    if not all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',s) for s in (a.parent,a.run_id)): ap.error('invalid run id')
    export(a.parent,a.run_id)
