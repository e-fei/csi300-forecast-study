"""Replay the frozen three-head x two-policy experiment on the same development ledger."""
import argparse
import json
from collections import defaultdict
from functools import partial

import numpy as np
import pandas as pd

from account_common import AC, ROOT, recorded
from account_market import Market, check_inputs
from build_lightgbm_labels import checked, save, sealed
from fetch_issuer_halts import CONFIG as HALT_CONFIG, resolve
from fetch_lightgbm_actions import CONFIG, V
from rebalance_signals import schedule, select_limited, select_targets
from run_development_account import EXTRA, SOURCES as ACCOUNT_SOURCES, corporate_evidence, one, summarize

SOURCES=[*ACCOUNT_SOURCES,CONFIG,HALT_CONFIG,'scripts/fetch_issuer_halts.py','scripts/run_revised_lightgbm_account.py','scripts/build_lightgbm_labels.py',
         'scripts/fetch_lightgbm_actions.py','scripts/train_revised_lightgbm.py']
HEADS=tuple(V['selection_heads']); POLICIES=tuple(V['policies'])
LEDGER_KEYS={'days':['date'],'orders':['date','side','symbol'],'positions':['date','symbol'],
             'decisions':['signal_date','symbol'],'equities':['date','event','symbol'],'stale_marks':['date','symbol']}


def blind_table(frame, dates):
    if list(frame.columns)!=['date','next_open','symbol','close',*HEADS]: raise ValueError('input must be decision-only')
    if frame.duplicated(['date','symbol']).any() or set(frame.date)!=set(dates): raise ValueError('duplicate or missing schedule')
    if not np.isfinite(frame[['close',*HEADS]]).all().all() or frame.close.le(0).any(): raise ValueError('unusable price or score')
    if not frame.date.map(dates).equals(frame.next_open): raise ValueError('execution date mismatch')
    info={}
    for head in HEADS:
        ordered=frame.sort_values(['date',head,'symbol'],ascending=[True,False,True]); ordered['rank']=ordered.groupby('date').cumcount()+1
        for d,g in ordered.groupby('date'):
            info[head,d]=(dates[d],list(zip(g.symbol,g['rank'],g.close)))
    return info


def original_replay(outputs,parent,meta):
    checks=[]
    for key,keys in LEDGER_KEYS.items():
        name=key+'.csv.gz'; old=pd.read_csv(checked(ROOT/'private_runs'/parent/name,meta['private_files'][name]),float_precision='round_trip')
        old=old[old.model.eq('lightgbm')].drop(columns='model')
        new=pd.DataFrame(outputs[key]); new=new[new.model.eq('legacy_original')][old.columns]
        for year in V['years']:
            def stable(df): return df[df.year.eq(year)].sort_values(keys).reset_index(drop=True)
            a,b=stable(old),stable(new)
            # Cent and share fields compare exactly; fractional sizing/diagnostic fields are floats.
            for col in a.columns:
                if col.endswith('_cent') and col!='budget_cent' and not np.array_equal(a[col],b[col],equal_nan=True):
                    raise ValueError(f'legacy cents drift: {year}/{key}/{col}')
            pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,atol=1e-8,rtol=0)
            checks.append(dict(year=year,table=key,rows=len(a),same=True))
    return checks


def run(training,rid,issuer_halts=None):
    with recorded(rid,SOURCES+([str(EXTRA.relative_to(ROOT))] if EXTRA.exists() else []),V['scope']) as (out,local,m,log):
        if AC['years']!=V['years'] or (AC['slots'],AC['hold_buffer'])!=(V['top'],V['hold']): raise ValueError('ledger configuration mismatch')
        tm,m['training_manifest']=sealed(training);m['training_run']=training;m['primary']=V['main']
        m['input_manifest']=check_inputs(V['data_parent']);m['data_run']=V['data_parent']
        parent=V['account_parent'];pm,m['original_account_manifest']=sealed(parent)
        _,m['notice_manifest']=sealed(V['notices_parent']);m['notice_run']=V['notices_parent']
        model_mask, _=sealed(AC['parent']); sch=pd.read_csv(checked(ROOT/'evidence'/AC['parent']/'schedule.csv',model_mask['public_outputs']['schedule.csv']))
        info={}
        for y in V['years']:
            file=f'orders-input-{y}.csv.gz';tab=pd.read_csv(checked(ROOT/'private_runs'/training/file,tm['private_files'][file]),float_precision='round_trip')
            ss=sch[sch.year.eq(y)];info.update(blind_table(tab,dict(zip(ss.signal_date,ss.next_open_date))))
        market=Market(decision_inputs=info); listing,halts=corporate_evidence(market.calendar,V['notices_parent'])
        if issuer_halts:
            hm,m['issuer_halts_manifest']=sealed(issuer_halts);m['issuer_halts_run']=issuer_halts
            verified=checked(ROOT/'evidence'/issuer_halts/'verified.json',hm['public_files']['verified.json']);extra=resolve(market,json.loads(verified.read_bytes())['intervals']);halts.update(extra)
            m['additional_confirmed_stock_sessions']=len(extra)
        limited=partial(select_limited,cap=V['turnover_limit']); outputs=defaultdict(list); results=[]; issues=[]; cap_rows=[]
        for y in V['years']:
            dates=schedule([d for d in market.calendar if d[:4]==str(y)])
            if any({d:n for (h,d),(n,_) in info.items() if h==head and d[:4]==str(y)}!=dates for head in HEADS): raise ValueError('off-calendar signal date')
            for head in HEADS:
                for policy in POLICIES:
                    model=head+'_'+policy
                    try: account=one(market,y,head,listing,halts,limited if policy=='limited' else select_targets,execution='legacy_sell_first')
                    except ValueError as e:
                        issues.append(dict(year=y,model=model,issue=str(e)));log(f'{y}/{model}: {e}');continue
                    decisions=pd.DataFrame(account['decisions']);all_dates=pd.Index(dates.keys())
                    groups=decisions.groupby(['signal_date','selection']).size().unstack(fill_value=0).reindex(index=all_dates,columns=['rank_exit','ineligible_exit','keep','add'],fill_value=0)
                    if policy=='limited' and groups.rank_exit.gt(V['turnover_limit']).any(): raise ValueError('too many discretionary exits')
                    cap_rows.extend(groups.rename_axis('signal_date').reset_index().assign(year=y,model=model).to_dict('records'))
                    for k,rows in account.items(): outputs[k].extend(dict(year=y,model=model,**r) for r in rows)
                    results.append(dict(year=y,model=model,**summarize(account)));log(f'{y} {model}: {len(account["days"])} closes')
        if issues:
            save(pd.DataFrame(issues),local/'input-issues.csv');raise ValueError('unresolved account evidence; no comparative returns released')
        checks=original_replay(outputs,parent,pm);save(pd.DataFrame(checks),out/'legacy-replay.csv')
        for k,rows in outputs.items():
            if rows: pd.DataFrame(rows).to_csv(local/(k+'.csv.gz'),index=False,compression={'method':'gzip','compresslevel':3,'mtime':0})
        if len(results)!=len(HEADS)*len(POLICIES)*len(V['years']): raise ValueError('incomplete experiment')
        save(pd.DataFrame(results),out/'comparison.csv');save(pd.DataFrame(cap_rows),out/'policy-decisions.csv');orders=pd.DataFrame(outputs['orders'])
        save(orders.groupby(['year','model','reason']).size().rename('orders').reset_index(),out/'order-status.csv')
        m['development_accounts']=len(results);m['train_vol_medians']={str(k):float(v) for k,v in market.typical.items()};log('Original ledger reproduced, including all daily balances, individual orders and holdings.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training',required=True);p.add_argument('--issuer-halts');p.add_argument('--run-id',required=True);a=p.parse_args();run(a.training,a.run_id,a.issuer_halts)
