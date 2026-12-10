"""The prespecified D35 reference account applied to each fully sealed MASTER ensemble."""
import argparse
import json
from functools import partial

import pandas as pd

from a3_listing_event import corroborated_listing
from check_development_account import verify_tables
from issue_formal import format_file
from master_matrix_data import EVID, PLAN, STORE
from master_matrix_fit import atom, digest
from master_matrix_issue import ledger, load_issued
from rebalance_signals import schedule, select_limited
from run_development_account import one, summarize
from run_portfolio_ablation import CFG, load_inputs


def accounts(years):
    parent,market,listing,halts=load_inputs(); listing=corroborated_listing(market,listing,CFG['listing_event']); assert CFG['reference']=={'budget':'dynamic','exits':'cap2'} and CFG['execution']=='prefunded'
    results=[]
    for y in years:
        p=STORE/str(y)/'account'; p.mkdir(exist_ok=True); seal=p/'seal.json';frame,s=load_issued(STORE/str(y)/'issued','full-ensemble')
        if seal.exists():
            v=json.loads(seal.read_bytes());assert v['forecasts']==s['sha256'] and all(digest(p/n)==h for n,h in v['files'].items());results.append(pd.read_csv(p/'metrics.csv',float_precision='round_trip'));continue
        cal=[d for d in market.calendar if d.startswith(str(y))];app=schedule(cal); tag='master'; assert list(frame.date.unique())==cal
        for day,nxt in app.items():
            g=frame[frame.date.eq(day)].sort_values('rank_position');assert list(g.rank_position)==list(range(1,len(g)+1));market.info[tag,day]=(nxt,list(zip(g.symbol,g.rank_position,g.close_yuan)))
        r=one(market,y,tag,listing,halts,partial(select_limited,cap=CFG['ranking_exit_cap']),execution=CFG['execution']); srow=pd.DataFrame([dict(year=y,model=tag,**summarize(r))]);tables={k:pd.DataFrame(v).assign(year=y,model=tag) for k,v in r.items() if v}
        if 'equities' not in tables:tables['equities']=pd.DataFrame(columns=['date','symbol','event','units','cash_cent','due_cent','shares','model','year'])
        vc=verify_tables(*(tables[k] for k in ['days','orders','positions','equities']),srow,prefunded=True);assert len(vc)==1 and vc[0]['max_nav_difference_cent']==0
        for k,df in tables.items():ledger(p/(k+'.csv.gz'),df)
        format_file(srow,p/'metrics.csv');atom(seal,dict(forecasts=s['sha256'],market_parent=parent['market_manifest'],files={n.name:digest(n) for n in p.iterdir() if n.suffix in ('.gz','.csv')},audit=vc));results.append(srow)
    both=pd.concat(results);format_file(both,EVID/'historical-accounts.csv');print(both[['year','final_yuan','return_pct','benchmark_pct','max_dd_pct','orders']].to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--year',type=int,choices=PLAN['years'],action='append');a=p.parse_args();accounts(a.year or PLAN['years'])
