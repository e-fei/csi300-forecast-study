"""Freeze whole-market record-date action pages for the pre-2022 training period."""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from account_common import ROOT, recorded, sha, write_json
from fetch_account_data import ENDPOINTS

CONFIG = 'configs/lightgbm-revision-v1.json'
V = json.loads((ROOT / CONFIG).read_bytes())
CACHE = ROOT / 'data/raw/lightgbm-actions-v1'


def collect(kind, year, fetch):
    url, table, fields = ENDPOINTS[kind]
    params = dict(reportName=table, columns=fields, filter=f"(EQUITY_RECORD_DATE>='{year}-01-01')(EQUITY_RECORD_DATE<='{year}-12-31')",
                  sortColumns='SECUCODE,EQUITY_RECORD_DATE', sortTypes='1,1', pageSize=500)
    sources, rows = {}, []; i = 1
    while True:
        name = f'{kind}-{year}-{i}.json'; f = CACHE / name; query = dict(**params,pageNumber=i)
        if not f.exists():
            if not fetch: raise FileNotFoundError(f)
            args = ['curl','-fsSLG','--compressed','--retry','1','--connect-timeout','6','--max-time','35']
            for k,v in query.items(): args.extend(['--data-urlencode',f'{k}={v}'])
            blob = subprocess.check_output([*args,url]); doc = json.loads(blob)
            if not doc.get('success') or not doc.get('result',{}).get('data'): raise ValueError('invalid response '+name)
            tmp = f.with_suffix('.part'); tmp.write_bytes(blob); tmp.replace(f)
        response = json.loads(f.read_bytes())['result']; n, pages = int(response['count']),int(response['pages'])
        if i==1: total, last = n,pages
        if (n,pages)!=(total,last): raise ValueError('pagination changed')
        rows.extend(response['data']); sources[name] = dict(url=url,query=query,sha256=sha(f))
        if i==last: break
        i+=1
    if len(rows)!=total or any(not str(r['EQUITY_RECORD_DATE']).startswith(str(year)) for r in rows): raise ValueError('incomplete year')
    keys = [tuple(r.get(k) for k in fields.split(',')) for r in rows]
    if len(set(keys))!=len(keys): raise ValueError('duplicate pages or rows: '+kind+str(year))
    return sources,dict(year=year,source=kind,rows=total,pages=last)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--fetch',action='store_true');a.add_argument('--run-id',required=True);args=a.parse_args()
    with recorded(args.run_id,[CONFIG,'scripts/fetch_lightgbm_actions.py','scripts/fetch_account_data.py'],'All-market historical corporate actions; 2018-2021 only') as (out,private,m,log):
        CACHE.mkdir(parents=True,exist_ok=True); bundle={}; counts=[]
        with ThreadPoolExecutor(max_workers=3) as ex:
            jobs=[ex.submit(collect,k,y,args.fetch) for y in V['history_years'] for k in ENDPOINTS]
            for job in jobs:
                src,row=job.result();bundle.update(src);counts.append(row);log(str(row))
        write_json(out/'sources.json',bundle);pd.DataFrame(counts).to_csv(out/'coverage.csv',index=False);m['files']=len(bundle);m['requested_years']=V['history_years']
