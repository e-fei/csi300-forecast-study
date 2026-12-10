"""Stage only training-bridge implementation notices and the one missing overlap name's raw quotes."""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode

from fetch_account_data import ENDPOINTS
from fetch_tdx_intake import ROOT, sha
from historical_gap_quotes import FIELDS, URL, prices
from run_tdx_intake import write_json

CUTOFF='2025-10-10'
CACHE=ROOT/'data/raw/cutoff-fit-v1'
GAP='sh600837'


def materialize(name,url,query,fetch):
    path=CACHE/name
    if not path.exists():
        if not fetch: raise FileNotFoundError(name)
        wire=subprocess.check_output(['curl','--compressed','-fsSL','--retry','1','--max-time','45','--connect-timeout','8',url+'?'+urlencode(query)])
        doc=json.loads(wire)
        if not (doc.get('success') is True or doc.get('rc')==0): raise ValueError(f'{name}: invalid response')
        t=path.with_suffix('.part');t.write_bytes(wire);t.replace(path)
    return json.loads(path.read_bytes()),dict(url=url,query=query,sha256=sha(path))


def pages(kind,fetch):
    url,table,fields=ENDPOINTS[kind]; params=dict(reportName=table,columns=fields,filter=f"(EQUITY_RECORD_DATE>='2025-01-01')(EQUITY_RECORD_DATE<='{CUTOFF}')",
                                                sortColumns='SECUCODE,EQUITY_RECORD_DATE',sortTypes='1,1',pageSize=500)
    inv={};rows=[];i=1
    while True:
        name=f'{kind}-2025-{i}.json';doc,inv[name]=materialize(name,url,{**params,'pageNumber':i},fetch)
        r=doc['result'];count,pages=int(r['count']),int(r['pages'])
        if i==1: expected=count,pages
        if expected!=(count,pages): raise ValueError('changed or incomplete pages: '+kind)
        rows.extend(r['data'])
        if i==pages: break
        i+=1
    if len(rows)!=count or len({tuple(row.get(k) for k in fields.split(',')) for row in rows})!=count: raise ValueError('duplicate/truncated notices: '+kind)
    if any(not '2025-01-01'<=r['EQUITY_RECORD_DATE'][:10]<=CUTOFF for r in rows): raise ValueError('out of training window')
    return inv


def inputs(fetch=False):
    CACHE.mkdir(exist_ok=True);sources={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for block in pool.map(lambda k:pages(k,fetch),ENDPOINTS): sources.update(block)
    q=dict(secid='1.600837',klt=101,fqt=0,beg='20241201',end=CUTOFF.replace('-',''),lmt=10000,fields1='f1,f2,f3,f4',fields2=FIELDS)
    doc,sources['haitong-bridge.json']=materialize('haitong-bridge.json',URL,q,fetch);stock=doc['data']
    if (stock['code'],stock['market'],stock['decimal'])!=(GAP[2:],1,2): raise ValueError('gap quote identity')
    rows=stock['klines']; dates=[r.split(',',1)[0] for r in rows]
    if not dates or dates!=sorted(set(dates)) or not ('2024-12-01'<=dates[0]<=dates[-1]<=CUTOFF): raise ValueError('unexpected gap quote date')
    for row in rows: prices(row)
    lock=CACHE/'inventory.json'
    if lock.exists():
        if json.loads(lock.read_bytes())!=sources: raise ValueError('training-bridge source drift')
    else: write_json(lock,sources)
    return sources,rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fetch',action='store_true');a=p.parse_args();sources,rows=inputs(a.fetch)
    print(f'{len(sources)} training-only source files; {len(rows)} gap-name quotes; inventory SHA-256 {sha(CACHE/"inventory.json")}')
