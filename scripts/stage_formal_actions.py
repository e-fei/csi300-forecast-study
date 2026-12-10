"""Acquire implemented cash/share distribution events for the formal window, without reading rankings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
import subprocess
from urllib.parse import urlencode

from fetch_account_data import ENDPOINTS
from fetch_tdx_intake import ROOT, sha
from formal_market import F, main_names, sources
from run_tdx_intake import write_json

CACHE=ROOT/'data/raw/formal-inputs-v1/actions'; LOCK=CACHE/'inventory.json'


def get(path,url,fetch,pdf=False):
    if not path.exists():
        if not fetch:raise FileNotFoundError(path)
        tmp=path.with_suffix('.part');subprocess.run(['curl','-fsSL','--compressed','--connect-timeout','8','--max-time','45','--retry','1','-o',str(tmp),url],check=True)
        if pdf:
            if not tmp.read_bytes().startswith(b'%PDF-'):raise ValueError('non-PDF announcement '+path.name)
        elif json.loads(tmp.read_bytes()).get('success') is not True:raise ValueError('invalid response '+path.name)
        tmp.rename(path)
    return dict(url=url,sha256=sha(path))


def collect(fetch=False):
    CACHE.mkdir(exist_ok=True); _,_,pools,_=sources();names={s[2:] for group in pools.values() for s in main_names(group)}
    def pages(kind):
        endpoint,table,cols=ENDPOINTS[kind]; inv={}; rows=[]; i=1
        while True:
            query=dict(reportName=table,columns=cols,filter=f"(EQUITY_RECORD_DATE>='{F['cutoff']}')(EQUITY_RECORD_DATE<='{F['end']}')",
                       sortColumns='SECUCODE,EQUITY_RECORD_DATE',sortTypes='1,1',pageSize=500,pageNumber=i)
            name=f'{kind}-{i:02d}.json';inv[name]=get(CACHE/name,endpoint+'?'+urlencode(query),fetch);result=json.loads((CACHE/name).read_bytes())['result']
            n,p=int(result['count']),int(result['pages']);rows.extend(result['data'])
            if i==1:extent=n,p
            if extent!=(n,p):raise ValueError('release changed during pagination')
            if i==p:break
            i+=1
        if len(rows)!=n or len({tuple(r[k] for k in cols.split(',')) for r in rows})!=n:raise ValueError('duplicate/truncated implementation pages')
        if any(not F['cutoff']<=r['EQUITY_RECORD_DATE'][:10]<=F['end'] for r in rows):raise ValueError('wrong register date')
        return inv,[r for r in rows if r['SECUCODE'][:6] in names]
    with ThreadPoolExecutor(max_workers=2) as workers: (first,ratios),(second,pays)=workers.map(pages,('ratios','payments'))
    refs=sorted({r['INFO_CODE'] for r in pays if r['ASSIGN_PROGRESS']=='实施方案' and re.search('[转送]',r.get('IMPL_PLAN_PROFILE') or '') and r['INFO_CODE']})
    def pdf(ref):
        if not re.fullmatch(r'AN[0-9]+',ref): raise ValueError('invalid notice ID')
        name=ref+'.pdf';return name,get(CACHE/name,'https://pdf.dfcfw.com/pdf/H2_'+ref+'_1.pdf',fetch,True)
    with ThreadPoolExecutor(max_workers=3) as workers: pdfs=dict(workers.map(pdf,refs))
    files={**first,**second,**pdfs}
    if LOCK.exists() and json.loads(LOCK.read_bytes())!=files:raise ValueError('changed corporate event snapshot')
    if not LOCK.exists():write_json(LOCK,files)
    return ratios,pays,files


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fetch',action='store_true');r,b,files=collect(p.parse_args().fetch)
    print(f'{len(r)} ratio rows, {len(b)} payment rows in the stock pool; {sum(k.endswith(".pdf") for k in files)} issuer documents, inventory {sha(LOCK)}.')
