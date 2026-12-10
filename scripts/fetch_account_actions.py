"""Supplementary public data, selected entirely from public market sources, not project rankings."""
import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

from account_common import RAW, recorded, sha, write_json
from fetch_account_data import wire


def collect(fetch,log):
    # Public universe: every stock in any historical 510330 PCF. No orders/predictions are inputs.
    basket={q['stockCode'] for p in RAW.glob('pcf-*.json') for q in json.loads(p.read_bytes())['data']['stockResponseList']}
    events=[r for p in RAW.glob('payments-*.json') for r in json.loads(p.read_bytes())['result']['data']]
    refs=sorted({r['INFO_CODE'] for r in events if r['SECUCODE'][:6] in basket and re.search(r'[转送]',r.get('IMPL_PLAN_PROFILE') or '') and r.get('INFO_CODE')})
    folder=RAW/'market-notices'; folder.mkdir(exist_ok=True); documents={}
    def get_pdf(ref):
        if not re.fullmatch(r'AN[0-9]+',ref): raise ValueError('invalid public notice id')
        file=folder/(ref+'.pdf'); url=f'https://pdf.dfcfw.com/pdf/H2_{ref}_1.pdf'
        if not file.exists() and fetch:
            temp=file.with_suffix('.part'); subprocess.run(['curl','-fLsS','--retry','1','--connect-timeout','8','--max-time','50','-o',str(temp),url],check=True)
            if not temp.read_bytes().startswith(b'%PDF'): raise ValueError('not a PDF '+ref)
            temp.replace(file)
        return ref,dict(url=url,sha256=sha(file))
    with ThreadPoolExecutor(max_workers=3) as pool: documents=dict(pool.map(get_pdf,refs))
    log(f'{len(documents)} issuer implementation notices (public fund basket, all share distributions)')
    susp={}; endpoint='https://datacenter-web.eastmoney.com/api/data/v1/get'
    for year in (2022,2023,2024):
        prefix=f'susp-{year}-'; params=dict(reportName='RPT_CUSTOM_SUSPEND_DATA_INTERFACE',columns='ALL',filter=f'(MARKET="全部")(DATETIME=\'{year}-01-01\')',
                                           sortColumns='SUSPEND_START_TIME,SECUCODE',sortTypes='1,1',pageSize=500)
        i=1; n=0
        while True:
            name=prefix+str(i)+'.json'; query=dict(params,pageNumber=i);result=wire(name,endpoint,query,False,fetch)['result'];n+=len(result['data']);susp[name]=dict(params=query,url=endpoint,sha256=sha(RAW/name))
            if i>=result['pages']: break
            i+=1
        if n!=result['count']: raise ValueError('truncated public suspension list')
    return documents,susp


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--fetch',action='store_true');ap.add_argument('--run-id',required=True);a=ap.parse_args()
    with recorded(a.run_id,['scripts/fetch_account_actions.py','scripts/fetch_account_data.py'],'Public-basket issuer notices and all-market suspensions, collected independently of account holdings') as (out,loc,m,log):
        pdfs,susp=collect(a.fetch,log);write_json(out/'issuer-notices.json',pdfs);write_json(out/'suspensions.json',susp);m['pdf_count']=len(pdfs)
