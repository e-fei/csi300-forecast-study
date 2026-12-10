"""Get local, reproducible research inputs; no formal samples or model returns."""
import argparse
import datetime as dt
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from account_common import AC, RAW, ROOT, SIGNALS, recorded, sha, write_json

CSI='https://www.csindex.com.cn/csindex-home/perf/index-perf'
PCF='https://www.chinaamc.com/front/front/out/etf/tradeList'
ENDPOINTS={'ratios':('https://datacenter-web.eastmoney.com/api/data/v1/get','RPT_SHAREBONUS_DET',
    'SECUCODE,EQUITY_RECORD_DATE,EX_DIVIDEND_DATE,BONUS_RATIO,IT_RATIO,PRETAX_BONUS_RMB,IMPL_PLAN_PROFILE'),
    'payments':('https://datacenter.eastmoney.com/securities/api/data/v1/get','RPT_F10_DIVIDEND_MAIN',
    'SECUCODE,PAY_CASH_DATE,EQUITY_RECORD_DATE,EX_DIVIDEND_DATE,NOTICE_DATE,ASSIGN_PROGRESS,IMPL_PLAN_PROFILE,INFO_CODE')}


def wire(file,url,params,post,fetch):
    path=RAW/file
    if not path.exists():
        if not fetch: raise FileNotFoundError(path)
        args=['curl','-fsSL','--compressed','--retry','2','--connect-timeout','10','--max-time','65']
        if not post: args.append('-G')
        for k,v in params.items(): args+=['--data-urlencode',k+'='+str(v)]
        content=subprocess.check_output(args+[url]); doc=json.loads(content)
        if not (doc.get('success') is True or doc.get('status')==1 or str(doc.get('code'))=='9201'): raise ValueError((file,doc.get('message'),doc.get('code')))
        temp=path.with_suffix('.part'); temp.write_bytes(content); temp.replace(path)
    return json.loads(path.read_bytes())


def gather(fetch,log):
    RAW.mkdir(exist_ok=True,parents=True); requests={}
    def get(file,url,params,post=False):
        doc=wire(file,url,params,post,fetch); requests[file]=dict(url=url,method='POST' if post else 'GET',params=params,sha256=sha(RAW/file)); return doc
    for y in range(2017,2025):
        lo='20171101' if y==2017 else f'{y}0101'
        for code in (['H00300'] if y<2022 else ['H00300','000300']):
            doc=get(f'idx-{code}-{y}.json',CSI,dict(indexCode=code,startDate=lo,endDate=f'{y}1231'))
            if not doc['success'] or len(doc['data']) < 30: raise ValueError('missing CSI period '+str(y))
    # The network requests depend only on public exchange dates, never on a run's signals or holdings.
    dates=[]
    for y in AC['years']:
        days=json.loads((ROOT/'data/raw/model-history/20261128-v1'/f'calendar-{y}.json').read_bytes())['rows']; dates.extend(q['day'] for q in days)
    def get_basket(day):
        doc=get(f'pcf-{day}.json',PCF,dict(fundCode='510330',queryDate=day,instType=''),True); data=doc['data']; rows=data['stockResponseList']
        if data['secondDate']!=day or len(rows)<200 or len(set(q['stockCode'] for q in rows))!=len(rows): raise ValueError('bad dated PCF: '+day)
        return day,len(rows)
    with ThreadPoolExecutor(max_workers=3) as pool: baskets=list(pool.map(get_basket,dates))
    log(f'{len(baskets)} dated ETF baskets, {min(n for _,n in baskets)} to {max(n for _,n in baskets)} rows')
    counts={}
    for kind,(url,table,columns) in ENDPOINTS.items():
        total=0
        for y in AC['years']:
            key=f'{kind}-{y}'
            params=dict(reportName=table,columns=columns,filter=f'(EQUITY_RECORD_DATE>=\'{y}-01-01\')(EQUITY_RECORD_DATE<=\'{y}-12-31\')',
                        sortColumns='SECUCODE,EQUITY_RECORD_DATE',sortTypes='1,1',pageSize=500)
            result=get(key+'-1.json',url,dict(params,pageNumber=1))['result']; n=len(result['data'])
            for page in range(2,int(result['pages'])+1):
                more=get(f'{key}-{page}.json',url,dict(params,pageNumber=page))['result']; n+=len(more['data'])
                if more['count']!=result['count']: raise ValueError('pagination count changed: '+key)
            if n!=int(result['count']): raise ValueError('truncated '+key)
            total+=n
        counts[kind]=total
    log(f'corporate action source rows {counts}'); return requests,baskets


def daily_projection(fetch,log):
    full=RAW/'daily-source.csv'; part=RAW/'daily-source.csv.part'
    if not full.exists():
        if not part.exists() and fetch:
            url=f'https://hf-mirror.com/datasets/{AC["hf_repo"]}/resolve/{AC["hf_rev"]}/all-prices.csv?download=true'
            subprocess.run(['curl','-fLsS','--retry','1','--max-time','1200','-o',str(part),url],check=True)
        if not part.is_file() or sha(part)!=AC['hf_sha256']: raise ValueError('pinned daily file missing, incomplete or changed')
        part.replace(full)
    elif sha(full)!=AC['hf_sha256']: raise ValueError('daily source checksum mismatch')
    keep=set()
    for year in AC['years']: keep.update(pd.read_csv(SIGNALS/f'{year}-ranked-signals.csv.gz',usecols=['symbol']).symbol)
    keep={s[2:]+'.'+s[:2].upper() for s in keep}; rows=[]
    fields=['code','date','open','close','prev_close','high_limit','low_limit','volume']
    for frame in pd.read_csv(full,usecols=fields,chunksize=180000,dtype={'date':str}):
        sub=frame[frame.code.isin(keep)&frame.date.between('2021-12-01','2024-12-31')]; rows.append(sub)
    result=pd.concat(rows,ignore_index=True).sort_values(['date','code']); path=RAW/'daily-trading.csv.gz'
    if result.duplicated(['date','code']).any() or not len(result): raise ValueError('empty or duplicate trade status')
    temp=RAW/'daily-trading.tmp.gz'; result.to_csv(temp,index=False,float_format='%.12g',compression={'method':'gzip','mtime':0,'compresslevel':2})
    if path.exists() and sha(temp)!=sha(path): raise ValueError('projection drift')
    temp.replace(path); log(f'{len(result)} security-day records with published prices/limits for sampled universe')
    return dict(source_repo=AC['hf_repo'],revision=AC['hf_rev'],file='all-prices.csv',sha256=AC['hf_sha256'],projected_file=path.name,projected_sha256=sha(path),rows=len(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--fetch',action='store_true');p.add_argument('--run-id',required=True);a=p.parse_args()
    with recorded(a.run_id,['scripts/fetch_account_data.py'],'Freeze development-only account sources') as (out,local,m,log):
        requests,baskets=gather(a.fetch,log); write_json(out/'sources.json',requests)
        pd.DataFrame(baskets,columns=['date','basket_size']).to_csv(out/'baskets.csv',index=False)
        write_json(out/'daily-source.json',daily_projection(a.fetch,log)); m['requests']=len(requests)
