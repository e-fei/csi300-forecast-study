"""Acquire coverage-only inputs; no models, stock rankings, fee engine or returns."""
import argparse
import json
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from fetch_model_history import ASOF, BASE, C, main_board
from fetch_tdx_intake import ROOT, sha
from run_tdx_intake import checked_days, now, write_json

STORE=ROOT/'data/raw/formal-inputs-v1'
EVENT=json.loads((ROOT/'configs/event-audit-v1.json').read_bytes())
OLD=ROOT/'data/raw/event-audit'/EVENT['snapshot']
AC=json.loads((ROOT/'configs/development-account-v1.json').read_bytes())
PCF='https://www.chinaamc.com/front/front/out/etf/tradeList'
CSI='https://www.csindex.com.cn/csindex-home/perf/index-perf'
START,END=BASE['investment']


def cached(name,args,fetch,validate):
    path=STORE/name
    if name in EVENT['files']:
        path=OLD/name
        if sha(path)!=EVENT['files'][name][0]: raise ValueError('changed event snapshot '+name)
    if path.is_file(): doc=json.loads(path.read_bytes()); result=validate(doc)
    elif fetch:
        wire=subprocess.check_output(['curl','--compressed','-fsSL','--retry','1','--connect-timeout','8','--max-time','45',*args]);doc=json.loads(wire);result=validate(doc)
        tmp=path.with_suffix('.part');tmp.write_bytes(wire);tmp.replace(path)
    else: raise FileNotFoundError(name)
    return result,dict(file=str(path.relative_to(ROOT)),sha256=sha(path))


def sql_table(name,sql,fetch,validate):
    def read(doc):
        if doc.get('query_execution_status')!='Success' or doc.get('sql_query')!=sql: raise ValueError(f'{name}: {doc.get("query_execution_message")}')
        return validate(doc)
    return cached(name,['-G','--data-urlencode','q='+sql,BASE['calendar_api']],fetch,read)


def basket(d,doc):
    data=doc['data']; base={r['label']:r['value'] for r in data['baseInfoContent']}
    if data['secondDate']!=d or base.get('最新公告日期')!=d or '沪深300' not in base.get('基金名称','') or base.get('基金代码')!='510330': raise ValueError('wrong dated ETF file: '+d)
    rows=data['stockResponseList']; names=[r['stockCode'] for r in rows]
    if not 200<=len(names)<=320 or len(set(names))!=len(names) or any(not re.fullmatch(r'[0-9]{6}',s) for s in names): raise ValueError('bad basket '+d)
    return set(names)


def month_snapshots(doc):
    out={}; seen=set()
    for r in doc['rows']:
        d=r['day']; codes=json.loads(r['names']); key=d[:7]
        if d in seen: raise ValueError('duplicate index observation: '+d)
        seen.add(d)
        if len(codes)!=300 or len(set(codes))!=300: continue
        if any(not re.fullmatch(r'[0-9]{6}\.(?:SH|SZ)',s) for s in codes): raise ValueError('invalid CSI member')
        if key not in out or d>out[key][0]: out[key]=(d,{s for s in codes if main_board(s)})
    return out


def formal_calendar():
    path=ROOT/BASE['investment_calendar_file']
    if sha(path)!=BASE['investment_calendar_sha256']: raise ValueError('formal calendar checksum')
    sql=f"SELECT date AS day FROM ts_trade_day_calendar{ASOF} WHERE exchange='SSE' AND date BETWEEN '{START}' AND '{END}' AND is_open='1' ORDER BY date"
    days=checked_days(json.loads(path.read_bytes())['calendar'],sql,START,END)
    if (days[0],days[1],days[-1])!=(START,'2025-10-13',END): raise ValueError('formal calendar bounds')
    return days


def inspect_bands(days,monthly):
    path=ROOT/'data/raw'/AC['snapshot']/'daily-source.csv'
    if sha(path)!=AC['hf_sha256']: raise ValueError('unverified daily-source.csv')
    dates=set(days); coverage=Counter(); eligible=Counter(); extent=[]
    for chunk in pd.read_csv(path,usecols=['code','date','high_limit','low_limit'],chunksize=250000):
        extent.extend((chunk.date.min(),chunk.date.max()))
        q=chunk[chunk.date.isin(dates)&chunk.high_limit.gt(0)&chunk.low_limit.gt(0)&chunk.high_limit.ge(chunk.low_limit)]
        for d,g in q.groupby('date'):
            codes=set(g.code); coverage[d]+=len(g);eligible[d]+=len(codes&monthly[str(pd.Period(d,'M')-1)][1])
    return dict(source_min_date=min(extent),source_max_date=max(extent),sha256=AC['hf_sha256'],
                sessions_any_positive_bands=len(coverage),sessions_with_monthly_mainboard_bands=sum(n>0 for n in eligible.values()),
                positive_band_rows_in_formal_period=sum(coverage.values()))


def run(fetch):
    STORE.mkdir(exist_ok=True); days=formal_calendar(); files={}; months={}
    for year,lo,hi in [(2024,'2024-12-01','2024-12-31'),(2025,'2025-01-01','2025-12-31'),(2026,'2026-01-01','2026-09-30')]:
        name=f'pool-{year}.json';sql=(f'SELECT trade_date AS day, JSON_ARRAYAGG(stock_code) AS names FROM ts_index_weight{ASOF} '
            f"WHERE index_code='{C['index_code']}' AND trade_date BETWEEN '{lo}' AND '{hi}' GROUP BY trade_date ORDER BY trade_date")
        by,files[name]=sql_table(name,sql,fetch,month_snapshots);months.update(by)
    expected={str(m) for m in pd.period_range('2024-12','2026-09',freq='M')}
    if set(months)!=expected: raise ValueError(f'missing full monthly list: {sorted(expected-set(months))}')
    name='calendar-bridge.json';lo='2025-01-01';sql=f"SELECT date AS day FROM ts_trade_day_calendar{ASOF} WHERE exchange='SSE' AND date BETWEEN '{lo}' AND '{START}' AND is_open='1' ORDER BY date"
    bridge,files[name]=sql_table(name,sql,fetch,lambda doc:checked_days(doc,sql,lo,START))
    if bridge[-1]!=START: raise ValueError('missing training cutoff in bridge')
    def index_days(doc):
        rows=doc['data']; seen={}
        for r in rows:
            s=r['tradeDate']; dt=f'{s[:4]}-{s[4:6]}-{s[6:]}'
            if r['indexCode']!='H00300' or dt in seen or not float(r['close'])>0: raise ValueError('invalid benchmark')
            seen[dt]=True
        return seen.keys()
    for name,cal in [('h00300-bridge.json',bridge),('H00300.json',days)]:
        url=CSI+'?indexCode=H00300&startDate='+cal[0].replace('-','')+'&endDate='+cal[-1].replace('-','')
        eligible,files[name]=cached(name,[url],fetch,index_days)
        if set(cal)-eligible: raise ValueError('missing benchmark sessions')
    print(f'{len(months)} prior-month snapshots, {len(bridge)} training-bridge sessions and {len(days)} formal sessions checked.',flush=True)
    def get(d):
        name='pcf-'+d.replace('-','')+'.json';names,meta=cached(name,['--data',f'fundCode=510330&queryDate={d}&instType=',PCF],fetch,lambda doc:basket(d,doc))
        return name,meta,names
    all_names=set(); sizes=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name,meta,names in pool.map(get,days): files[name]=meta;all_names.update(names);sizes.append(len(names))
    print(f'{len(sizes)} dated ETF files checked; scanning published-limit coverage without computing returns.',flush=True)
    bands=inspect_bands(days,months)
    result=dict(scope='Coverage only; the dated ETF basket corroborates but is not an official CSI constituent history. No score or return calculated.',
                start=START,end=END,formal_sessions=len(days),training_bridge_sessions=len(bridge),training_bridge_last=bridge[-1],
                prior_month_snapshots=len(months),daily_etf_files=len(sizes),etf_min_rows=min(sizes),etf_max_rows=max(sizes),etf_distinct_codes=len(all_names),
                daily_bands_existing_source=bands,h00300_formal_sessions=len(days),h00300_training_bridge_sessions=len(bridge),
                source_endpoints=dict(pcf=PCF,benchmark=CSI,membership=BASE['calendar_api'],database_commit=BASE['calendar_commit']))
    path=STORE/'inventory.json';out=ROOT/'evidence/formal-inputs-v1.json'
    inventory=dict(files=files,calendar_sha256=BASE['investment_calendar_sha256'],monthly_snapshot_dates=[months[k][0] for k in sorted(months)])
    if path.exists() and json.loads(path.read_bytes())!=inventory: raise ValueError('changed source inventory; use a new snapshot')
    if not path.exists(): write_json(path,inventory)
    result.update(inventory_sha256=sha(path),script_sha256=sha(Path(__file__)))
    if out.exists():
        recorded=json.loads(out.read_bytes());recorded.pop('verified_at');
        if recorded!=result: raise ValueError('sealed coverage changed; use a new version')
    else: write_json(out,{**result,'verified_at':now()})
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fetch',action='store_true');run(p.parse_args().fetch)
