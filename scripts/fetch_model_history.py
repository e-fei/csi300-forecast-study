"""Assemble an immutable development-only input lock from the registered Dolt revision."""
import argparse
import datetime as dt
import json
import re
import subprocess
from zipfile import ZipFile

from fetch_tdx_intake import ROOT, CFG as TDX, sha

CONF = ROOT/'configs/development-model-v1.json'
BASE = json.loads(TDX.read_bytes())
C = json.loads(CONF.read_bytes())
RAW = ROOT/'data/raw/model-history'/C['snapshot']
ASOF = " AS OF '"+BASE['calendar_commit']+"'"
STOCK_ZIP = ROOT/'data/raw/tdx'/BASE['snapshot']/'hsjday.zip'
LOCK = ROOT/'configs/development-input-lock-v1.json'
PROBE_SHA = '7348949c8403c0d7d829fe82cabc8077dac481dd76d3412a093ec821f652c5ff'


def quote_probe(fetch=False):
    sql = (f'SELECT tradedate,symbol,open,close,volume,amount FROM bao_a_stock_eod_info{ASOF} '
           "WHERE symbol IN ('SH600036','SZ000001','SH601318') AND tradedate IN "
           "('2019-01-02','2022-01-04','2024-01-02') ORDER BY tradedate,symbol")
    rows = snapshot('quote-units.json', sql, fetch)
    if sha(RAW/'quote-units.json') != PROBE_SHA: raise ValueError('unit probe checksum')
    return rows


def sql_groups(year):
    lo = f'{year}-12-01' if year == 2017 else f'{year}-01-01'
    hi = '2024-11-30' if year == 2024 else f'{year}-12-31'
    return (f'SELECT trade_date AS day, JSON_ARRAYAGG(stock_code) AS names FROM ts_index_weight{ASOF} '
            f"WHERE index_code='{C['index_code']}' AND trade_date BETWEEN '{lo}' AND '{hi}' GROUP BY trade_date ORDER BY trade_date")


def sql_calendar(year):
    lo = C['calendar_start'] if year == 2017 else f'{year}-01-01'
    return (f'SELECT date AS day FROM ts_trade_day_calendar{ASOF} WHERE exchange=\'SSE\' '
            f"AND date BETWEEN '{lo}' AND '{year}-12-31' AND is_open='1' ORDER BY date")


def sql_alias():
    return (f'SELECT trade_date AS day, JSON_ARRAYAGG(stock_code) AS names FROM ts_index_weight{ASOF} '
            "WHERE index_code='000300.SH' AND trade_date BETWEEN '2021-09-01' AND '2021-11-30' GROUP BY trade_date ORDER BY trade_date")


def sql_fallback(symbol):
    # Provider publishes raw (not adjusted) OHLC, volume and amount. Group by year
    # to respect row limits. Canonicalize the order in memory, never in the trainer.
    return ("SELECT YEAR(tradedate) AS yr, JSON_ARRAYAGG(JSON_ARRAY(tradedate,open,high,low,close,volume,amount,tradestatus)) AS bars "
            f"FROM bao_a_stock_eod_info{ASOF} WHERE symbol='{symbol.upper()}' "
            f"AND tradedate BETWEEN '{C['calendar_start']}' AND '{C['last_date']}' GROUP BY YEAR(tradedate) ORDER BY yr")


def snapshot(name, sql, fetch):
    path = RAW/name
    if not path.exists() and fetch:
        RAW.mkdir(parents=True, exist_ok=True)
        wire = subprocess.check_output(['curl','-fsSLG','--compressed','--retry','1','--connect-timeout','10','--max-time','110',
                                       '--data-urlencode','q='+sql, BASE['calendar_api']])
        doc=json.loads(wire)
        if doc.get('query_execution_status') != 'Success' or doc['sql_query'] != sql:
            raise ValueError(f"{name}: {doc.get('query_execution_message')}")
        (RAW/(name+'.part')).write_bytes(wire); (RAW/(name+'.part')).replace(path)
    doc=json.loads(path.read_bytes())
    if doc['sql_query'] != sql or doc['query_execution_status'] != 'Success': raise ValueError(name)
    return doc['rows']


def prev_month(iso):
    d = dt.date.fromisoformat(iso).replace(day=1)-dt.timedelta(days=1)
    return d.isoformat()[:7]


def main_board(name):
    code, exchange = name.split('.')
    return exchange in C['main_board_prefixes'] and code.startswith(tuple(C['main_board_prefixes'][exchange]))


def canonical_name(v):
    if not re.fullmatch(r'\d{6}\.(SH|SZ)', v): raise ValueError('bad index member '+v)
    return v[-2:].lower() + v[:6]


def input_sources(fetch=False):
    files={}; days=[]; all_snapshots={}; bad=[]
    for year in range(2017,2025):
        filename=f'calendar-{year}.json'; rows=snapshot(filename, sql_calendar(year), fetch); files[filename]=sha(RAW/filename)
        if len(rows)<30: raise ValueError(f'calendar truncated {year}')
        days += [r['day'] for r in rows]
        filename=f'pool-{year}.json'; rows=snapshot(filename, sql_groups(year), fetch); files[filename]=sha(RAW/filename)
        for r in rows:
            names=json.loads(r['names']); d=r['day']
            if len(names)!=300 or len(set(names))!=300:
                bad.append([d,len(names),len(set(names))]); continue
            if d not in days: raise ValueError('nontrading snapshot: '+d)
            if d[:7] not in all_snapshots or d>all_snapshots[d[:7]][0]:
                all_snapshots[d[:7]]=(d,sorted(canonical_name(v) for v in names if main_board(v)))
    if days != sorted(set(days)) or days[-1] != C['last_date']: raise ValueError('calendar order/end')
    name='alias-sep-nov-2021.json'; alias=snapshot(name, sql_alias(), fetch); files[name]=sha(RAW/name)
    joined=0
    for r in alias:
        day=r['day']; names=json.loads(r['names']); month=day[:7]
        if day not in days or len(names)!=len(set(names)) or len(names)!=300: raise ValueError('SH alias incomplete')
        members=sorted(canonical_name(v) for v in names if main_board(v))
        if month!='2021-10' and month in all_snapshots and all_snapshots[month][0]==day:
            if all_snapshots[month][1]!=members: raise ValueError('same-day exchange alias mismatch')
            joined+=1
        if month=='2021-10' and (month not in all_snapshots or day>all_snapshots[month][0]):
            all_snapshots[month]=(day,members)
    if not joined: raise ValueError('no overlapping dated evidence for exchange aliases')
    months=sorted(set(prev_month(d) for d in days if d>=C['first_signal']))
    missing_months=[m for m in months if m not in all_snapshots]
    if missing_months: raise ValueError('no valid previous-month list for '+str(missing_months))
    names=sorted({s for m in months for s in all_snapshots[m][1]})
    with ZipFile(STOCK_ZIP) as z:
        keys={n.replace('\\','/').lower() for n in z.namelist()}
    missing=[s for s in names if f'{s[:2]}/lday/{s}.day' not in keys]
    for s in missing:
        name='backup-'+s+'.json'; snapshot(name, sql_fallback(s), fetch); files[name]=sha(RAW/name)
    return days,all_snapshots,missing,dict(database_commit=BASE['calendar_commit'],zip_sha256=BASE['archive_sha256'],
                  files=dict(sorted(files.items())),months=months,unique_main_board_symbols=len(names),
                  missing_archive_members=missing,matched_alias_neighbor_dates=joined,rejected_partial_snapshots=bad)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--fetch',action='store_true'); p.add_argument('--create-lock',action='store_true'); a=p.parse_args()
    if a.create_lock and LOCK.exists(): p.error('lock exists; refuse to overwrite it')
    if sha(STOCK_ZIP)!=BASE['archive_sha256']: raise ValueError('TDX archive checksum')
    _,_,_,lock = input_sources(a.fetch)
    quote_probe(a.fetch)
    if a.create_lock: LOCK.write_text(json.dumps(lock,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
    elif json.loads(LOCK.read_bytes())!=lock: raise ValueError('inputs do not match published lock')
    print(f"{len(lock['months'])} months; {lock['unique_main_board_symbols']} main-board names; {len(lock['missing_archive_members'])} archive members require backup; {len(lock['files'])} source responses",flush=True)


if __name__=='__main__': main()
