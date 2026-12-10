"""Join pinned, local daily sources; keep decision, open, and close inputs distinct."""
import json
import re
from collections import defaultdict
from decimal import Decimal as D
from typing import NamedTuple
from zipfile import ZipFile

import pandas as pd

from account_common import AC, RAW, ROOT, SIGNALS, sha
from development_panel import slice_bars
from fetch_model_history import STOCK_ZIP, BASE


def key(code):
    stem,ex=code.split('.'); return ex.lower()+stem


def day(s): return s[:10] if s else None


class OpeningQuote(NamedTuple):
    open: int


def split_session_quotes(raw):
    # Close-time quality flags must not decide open-time execution.
    return ({d:OpeningQuote(v.open) for d,v in raw.items() if v.open>0},
            {d:v for d,v in raw.items() if v.status()=='usable'})


def check_inputs(source):
    path=ROOT/'evidence'/source; m=json.loads((path/'manifest.json').read_bytes())
    if m['status']!='success': raise ValueError('unsealed source run')
    for f in ('sources.json','daily-source.json'):
        if sha(path/f)!=m['public_files'][f]: raise ValueError('source manifest changed: '+f)
    for name,row in json.loads((path/'sources.json').read_bytes()).items():
        if sha(RAW/name)!=row['sha256']: raise ValueError('raw source changed: '+name)
    proj=json.loads((path/'daily-source.json').read_bytes()); sig=json.loads((ROOT/'evidence'/AC['parent']/'manifest.json').read_bytes())
    if sha(RAW/proj['projected_file'])!=proj['projected_sha256'] or sha(STOCK_ZIP)!=BASE['archive_sha256']: raise ValueError('daily price checksum')
    for y in AC['years']:
        name=f'{y}-ranked-signals.csv.gz'
        if sha(SIGNALS/name)!=sig['private_outputs'][name]: raise ValueError('signals checksum')
    return sha(path/'manifest.json')


class Market:
    def __init__(self, decision_inputs=None):
        self.calendar=[]; total={}; price={}; self.extra=[]; self.pool={}; self.info={}; self.extra_events={}
        lock=json.loads((ROOT/'configs/development-input-lock-v1.json').read_bytes())
        for y in range(2017,2025):
            name=f'calendar-{y}.json'; f=ROOT/'data/raw/model-history/20261128-v1'/name
            if sha(f)!=lock['files'][name]: raise ValueError('calendar hash')
            dates=[v['day'] for v in json.loads(f.read_bytes())['rows']]; self.calendar+=dates
            for code,out in [('H00300',total)]+([('000300',price)] if y>=2022 else []):
                data=json.loads((RAW/f'idx-{code}-{y}.json').read_bytes())['data']; seen=set()
                for r in data:
                    date=r['tradeDate']; dt=f'{date[:4]}-{date[4:6]}-{date[6:]}'
                    if dt in seen or r['indexCode']!=code: raise ValueError('bad index rows')
                    seen.add(dt)
                    if dt in dates:
                        if not float(r['close'])>0: raise ValueError('bad index close')
                        out[dt]=float(r['close'])
                    else: self.extra.append((code,dt))
                if set(dates)-seen: raise ValueError('missing open date in benchmark')
        self.total,self.price=total,price
        self.vol=pd.Series(total).sort_index().pct_change(fill_method=None).rolling(20).std(ddof=0)
        self.typical={y:self.vol.loc['2018-01-01':f'{y-1}-12-31'].median() for y in AC['years']}
        external=pd.read_csv(RAW/'daily-trading.csv.gz',dtype={'code':str}).fillna(0)
        self.bands={}; symbols=set()
        for r in external.itertuples(index=False):
            s=key(r.code); symbols.add(s)
            self.bands[s,r.date]=tuple(round(v*100) for v in (r.open,r.close,r.prev_close,r.high_limit,r.low_limit))
        if decision_inputs is None:
            for y in AC['years']:
                df=pd.read_csv(SIGNALS/f'{y}-ranked-signals.csv.gz'); df=df[df.model.isin(AC['models'])]; symbols.update(df.symbol)
                for (model,dt),rows in df.groupby(['model','signal_date']):
                    ordered=rows.sort_values('rank'); self.info[model,dt]=(ordered.next_open_date.iloc[0],list(zip(ordered.symbol,ordered['rank'],ordered.signal_close_yuan)))
        else:
            self.info=decision_inputs
            for _,rows in self.info.values(): symbols.update(s for s,_,_ in rows)
        self.bars={}; self.opens={}
        with ZipFile(STOCK_ZIP) as z:
            paths={n.replace('\\','/').lower():n for n in z.namelist()}
            for s in symbols:
                raw=slice_bars(z.read(paths[f'{s[:2]}/lday/{s}.day']),['2021-12-01','2024-12-31'])
                # Today's high, low, close and total volume aren't available at the open.
                # A positive TDX open alone cannot fill: Book also checks the second open and the limits.
                self.opens[s],self.bars[s]=split_session_quotes(raw)
        self.events=self.load_events(symbols)
        for d in self.calendar:
            if d[:4] not in ('2022','2023','2024'): continue
            rows=json.loads((RAW/f'pcf-{d}.json').read_bytes())['data']['stockResponseList']; self.pool[d]={q['stockCode'] for q in rows}

    @staticmethod
    def load_events(symbols, folder=RAW):
        sources={}
        for kind in ('ratios','payments'):
            by=defaultdict(list)
            for p in sorted(folder.glob(kind+'-*.json')):
                for r in json.loads(p.read_bytes())['result']['data']:
                    s=key(r['SECUCODE']); rec=day(r['EQUITY_RECORD_DATE'])
                    if s in symbols and rec: by[s,rec].append(r)
            sources[kind]=by
        events=defaultdict(list)
        for s,rec in sorted(set(sources['ratios'])|set(sources['payments'])):
            a=sources['ratios'].get((s,rec),[]); b=sources['payments'].get((s,rec),[])
            aa={(day(r['EX_DIVIDEND_DATE']),*[D(str(r[k] or 0))/10 for k in ('PRETAX_BONUS_RMB','BONUS_RATIO','IT_RATIO')]) for r in a}
            # Some historical/delisted names disappear from the ratios table. Use only unambiguous cash-only implementation wording.
            if not aa:
                for r in b:
                    match=re.fullmatch(r'10派([0-9]+(?:\.[0-9]+)?)元(?:\(含税\))?',r['IMPL_PLAN_PROFILE'] or '')
                    if match and r['ASSIGN_PROGRESS']=='实施方案': aa.add((day(r['EX_DIVIDEND_DATE']),D(match[1])/10,D(0),D(0)))
            bb={(day(r['EX_DIVIDEND_DATE']),day(r['PAY_CASH_DATE'])) for r in b if r['ASSIGN_PROGRESS']=='实施方案'}
            problem=None; ex=pay=None; cash=bonus=cap=D(0)
            if len(aa)==1:
                ex,cash,bonus,cap=next(iter(aa)); payset={p for e,p in bb if e==ex and p}
                if len(payset)==1: pay=next(iter(payset))
                if not ex or ex<=rec or (cash and (not pay or pay<ex)): problem='unmatched_payment_or_ex_date'
            else: problem='unmatched_or_conflicting_action'
            events[rec].append(dict(symbol=s,record=rec,ex=ex,pay=pay,cash=cash,bonus=bonus,cap=cap,problem=problem,
                                    notice=','.join(str(r.get('INFO_CODE','')) for r in b)))
        return events

    def fraction(self,year,date):
        v=self.vol[date]; med=self.typical[year]
        if pd.isna(v) or pd.isna(med) or med<=0: raise ValueError('missing trailing vol')
        return min(1,med/v) if v else 1.
