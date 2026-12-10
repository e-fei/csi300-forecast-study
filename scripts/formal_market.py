"""Point-in-time membership and open-time fields, including non-members for existing positions."""
import json
from zipfile import ZipFile

import h5py
import numpy as np
import pandas as pd

from account_common import AC, RAW, ROOT
from build_lightgbm_labels import checked, sealed
from development_panel import slice_bars
from fetch_model_history import BASE, STOCK_ZIP
from formal_members import F, inventory, main_names, members, read
from stage_formal_inputs import formal_calendar
from stage_rq_bundle import DEST

CONFIG='configs/formal-execution-v1.json'; EX=json.loads((ROOT/CONFIG).read_bytes())


def iso(number):
    v=str(int(number))
    if len(v) not in (8,14) or (len(v)==14 and v[8:]!='000000'): raise ValueError('bad daily date: '+v)
    return v[:4]+'-'+v[4:6]+'-'+v[6:8]


def cents(x):
    if not np.isfinite(x) or x<=0: return 0
    n=int(round(float(x)*100))
    if abs(float(x)*100-n)>1e-4: raise ValueError('quote not on cent tick')
    return n


def limits(hi,lo):
    if not (np.isfinite(hi) and np.isfinite(lo) and 0<lo<hi<999999.99): return 0,0
    return cents(hi),cents(lo)


def key(s): return s[2:]+('.XSHG' if s.startswith('sh') else '.XSHE')


def rq_files():
    return json.loads(checked(DEST/'sources.json',EX['rq_inventory']).read_bytes())


def parent(run_field, hash_field):
    m,h=sealed(EX[run_field]);
    if h!=EX[hash_field]: raise ValueError('sealed parent changed: '+run_field)
    return m,ROOT/'private_runs'/EX[run_field]


def projection(cal,roster):
    ds=set(cal); active={d:main_names(roster[d]) for d in cal}; symbols=sorted(set().union(*active.values())); lock=rq_files(); result=[]
    with (h5py.File(checked(DEST/'stocks.h5',lock['stocks.h5']),'r') as h,
          h5py.File(checked(DEST/'suspended_days.h5',lock['suspended_days.h5']),'r') as hal,
          ZipFile(checked(STOCK_ZIP,BASE['archive_sha256'])) as z):
        paths={n.replace('\\','/').lower():n for n in z.namelist()}
        for s in symbols:
            k=key(s); raw=h[k][:]; suspended={iso(v) for v in hal[k][:]} if k in hal else set()
            rq={iso(r['datetime']):r for r in raw if int(cal[0].replace('-',''))*1000000<=r['datetime']<=int(cal[-1].replace('-',''))*1000000}
            if len(np.unique(raw['datetime']))!=len(raw) or set(rq)-ds: raise ValueError('duplicate/off-session quote '+s)
            tdx=slice_bars(z.read(paths[f'{s[:2]}/lday/{s}.day']),cal)
            for d in cal:
                r=rq.get(d); t=tdx.get(d); halted=d in suspended; hi,lo=limits(r['limit_up'],r['limit_down']) if r is not None else (0,0)
                result.append((d,s,s in active[d],halted,r is not None,0 if t is None else t.open,
                    t.close if t and t.status()=='usable' else 0,0 if r is None else cents(r['open']),0 if r is None else cents(r['close']),
                    0 if r is None else cents(r['prev_close']),hi,lo,0 if r is None else int(r['volume'])))
    out=pd.DataFrame(result,columns=['date','symbol','member','halt','rq_row','tdx_open','tdx_close','rq_open','rq_close','rq_prev','hi','lo','volume'])
    if out.duplicated(['date','symbol']).any() or len(out)!=len(cal)*len(symbols): raise ValueError('projection keys')
    return out.sort_values(['date','symbol'],ignore_index=True)


def unique_old(old):
    distinct=old.drop_duplicates()
    if distinct.duplicated(['date','symbol']).any(): raise ValueError('old source has conflicting duplicates')
    return distinct,len(old)-len(distinct)


def coverage(proj):
    raw=checked(RAW/'daily-source.csv',AC['hf_sha256']); chunks=[]; first,last=proj.date.min(),proj.date.max(); names=set(proj.symbol)
    for ch in pd.read_csv(raw,usecols=['code','date','open','close','high_limit','low_limit'],chunksize=250000):
        ch=ch.loc[ch.date.between(first,last)].copy(); ch['symbol']=ch.code.str[-2:].str.lower()+ch.code.str[:6];chunks.append(ch.loc[ch.symbol.isin(names)])
    old,duplicates=unique_old(pd.concat(chunks,ignore_index=True)); x=proj.merge(old.drop(columns='code'),on=['date','symbol'],how='left',validate='one_to_one');x=x[x.member].copy()
    x['bands']=x.hi.gt(0)&x.lo.gt(0)&~x.halt; x['comparable']=~x.halt & x.tdx_open.gt(0)&x.rq_open.gt(0)&x.tdx_close.gt(0)&x.rq_close.gt(0)
    x['prices_agree']=x.comparable & x.tdx_open.eq(x.rq_open)&x.tdx_close.eq(x.rq_close)
    x['old_band_comparable']=x.bands & x.high_limit.lt(999999.99)&x.low_limit.gt(0)&x.high_limit.gt(x.low_limit)
    x['old_band_agree']=x.old_band_comparable & x.hi.eq((100*x.high_limit).round())&x.lo.eq((100*x.low_limit).round())
    x['missing_band_not_halted']=~x.halt&~x.bands
    cols=['member','halt','bands','missing_band_not_halted','comparable','prices_agree','old_band_comparable','old_band_agree']
    return x.groupby('date')[cols].sum().astype(int).reset_index(),duplicates


def index_total(inv, cal):
    series={}
    for name in ('h00300-bridge.json','H00300.json'):
        for r in read(inv,name)['data']:
            d=iso(r['tradeDate']);val=float(r['close'])
            if r['indexCode']!='H00300' or not np.isfinite(val) or val<=0 or (d in series and val!=series[d]): raise ValueError('incorrect risk benchmark')
            series[d]=val
    if not set(cal)<=set(series): raise ValueError('benchmark missing session')
    return pd.Series(series,dtype='float64').sort_index()


def sources():
    cal=formal_calendar();inv=inventory();pool,detail=members(cal,inv,full=True);return cal,inv,pool,detail
