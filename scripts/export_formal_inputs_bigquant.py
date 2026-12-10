"""Optional: run inside an authorized BigQuant research session. Exports private inputs, never returns.

Notebook: from export_formal_inputs_bigquant import export; export('formal-market-private.csv.gz')
Only do so if the account permits the intended course export. No credentials belong in this file.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

START,END='2025-10-10','2026-10-23'
CAL_HASH='00eb4d776ddb701bb02be29fd7519d322782ea44dc276725725b0e46716d26b6'
KEY=['date','instrument']
MEMBERS="SELECT date, member_code AS instrument FROM cn_stock_index_component WHERE instrument='000300.SH'"
QUOTES='SELECT date, instrument, pre_close, open, close, volume FROM cn_stock_real_bar1d'
LIMITS='SELECT date, instrument, upper_limit, lower_limit FROM cn_stock_limit_price'


def normal(df):
    df=df.copy();df['date']=pd.to_datetime(df.date,errors='raise').dt.strftime('%Y-%m-%d')
    if df[KEY].isna().any().any() or df.duplicated(KEY).any() or not df.date.between(START,END).all(): raise ValueError('bad dates or duplicate date/symbol')
    return df


def join_period(members,quotes,limits):
    m=normal(members).assign(index_member=True);q=normal(quotes);b=normal(limits)
    frame=m.merge(q,on=KEY,how='outer',validate='one_to_one').merge(b,on=KEY,how='outer',validate='one_to_one')
    frame['index_member']=frame.index_member.eq(True);hi=frame.upper_limit;lo=frame.lower_limit
    pair=hi.notna()&lo.notna();sentinel=hi.eq(999999.99)&lo.eq(.01);usable=pair & np.isfinite(hi) & np.isfinite(lo) & lo.gt(0) & hi.gt(lo) & ~hi.eq(999999.99)
    frame['band_status']=np.select([sentinel,usable,hi.isna()&lo.isna()],['no_limit_placeholder','reported','missing'],default='unsupported')
    return frame.sort_values(KEY)


def export(output):
    import dai  # provided by the user's authorized provider environment
    path=Path(output)
    if path.exists() or path.suffix!='.gz': raise ValueError('use a new, private .csv.gz output')
    def query(sql,start,end): return dai.query(sql,filters={'date':[start,end]}).df()
    all_m=normal(query(MEMBERS,START,END));calendar=sorted(all_m.date.unique());counts=all_m.groupby('date').size()
    if hashlib.sha256(('\n'.join(calendar)+'\n').encode()).hexdigest()!=CAL_HASH or not counts.eq(300).all(): raise ValueError('verify missing/extra constituent sessions and names against the source')
    if not all_m.instrument.str.fullmatch(r'\d{6}\.(SH|SZ)').all(): raise ValueError('invalid constituent code')
    # This union limits I/O only. Keep non-member rows for valuing an outstanding holding after removal.
    universe=set(all_m.instrument);out=[]
    for _,m in all_m.groupby(all_m.date.str[:7]):
        a,b=m.date.min(),m.date.max();q=query(QUOTES,a,b);l=query(LIMITS,a,b)
        out.append(join_period(m,q[q.instrument.isin(universe)],l[l.instrument.isin(universe)]))
    result=pd.concat(out,ignore_index=True)
    if not result.date.isin(calendar).all() or set(result.loc[result.band_status.eq('reported'),'date'])!=set(calendar): raise ValueError('missing market-wide bands or non-session data')
    temp=path.with_suffix('.partial')
    with temp.open('xb') as fp: result.to_csv(fp,index=False,compression={'method':'gzip','mtime':0})
    temp.replace(path);print(f'{len(calendar)} sessions, {len(result)} source rows. Requires local cross-checks before use; no returns computed.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output');export(p.parse_args().output)
