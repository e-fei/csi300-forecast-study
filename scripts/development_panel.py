"""Calendar-aligned development panel. Features never receive future labels or membership."""
import json
from bisect import bisect_left
from zipfile import ZipFile

import numpy as np
import pandas as pd

from fetch_model_history import BASE, C, LOCK, STOCK_ZIP, input_sources, prev_month, quote_probe, sha
from tdx_daily import RECORD, binary_bars


# id, group, definition; all windows are trailing exchange sessions through t.
FACTORS = [
    *[(f'ret{k}', 'trend', f'C[t]/C[t-{k}]-1') for k in (1, 5, 10, 20)],
    *[(f'close_ma{k}', 'trend', f'C[t]/mean(C,{k})-1') for k in (5, 20)],
    *[(f'vol{k}', 'risk', f'std(ret1,{k},ddof=0)') for k in (5, 20)],
    ('range1', 'risk', '(H-L)/C'), ('range5', 'risk', 'mean((H-L)/C,5)'),
    ('close_pos', 'risk', '(C-L)/(H-L); 0.5 if H=L'),
    ('down20', 'risk', 'sqrt(mean(min(ret1,0)^2,20))'),
    *[(f'{name}_rel{n}', 'activity', f'log(mean({var},{n})/mean({var},20))')
      for name, var in [('volume','V'),('amount','A')] for n in (1, 5)],
    *[(f'mkt_ret{k}', 'market', f'I[t]/I[t-{k}]-1; I=CSI300 price index close') for k in (1, 5, 20)],
    ('mkt_vol20','market','std(mkt_ret1,20,ddof=0)'),
]
FEATURES = [f for f, _, _ in FACTORS]
REASONS = ['no_bar','invalid','no_turnover','short_history','index_history','eligible']


def slice_bars(blob, dates):
    """Read OHLCV only between the two calendar bounds; skip newer vintage records."""
    if not blob or len(blob) % RECORD.size: raise ValueError('partial .day file')
    key = lambda i: int.from_bytes(blob[i*RECORD.size:i*RECORD.size+4], 'little')
    ids = range(len(blob)//RECORD.size)
    lo = bisect_left(ids, int(dates[0].replace('-','')), key=key)
    hi = bisect_left(ids, int(dates[-1].replace('-',''))+1, key=key)
    return binary_bars(blob[lo*RECORD.size:hi*RECORD.size]) if lo < hi else {}


def aligned(bars, dates):
    cols = ['open','high','low','close','volume','amount']
    if set(bars).difference(dates): raise ValueError('bar on a closed exchange day')
    raw = pd.DataFrame.from_records([(d, *(getattr(b, k) for k in cols), b.status()) for d, b in bars.items()],
                                    columns=['date',*cols,'quote_status']).set_index('date').reindex(dates)
    raw['quote_status'] = raw.quote_status.fillna('no_bar')
    raw.loc[raw.quote_status.ne('usable'), cols] = np.nan
    raw[['open','high','low','close']] = raw[['open','high','low','close']].astype(float)/100
    return raw


def market_features(close):
    out = {f'mkt_ret{k}': close/close.shift(k)-1 for k in (1, 5, 20)}
    out['mkt_vol20'] = out['mkt_ret1'].rolling(20).std(ddof=0)
    return pd.DataFrame(out, index=close.index)


def stock_features(q, market):
    c, h, l = q.close, q.high, q.low
    x = {f'ret{k}': c/c.shift(k)-1 for k in (1,5,10,20)}
    for k in (5,20):
        x[f'close_ma{k}'] = c/c.rolling(k).mean()-1
        x[f'vol{k}'] = x['ret1'].rolling(k).std(ddof=0)
    x['range1'] = (h-l)/c; x['range5'] = x['range1'].rolling(5).mean()
    x['close_pos'] = ((c-l)/(h-l).replace(0,np.nan)).mask(h.eq(l), 0.5)
    x['down20'] = x['ret1'].clip(upper=0).pow(2).rolling(20).mean().pow(0.5)
    for name in ('volume','amount'):
        for k in (1,5): x[f'{name}_rel{k}'] = np.log(q[name].rolling(k).mean()/q[name].rolling(20).mean())
    return pd.DataFrame(x, index=c.index).join(market)[FEATURES].replace([np.inf,-np.inf],np.nan)


def labels(q, config=C):
    t = config['targets']; p, a, b = (t[k] for k in ('price_close_horizon','rank_entry_open','rank_exit_open'))
    day = pd.Series(q.index, index=q.index); target = q.close.shift(-p)
    return pd.DataFrame({'close':q.close, 'price_date':day.shift(-p), 'entry_date':day.shift(-a), 'rank_date':day.shift(-b),
                         'future_close':target, 'entry_open':q.open.shift(-a),'exit_open':q.open.shift(-b),
                         'price_y':target/q.close-1, 'rank_y':q.open.shift(-b)/q.open.shift(-a)-1}, index=q.index)


def monthly_members(dates, snapshots):
    active = {}; records = []
    for d in dates:
        if d < C['first_signal']: continue
        month = d[:7]
        if month in active: continue
        stamp, members = snapshots[prev_month(d)]
        if stamp[:7] != prev_month(d) or stamp >= d: raise ValueError('membership look-ahead')
        active[month] = frozenset(members)
        records.append(dict(signal_month=month,snapshot_date=stamp,stock_count=len(members)))
    return active, records


def build_panel(pub, private):
    days, snaps, missing, lock = input_sources()
    if lock != json.loads(LOCK.read_bytes()) or sha(STOCK_ZIP) != lock['zip_sha256']:
        raise ValueError('development inputs differ from the lock')
    if missing: raise ValueError('V1 panel requires pinned TongdaXin files for every historical name')
    active, monthly = monthly_members(days, snaps); names = sorted(set().union(*active.values()))
    pd.DataFrame(monthly).to_csv(pub/'monthly-coverage.csv',index=False)
    pd.DataFrame([(m,s) for m in active for s in sorted(active[m])],columns=['month','symbol']).to_csv(private/'members.csv.gz',index=False)
    pd.DataFrame(FACTORS,columns=['factor','group','formula']).to_csv(pub/'factor-dictionary.csv',index=False)
    probes = quote_probe(); probe_rows=[]; chunks=[]; exclusions=[]; misses=[]
    months = [d[:7] if d>=C['first_signal'] else '' for d in days]
    with ZipFile(STOCK_ZIP) as z:
        paths = {n.replace('\\','/').lower():n for n in z.namelist()}
        def read(sym): return slice_bars(z.read(paths[f'{sym[:2]}/lday/{sym}.day']),days)
        market = market_features(aligned(read(BASE['price_index']),days).close)
        for sym in names:
            bars = read(sym); q = aligned(bars,days)
            for r in probes:
                if r['symbol'].lower() != sym: continue
                bar=bars[r['tradedate']]
                probe_rows.append(dict(day=r['tradedate'],symbol=sym,open_match=round(float(r['open'])*100)==bar.open,
                                       close_match=round(float(r['close'])*100)==bar.close,volume_match=int(r['volume'])==bar.volume,
                                       amount_relative_error=abs(bar.amount/float(r['amount'])-1)))
            x = stock_features(q,market)
            member = np.array([m in active and sym in active[m] for m in months])
            reason = q.quote_status.copy()
            reason = reason.mask(reason.eq('usable'), 'eligible')
            reason = reason.mask(reason.eq('eligible') & q.close.rolling(21).count().ne(21), 'short_history')
            reason = reason.mask(reason.eq('eligible') & market.isna().any(axis=1), 'index_history')
            eligible = member & reason.eq('eligible')
            if x.loc[eligible].isna().any().any(): raise ValueError('an eligible signal has a missing factor: '+sym)
            covered = pd.DataFrame({'year':q.index.str[:4], 'reason':reason, 'symbol':sym},index=q.index).loc[member]
            exclusions.append(covered.groupby(['year','reason']).size().rename('count').reset_index())
            bad = covered[covered.reason.ne('eligible')]; misses.append(bad[['symbol','reason']])
            chunks.append(x.loc[eligible].astype('float32').join(labels(q).loc[eligible]).assign(symbol=sym))
    units = pd.DataFrame(probe_rows)
    if len(units)!=6 or not units[['open_match','close_match','volume_match']].all().all() or units.amount_relative_error.max()>1e-4:
        raise ValueError('quote-unit cross-check failed')
    units.to_csv(pub/'quote-unit-check.csv',index=False)
    pd.concat(misses).rename_axis('date').to_csv(private/'exclusions.csv.gz')
    coverage = pd.concat(exclusions).groupby(['year','reason'])['count'].sum().unstack(fill_value=0).reindex(columns=REASONS,fill_value=0)
    coverage['member_days'] = coverage.sum(axis=1); coverage.to_csv(pub/'signal-coverage.csv')
    panel = pd.concat(chunks).rename_axis('date').reset_index().sort_values(['date','symbol'],ignore_index=True)
    if panel.duplicated(['date','symbol']).any() or panel.date.max()>C['last_date'] or len(panel)!=coverage.eligible.sum():
        raise ValueError('invalid panel')
    # Binary, non-executable arrays: allow direct re-use without parsing a large CSV or loading pickles.
    np.savez_compressed(private/'factor-panel.npz', X=panel[FEATURES].to_numpy(dtype='float32'),
                        features=np.array(FEATURES), date=panel.date.to_numpy(dtype='U10'), symbol=panel.symbol.to_numpy(dtype='U8'))
    return panel, coverage
