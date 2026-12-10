"""Issue blind, frozen formal forecasts; no realized labels, cash flows or performance calculation."""
import argparse
import json
from zipfile import ZipFile

try:
    import lightgbm as lgb
except OSError as exc:
    if 'libomp' not in str(exc):
        raise
    lgb = None
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from account_common import ROOT, recorded, sha
from build_lightgbm_labels import checked, sealed
from development_panel import FEATURES, aligned, market_features, slice_bars, stock_features
from fetch_model_history import BASE, C, STOCK_ZIP
from formal_members import CONFIG, F, inventory, main_names, members, read
from rebalance_signals import schedule
from stage_formal_inputs import formal_calendar

CODE = [CONFIG, 'configs/development-model-v1.json', 'configs/tdx-intake-v1.json', 'configs/cutoff-fit-v1.json',
        'configs/event-audit-v1.json', 'scripts/issue_formal.py', 'scripts/formal_members.py', 'scripts/stage_formal_inputs.py',
        'scripts/build_lightgbm_labels.py', 'scripts/audit_event_data.py', 'scripts/tdx_daily.py', 'scripts/development_panel.py',
        'scripts/rebalance_signals.py', 'scripts/fetch_model_history.py', 'scripts/fetch_tdx_intake.py', 'scripts/run_tdx_intake.py',
        'tests/test_formal_issue.py']


def frame(days, roster, inv):
    history = [r['day'] for r in read(inv, 'calendar-bridge.json')['rows']]
    if history[-1] != F['cutoff'] or list(roster) != days or history[-1] != days[0]: raise ValueError('calendar boundary')
    dates = history[:-1] + days
    if dates != sorted(set(dates)): raise ValueError('invalid feature calendar')
    pools = {d: main_names(roster[d]) for d in days}
    symbols = sorted(set().union(*pools.values())); chunks = []
    with ZipFile(checked(STOCK_ZIP, BASE['archive_sha256'])) as z:
        paths = {k.replace('\\', '/').lower(): k for k in z.namelist()}
        def quote(s): return aligned(slice_bars(z.read(paths[f'{s[:2]}/lday/{s}.day']), dates), dates)
        market = market_features(quote(BASE['price_index']).close)
        for s in symbols:
            q = quote(s); x = stock_features(q, market)
            ok = q.close.rolling(F['lookback_sessions']).count().eq(F['lookback_sessions']) & market.notna().all(axis=1)
            idx = [d for d in days if s in pools[d] and ok.at[d]]
            if idx: chunks.append(x.loc[idx].astype('float32').assign(close=q.close.loc[idx], symbol=s))
    data = pd.concat(chunks).rename_axis('date').reset_index().sort_values(['date','symbol'], ignore_index=True)
    if data.duplicated(['date','symbol']).any() or not np.isfinite(data[[*FEATURES,'close']]).all().all() or sorted(data.date.unique()) != days:
        raise ValueError('incomplete issue panel')
    return data, {d: len(pools[d]) for d in days}


def positions(rows, column):
    ordered = rows.sort_values(['date',column,'symbol'], ascending=[True,False,True])
    return (ordered.groupby('date').cumcount()+1).reindex(rows.index)


def fitted():
    if lgb is None:
        raise RuntimeError('LightGBM is unavailable; install libomp before issuing tree predictions')
    m, digest = sealed(F['train_run']); folder = ROOT / 'private_runs' / F['train_run']
    if digest != F['train_manifest_sha256'] or m['cutoff'] != F['cutoff'] or m['seed'] != C['seed']:
        raise ValueError('different cutoff fit/seed')
    def path(name): return checked(folder/name, m['private_files'][name])
    ridge = json.loads(path('price-ridge.json').read_bytes())
    trees = [lgb.Booster(model_file=str(path(k+'-lightgbm.txt'))) for k in ('price','ranking')]
    if ridge['features'] != FEATURES or any(t.feature_name()!=FEATURES or t.current_iteration()!=C['rounds'] for t in trees):
        raise ValueError('input order/weights changed')
    return ridge, *trees


def predict(data, models, cal, appointments):
    ridge, price, rank = models; keys = ['date','symbol','close']; r = data[keys].copy()
    x = data[FEATURES].to_numpy(dtype=np.float32); xd = x.astype('float64')
    delta = ((xd - ridge['mean'])/ridge['scale'] * ridge['coef']).sum(axis=1) + ridge['intercept']
    ret = price.predict(x, num_threads=C['threads']); r['unchanged_yuan'] = r.close
    r['ridge_yuan'] = r.close*(1+delta); r['lightgbm_yuan'] = r.close*(1+ret)
    r['momentum20_score'] = data.ret20; r['price_head_score'] = ret; r['repaired_score'] = rank.predict(x,num_threads=C['threads'])
    if not np.isfinite(r.iloc[:,2:].to_numpy()).all() or r[[k+'_yuan' for k in F['price']]].le(0).any().any(): raise ValueError('invalid forecasts')
    for k in F['rank']: r[k+'_rank'] = positions(r, k+'_score')
    r['target_date_in_period'] = r.date.map(dict(zip(cal,cal[C['targets']['price_close_horizon']:])))
    r['next_rebalance_open'] = r.date.map(appointments)
    return r


def format_file(df, path):
    df.to_csv(path, index=False, float_format='%.17g', compression={'method':'gzip','mtime':0,'compresslevel':3} if path.suffix=='.gz' else None)


def run(rid, first=None):
    if lgb is None:
        raise RuntimeError('LightGBM is unavailable; install libomp before issuing tree predictions')
    opening = first is None
    with recorded(rid,CODE,'Frozen formal forecasts only, no evaluation labels or account') as (out,local,m,log):
        cal=formal_calendar(); dates=cal[:1] if opening else cal; appointments=schedule(cal); inv=inventory()
        if (cal[0],cal[1],cal[5],cal[-1]) != (F['cutoff'],'2025-10-13','2025-10-17',F['end']): raise ValueError('formal horizon')
        actual,stats=members(dates,inv,full=not opening); data,counts=frame(dates,actual,inv); models=fitted()
        pred=predict(data,models,cal,appointments)
        if not opening:
            fm,fd=sealed(first)
            if fm.get('mode')!='opening' or fm.get('train_manifest')!=F['train_manifest_sha256'] or fm['source_sha256'][CONFIG]!=sha(ROOT/CONFIG): raise ValueError('incorrect first issue')
            path=checked(ROOT/'private_runs'/first/'issued.csv.gz',fm['private_files']['issued.csv.gz']);prev=pd.read_csv(path,float_precision='round_trip')
            pd.testing.assert_frame_equal(pred[pred.date.eq(cal[0])].reset_index(drop=True),prev,check_dtype=False,check_exact=True)
            # Independently truncate the raw TDX input around a regular and a temporary reconstitution.
            for d in ('2025-12-15','2026-10-19'):
                prefix=dates[:dates.index(d)+1]; short,_=frame(prefix,{t:actual[t] for t in prefix},inv)
                replay=predict(short[short.date.eq(d)].reset_index(drop=True),models,cal,appointments)
                pd.testing.assert_frame_equal(replay,pred[pred.date.eq(d)].reset_index(drop=True),check_exact=True)
            m.update(opening_manifest=fd,causal_replays=[cal[0],'2025-12-15','2026-10-19'])
        coverage=pd.DataFrame({'date':dates,'members':[len(actual[d]) for d in dates],'main_board':[counts[d] for d in dates],
                               'issued':pred.groupby('date').size().reindex(dates).to_numpy(),'rebalance':[int(d in appointments) for d in dates]})
        coverage['missing_21_valid_sessions']=coverage.main_board-coverage.issued
        format_file(pred,local/'issued.csv.gz');format_file(coverage,out/'coverage.csv')
        m.update(mode='opening' if opening else 'period',years=sorted({int(d[:4]) for d in dates}),period=[dates[0],dates[-1]],seed=C['seed'],
                 train_manifest=F['train_manifest_sha256'],raw_tdx_sha256=BASE['archive_sha256'],input_inventory=F['inventory_sha256'],
                 roster=stats,counts=dict(sessions=len(dates),stock_session_rows=len(pred),price_predictions=len(pred)*len(F['price']),
                 priced_horizon_rows=int(pred.target_date_in_period.notna().sum()),closes_for_rebalance=int(coverage.rebalance.sum())),
                 formal_orders=0,performance_scored=False,versions=dict(lightgbm=lgb.__version__,pandas=pd.__version__,numpy=np.__version__))
        log(f'{len(pred):,} stock-session predictions sealed over {len(dates)} signal close(s), with three prices and three rankings each. No realized outcome read for scoring.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--run-id',required=True); ap.add_argument('--extend-from'); args=ap.parse_args()
    with threadpool_limits(limits=C['threads']): run(args.run_id,args.extend_from)
