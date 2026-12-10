"""D30: read the frozen development accounts; no model fitting or formal-period data."""
import argparse
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import run_development_account as engine
from account_common import AC, RAW, ROOT, sha
from account_market import Market, check_inputs
from build_lightgbm_labels import checked, sealed
from check_development_account import verify
from development_panel import FEATURES
from fetch_issuer_halts import resolve
from fetch_lightgbm_actions import V
from fetch_model_history import LOCK, input_sources, prev_month
from rebalance_signals import schedule, select_limited
from run_revised_lightgbm_account import blind_table


ACCOUNT = 'lgb-account-20261128-b'
MAIN = 'relative_limited'
FEE_COLS = ['commission_cent', 'transfer_cent', 'stamp_cent', 'slippage_cent', 'dividend_tax_cent']


def need(condition, message):
    if not condition:
        raise ValueError(message)


def local(run, manifest, name):
    hashes = manifest.get('private_files', manifest.get('private_sha256'))
    return checked(ROOT / 'private_runs' / run / name, hashes[name])


def price_checks(model, meta, days, snaps):
    result = []
    annual = pd.read_csv(checked(ROOT/'evidence'/model/'price-by-year.csv', meta['public_sha256']['price-by-year.csv'])).set_index(['year','model'])
    with np.load(local(model, meta, 'factor-panel.npz'), allow_pickle=False) as panel:
        np.testing.assert_array_equal(panel['features'], FEATURES)
    for y in V['years']:
        f = pd.read_csv(local(model, meta, f'issued/{y}.csv.gz'), float_precision='round_trip')
        for col, shift in [('price_date', 5), ('entry_date', 1), ('rank_date', 6)]:
            expected = f.date.map(dict(zip(days, days[shift:])))
            np.testing.assert_array_equal(f[col].fillna('outside'), expected.fillna('outside'))
        for d, g in f.groupby('date'):
            stamp, names = snaps[prev_month(d)]
            need(stamp < d and set(g.symbol) <= set(names), 'future membership in signals')
        scored = f[f.price_status.eq('scored')]; need(scored.price_date.str[:4].eq(str(y)).all(), 'immature score')
        np.testing.assert_array_equal(scored.close, scored.unchanged__price_yuan)
        errors = {}
        for name in ('unchanged','ridge','lightgbm'):
            ae = (scored[name+'__price_yuan'] - scored.future_close).abs()
            values = [ae.mean(), (100 * ae / scored.close).mean()]
            np.testing.assert_allclose(values, annual.loc[(y,name), ['mae_yuan','norm_mae_pct']], rtol=1e-9)
            errors[name] = dict(mae_yuan=float(values[0]), normalized_pct=float(values[1]))
        year = dict(year=y, scored=len(scored), issued=len(f), metrics=errors,
                    haitong_600837_predictions=int(f.symbol.eq('sh600837').sum()))
        for metric in ('normalized_pct','mae_yuan'):
            year[metric+'_difference_pct'] = 100 * (errors['lightgbm'][metric] / errors['unchanged'][metric] - 1)
        result.append(year)
    return result


def secondary_coverage(label_run, expected_manifest, orders, market, info):
    lm, lh = sealed(label_run); need(lh==expected_manifest, 'label source mismatch')
    labels = pd.read_csv(local(label_run,lm,'labels.csv.gz'),usecols=['date','symbol','status'])
    sizes = labels.groupby('symbol').size(); known = set(labels.loc[labels.status.eq('ok'),'symbol'])
    no_target = set(sizes.index)-known
    # Scan the whole secondary download, not just a trading-universe projection. No prices or future outcomes read.
    full = checked(RAW/'daily-source.csv', AC['hf_sha256']); seen = set()
    for chunk in pd.read_csv(full,usecols=['code','date'],chunksize=400000):
        seen.update(chunk.loc[chunk.date.between('2017-11-01','2024-12-31'),'code'].unique())
    absent = {s for s in sizes.index if s[2:]+'.'+s[:2].upper() not in seen}
    examples = {}
    for s in ('sh600837','sh600297'):
        named = orders[orders.symbol.eq(s)]
        in_pool = sum(1 for (head,d),(_,rows) in info.items() if head=='relative' and s[2:] in market.pool[d] and any(stock==s for stock,_,_ in rows))
        examples[s] = dict(stock_days=int(sizes.get(s,0)), valid_labels=int(labels.symbol.eq(s).where(labels.status.eq('ok'),False).sum()),
                           missing_from_secondary=s in absent,eligible_rebalance_days=in_pool,
                           primary_missing_limit_buys_by_year={str(y):int((named.year.eq(y)&named.side.eq('buy')&named.reason.eq('missing_published_limits')).sum()) for y in V['years']},
                           primary_fills=int(named.filled.gt(0).sum()))
    return dict(secondary_sha256=AC['hf_sha256'],matched_primary_symbols=len(sizes),no_verified_label_symbols=len(no_target),
                no_verified_label_stock_days=int(sizes.loc[sorted(no_target)].sum()),no_secondary_symbols=len(absent),
                missing_from_secondary_and_no_labels=len(absent & no_target), public_examples=examples)


def funding(days, orders):
    prior = days.set_index('date').cash_cent
    buys = orders[(orders.side == 'buy') & (orders.filled > 0)].copy()
    buys['debit'] = buys.gross_cent + buys[FEE_COLS].sum(axis=1)
    debit = buys.groupby('signal_date').debit.sum()
    return int((debit > prior.reindex(debit.index)).sum())


def replay(m, listing, halts, y, bp, strict, ref_days, ref_orders):
    with patch.dict(AC, slippage_bp=bp):
        data = engine.one(m, y, 'relative', listing, halts, partial(select_limited, cap=V['turnover_limit']),
                          execution='prefunded' if strict else 'legacy_sell_first')
    days = pd.DataFrame(data['days']); orders = pd.DataFrame(data['orders']); pos = pd.DataFrame(data['positions'])
    equity = pd.DataFrame(data['equities']); stats = engine.summarize(data)
    v = pos.groupby('date').market_cent.sum().reindex(days.date, fill_value=0).to_numpy()
    np.testing.assert_array_equal(days.cash_cent + v + days.receivable_cent, days.nav_cent)
    flows = orders.gross_cent.where(orders.side.eq('sell'), -orders.gross_cent) - orders[FEE_COLS].sum(axis=1)
    flow = flows.groupby(orders.date).sum().add(equity.groupby('date').cash_cent.sum(), fill_value=0)
    np.testing.assert_array_equal(AC['initial_cent'] + flow.reindex(days.date,fill_value=0).cumsum(), days.cash_cent)
    dependent = funding(days, orders)
    if strict:
        need(dependent == 0, 'strict policy used same-open sale proceeds')
        held = {d:set(g.symbol) for d,g in pos.groupby('date')}
        for d,g in orders[(orders.side == 'buy') & (orders.filled > 0)].groupby('signal_date'):
            need(len(held.get(d,set()) | set(g.symbol)) <= AC['slots'], 'strict policy used same-open sale slots')
            need((g.open_cent <= g.buy_cap_cent).all(), 'own limit violated')
    elif bp == AC['slippage_bp']:
        pd.testing.assert_frame_equal(orders, ref_orders[orders.columns].reset_index(drop=True), check_dtype=False, check_exact=True)
        np.testing.assert_array_equal(days.nav_cent, ref_days.nav_cent)
    return dict(year=y, execution='prefunded_cash_and_slots' if strict else 'published_sell_first', per_side_slippage_bp=bp,
                return_pct=round(stats['return_pct'],6), final_yuan=stats['final_yuan'], costs_yuan=stats['frictions_yuan'],
                exposure_pct=round(stats['exposure_pct'],4), days_requiring_same_open_sale_cash=dependent)


def audit():
    am, ah = sealed(ACCOUNT); tr=am['training_run']; tm, th=sealed(tr); model=V['model_parent']; mm, mh=sealed(model)
    timing = json.loads((ROOT/'evidence/lgb-timing-audit.json').read_bytes())
    need(timing['status']=='pass' and (ah,th,mh)==tuple(timing['sources'][k] for k in ('account','training','price')), 'D29 parent mismatch')
    need(check_inputs(am['data_run'])==am['input_manifest'], 'market inputs mismatch')
    days, snaps, missing, lock = input_sources()
    need(not missing and lock==json.loads(LOCK.read_bytes()) and days[-1]=='2024-12-31', 'development lock')
    prices = price_checks(model,mm,days,snaps)
    orders = pd.read_csv(local(ACCOUNT,am,'orders.csv.gz')); closes = pd.read_csv(local(ACCOUNT,am,'days.csv.gz'))
    # Second-source open and historical bands, joined to the actual orders (not today's stock list).
    bands = pd.read_csv(RAW/'daily-trading.csv.gz'); bands['symbol'] = bands.code.str[-2:].str.lower() + bands.code.str[:6]
    r = orders.merge(bands[['date','symbol','open','high_limit','low_limit']], on=['date','symbol'],how='left',validate='many_to_one')
    prev = dict(zip(days[1:],days)); need(r.date.map(prev).eq(r.signal_date).all(),'non-next-session order')
    f = r[r.filled.gt(0)]; cols=['open','high_limit','low_limit']; need(f[cols].notna().all().all(),'missing quote/limits on fill')
    op, hi, lo = (f[c].mul(100).round().astype(int) for c in cols)
    need(op.eq(f.open_cent).all() and (lo<=op).all() and (op<=hi).all() and lo.gt(0).all(), 'wrong open or band')
    bad_buy=int((f.side.eq('buy') & op.ge(hi)).sum()); bad_sell=int((f.side.eq('sell') & op.le(lo)).sum())
    need(bad_buy==bad_sell==0,'filled against adverse limit')
    independent = verify(ACCOUNT)
    info={}
    for y in V['years']:
        inputs=pd.read_csv(local(tr,tm,f'orders-input-{y}.csv.gz'),float_precision='round_trip')
        info.update(blind_table(inputs,schedule([d for d in days if d[:4]==str(y)])))
    m = Market(info); listing,halts = engine.corporate_evidence(days,am['notice_run'])
    hm,hh=sealed(am['issuer_halts_run']); need(hh==am['issuer_halts_manifest'],'halt evidence mismatch')
    spec=checked(ROOT/'evidence'/am['issuer_halts_run']/'verified.json',hm['public_files']['verified.json'])
    halts.update(resolve(m,json.loads(spec.read_bytes())['intervals']))
    main_orders = orders[orders.model.eq(MAIN)]; main_closes=closes[closes.model.eq(MAIN)]
    coverage = secondary_coverage(tm['labels'],tm['label_manifest'],main_orders,m,info)
    counts=[]; stresses=[]
    for y in V['years']:
        o=main_orders[main_orders.year.eq(y)]; d=main_closes[main_closes.year.eq(y)]
        counts.append(dict(year=y,orders=len(o),blotter_dates=int(o.date.nunique()),filled=int(o.filled.gt(0).sum()),
                           rejected=int(o.filled.eq(0).sum()),costs_yuan={c[:-5]:float(o[c].sum()/100) for c in FEE_COLS},
                           bought_yuan=float(o.loc[o.side.eq('buy'),'gross_cent'].sum()/100),
                           sold_yuan=float(o.loc[o.side.eq('sell'),'gross_cent'].sum()/100)))
        for strict in (False,True):
            for bp in (5,10):
                stresses.append(replay(m,listing,halts,y,bp,strict,d,o))
    return dict(run_id='teacher-execution-v1',scope='2022/23/24 development only; same frozen scores, no training. Prices in yuan.',
                code_sha256=sha(Path(__file__)), frozen_inputs=timing['sources'], feature_names=FEATURES, prices=prices,
                median_normalized_relative_difference_pct=float(np.median([p['normalized_pct_difference_pct'] for p in prices])),
                universe=dict(previous_month_snapshots=len(lock['months']),historical_main_board_names=lock['unique_main_board_symbols'],missing_from_archive=len(missing),secondary_coverage=coverage),
                ledger=dict(accounts=len(independent),orders=len(r),filled=len(f),same_day_signal_fills=0,buy_at_upper=bad_buy,sell_at_lower=bad_sell,
                            rejected_as_adverse=int(r.reason.eq('adverse_open_limit').sum()),max_nav_difference_cent=max(x['max_nav_difference_cent'] for x in independent),primary=counts),
                scenarios=stresses)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--output',type=Path,help='Optional new aggregate JSON. Default: stdout only.')
    args=ap.parse_args()
    if not __debug__: raise RuntimeError('Independent verifier needs assertions on')
    text=json.dumps(audit(),ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if args.output:
        with args.output.open('x') as out: out.write(text)
    print(text,end='')
