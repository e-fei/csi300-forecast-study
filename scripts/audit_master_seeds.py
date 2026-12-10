"""Post-hoc seed comparison on frozen predictions. Never fit or change an official account."""
import argparse
import json
from collections import defaultdict
from functools import partial

import numpy as np
import pandas as pd

from account_common import ROOT, recorded, sha
from build_lightgbm_labels import checked, one_symbol, sealed
from check_development_account import verify_tables
from development_eval import daily_rank
from formal_market import EX
from issue_formal import format_file, positions
from master_seed_swap import DELIST, NOTICES, OLD, POST_PERIOD, filings, revalue
from rebalance_signals import schedule, select_limited
from run_development_account import date_range, summarize
from run_formal_ledgers import CF, check_uncorroborated_splits, prepare

PLAN = json.loads((ROOT / 'configs/master-matrix-v1.json').read_bytes())
PARENT = PLAN['final_id']
EVID = ROOT / 'evidence' / PARENT
PRIVATE = ROOT / 'private_runs' / PARENT
KEYS = ['date', 'symbol']
SOURCES = ['scripts/audit_master_seeds.py', 'scripts/master_seed_swap.py', 'scripts/master_formal_results.py', 'scripts/run_formal_ledgers.py',
           'scripts/run_development_account.py', 'scripts/rebalance_signals.py', 'scripts/account_ledger.py',
           'scripts/check_development_account.py', 'scripts/build_lightgbm_labels.py', 'scripts/development_eval.py',
           'configs/master-matrix-v1.json', 'configs/formal-execution-v1.json', 'configs/formal-ledger-v1.json']


def frozen():
    batch = json.loads((ROOT / 'evidence' / PLAN['run_id'] / 'batch.json').read_bytes())
    result = json.loads(checked(EVID / 'result.json', batch['formal_result_sha256']).read_bytes())
    seal = json.loads(checked(EVID / 'forecasts-seal.json', result['forecasts_seal_sha256']).read_bytes())
    weights = json.loads(checked(EVID / 'weights-seal.json', seal['weights']).read_bytes())['weights']
    assert batch['stage'] == 'complete' and result['status'] == 'success'
    assert seal['issued_sha256'] == result['private_files']['issued.csv.gz']
    full = pd.read_csv(checked(PRIVATE / 'issued.csv.gz', seal['issued_sha256']), float_precision='round_trip')
    common = full[KEYS + ['close']].rename(columns={'close': 'close_yuan'})
    assert not common.duplicated(KEYS).any() and len(common) == seal['rows'] and PLAN['seeds'] == list(range(5))
    folder = PRIVATE / 'cutoff' / 'issued'
    ens = json.loads((folder / 'full-ensemble.json').read_bytes())
    seeds = {}
    for i in PLAN['seeds']:
        key = f'full-s{i}'; stamp = json.loads((folder / (key + '.json')).read_bytes())
        assert stamp['sha256'] == ens['parents'][i] and stamp['issued'] == len(full)
        assert all(stamp['weights'][t] == weights[f'cutoff-{key}-{t}'] for t in PLAN['tasks'])
        df = pd.read_csv(checked(folder / (key + '.csv.gz'), stamp['sha256']), float_precision='round_trip')
        pd.testing.assert_frame_equal(df[common.columns], common, check_exact=True)
        np.testing.assert_array_equal(df.rank_position, positions(df, 'rank_score'))
        seeds[str(i)] = df
    np.testing.assert_array_equal(np.mean([d.predicted_close_t5_yuan for d in seeds.values()], axis=0), full.master_yuan)
    np.testing.assert_array_equal(np.mean([d.percentile for d in seeds.values()], axis=0), full.master_score)
    np.testing.assert_array_equal(positions(full, 'master_score'), full.master_rank)
    seeds['ensemble'] = common.assign(predicted_close_t5_yuan=full.master_yuan, rank_score=full.master_score,
                                      rank_position=full.master_rank)
    return seeds, full, result, ens['parents']


def outcomes(full, market, warnings):
    """Attach realized evaluation labels only. The trading loop never receives this table."""
    meta, h = sealed(CF['quote_run']); assert h == CF['quote_manifest']
    name = 'quote-projection.csv.gz'
    quotes = pd.read_csv(checked(ROOT / 'private_runs' / CF['quote_run'] / name, meta['private_files'][name]))
    cal = market.calendar; events = defaultdict(list); previous = dict(zip(cal[1:], cal))
    for rec, group in market.events.items():
        for e in group:
            events[e['symbol']].append((rec, e['ex'], float(e['cash']), float(e['bonus'] + e['cap']), not e.get('problem')))
    for sym, ex in warnings:
        if ex in previous:
            events[sym].append((previous[ex], ex, 0., 0., False))
    labels = []
    for sym, group in quotes.groupby('symbol'):
        q = group.set_index('date').reindex(cal)
        a = q[['tdx_open', 'tdx_close', 'rq_open', 'rq_close', 'rq_prev']].to_numpy(dtype=float) / 100
        a[a <= 0] = np.nan; a[q.halt.eq(True).to_numpy(dtype=bool)] = np.nan
        _, gross, _, _ = one_symbol(cal, a[:, 0], a[:, 1], a[:, 2:], events[sym])
        labels.append(pd.DataFrame(dict(date=cal, symbol=sym, gross=gross)))
    exam = full[KEYS + ['target_date_in_period']].merge(pd.concat(labels), on=KEYS, how='left', validate='one_to_one')
    assert exam.date.map(dict(zip(cal, cal[5:]))).equals(exam.target_date_in_period)
    good = quotes.loc[~quotes.halt & quotes.tdx_close.gt(0) & quotes.tdx_close.eq(quotes.rq_close), KEYS + ['rq_close']]
    exam = exam.merge(good.rename(columns={'date': 'target_date_in_period'}), on=['target_date_in_period', 'symbol'],
                      how='left', validate='many_to_one')
    pd.testing.assert_frame_equal(exam[KEYS], full[KEYS])
    return exam


def check_control(rows, book, result):
    def read(name):
        return pd.read_csv(checked(PRIVATE / name, result['private_files'][name]), float_precision='round_trip')

    ref = read('five-accounts.csv').query("model == 'master'").iloc[0]
    for col in ('final_yuan', 'return_pct', 'max_dd_pct', 'frictions_yuan', 'orders'):
        np.testing.assert_allclose(rows[col], ref[col], rtol=0, atol=1e-10)
    price = read('five-day-price.csv').query("model == 'master' and subset == 'all'").iloc[0]
    rank = read('rank-scores.csv').query("model == 'master'").iloc[0]
    assert (rows['price_n'], rows['rank_n'], rows['rank_days']) == (price.common_stock_days, rank.scored, rank.days)
    np.testing.assert_allclose([rows['mae_yuan'], rows['mean_daily_rank_ic']],
                               [price.mae_yuan, rank.mean_daily_rank_ic], rtol=0, atol=1e-12)
    for name in ('days', 'orders'):
        old = read(name + '.csv.gz').query("model == 'master'").reset_index(drop=True)
        new = pd.DataFrame(book[name]); pd.testing.assert_frame_equal(new, old[new.columns], check_exact=True)


def run(rid):
    with recorded(rid, SOURCES, 'Descriptive post-hoc audit of every frozen MASTER seed; no selection or refit') as (out, local, meta, log):
        frames, issued, parent, hashes = frozen()
        market, listing, halts, warnings, independent, _ = prepare()
        cal = market.calendar; schedule_map = schedule(cal); exam = outcomes(issued, market, warnings)
        filings(NOTICES)
        # The blocked lot is only a bridge to replay orders. Its stale price is never published as the asset value.
        blocked = halts | {(OLD, d) for d in cal if d >= DELIST}
        assert sorted(issued.date.unique().tolist()) == cal and (cal[0], cal[-1]) == ('2025-10-10', '2026-10-23')
        meta.update(seeds=PLAN['seeds'], seed=None, years=[2025, 2026], period=[cal[0], cal[-1]],
                    frozen_parent=PARENT, parent_result_sha256=sha(EVID / 'result.json'),
                    forecasts_sha256=dict(zip(PLAN['seeds'], hashes)), control='registered five-seed ensemble',
                    asof_swap_filings=NOTICES, post_period_audit_only=POST_PERIOD)
        reports = []; ledgers = defaultdict(list)
        for tag, df in frames.items():
            for d, group in df[df.date.isin(schedule_map)].groupby('date'):
                g = group.sort_values('rank_position'); market.info[tag, d] = (schedule_map[d], list(zip(g.symbol, g.rank_position, g.close_yuan)))
            book = date_range(market, cal[0], cal[-1], 2025, tag, listing, blocked, partial(select_limited, cap=EX['ranking_exit_cap']))
            check_uncorroborated_splits(pd.DataFrame(book['positions']), cal, warnings)
            metrics = dict(account='posthoc', model=tag, **summarize(book))
            tables = {k: pd.DataFrame(v).assign(account='posthoc', model=tag) for k, v in book.items() if v}
            if 'equities' not in tables:
                tables['equities'] = pd.DataFrame(columns=['account', 'model', 'date', 'symbol', 'event'])
            audit, = verify_tables(*(tables[k] for k in ('days', 'orders', 'positions', 'equities')),
                                   pd.DataFrame([metrics]), group_key='account', prefunded=True, market_inputs=independent)
            assert audit['max_nav_difference_cent'] == 0 and audit['days'] == len(cal)
            err = (df.predicted_close_t5_yuan - exam.rq_close / 100).abs().dropna()
            scored = exam[['date', 'gross']].rename(columns={'gross': 'actual'}).assign(score=df.rank_score).dropna()
            ic = daily_rank(scored, 10).dropna()
            metrics.update(price_n=len(err), mae_yuan=err.mean(), rank_n=len(scored), rank_days=len(ic), mean_daily_rank_ic=ic.mean())
            scenarios, days, claims = revalue(book, market, independent[0])
            row = {k: metrics[k] for k in ('model', 'start', 'end', 'sessions', 'orders', 'filled_orders', 'frictions_yuan',
                                           'benchmark_pct', 'price_n', 'mae_yuan', 'rank_n', 'rank_days', 'mean_daily_rank_ic')}
            for label, series in zip(('floor', 'ceil'), scenarios):
                summary = summarize(dict(book, days=series))
                for name in ('final_yuan', 'return_pct', 'max_dd_pct', 'peak', 'trough'):
                    row[name + '_' + label] = summary[name]
                row['profit_yuan_' + label] = (series[-1]['nav_cent'] - series[0]['nav_cent']) / 100
            row.update(old_record_units=claims[0]['old_units'] if claims else 0, max_nav_difference_cent=0)
            if tag == 'ensemble':
                assert not claims
                check_control(metrics, book, parent)
            else:
                ledgers['days'].append(pd.DataFrame(days).assign(seed=tag))
                ledgers['orders'].append(tables['orders'])
                actual = tables['positions']; ledgers['positions'].append(actual[~(actual.symbol.eq(OLD) & actual.date.ge(DELIST))])
                ledgers['equities'].append(tables['equities'])
                if claims:
                    ledgers['swap-claims'].append(pd.DataFrame(claims).assign(seed=tag))
            reports.append(row)
        result = pd.DataFrame(reports)
        assert result[['price_n', 'rank_n', 'rank_days']].nunique().eq(1).all()
        filings(POST_PERIOD)  # Retrospective corroboration only, after every account and score is fixed.
        for k, parts in ledgers.items():
            format_file(pd.concat(parts, ignore_index=True), local / (k + '.csv.gz'))
        format_file(result, out / 'comparison.csv')
        singles = result[result.model != 'ensemble']; meta.update(seed_closes=int(singles.sessions.sum()),
            seed_orders=int(singles.orders.sum()), max_nav_difference_cent=0, registered_control_reproduced=True)
        log(result[['model', 'final_yuan_floor', 'final_yuan_ceil', 'max_dd_pct_floor', 'mae_yuan', 'mean_daily_rank_ic']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    run(parser.parse_args().run_id)
