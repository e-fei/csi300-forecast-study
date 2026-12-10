"""Replay the three fixed historical rankers and attribute actual MASTER replacements."""
import argparse
from collections import defaultdict
from copy import copy
from decimal import Decimal
from functools import partial
import json
from unittest.mock import patch

import numpy as np
import pandas as pd

from a3_listing_event import corroborated_listing
from account_common import AC, ROOT, recorded, sha
from build_lightgbm_labels import checked, save, sealed
from check_development_account import verify_tables
from rebalance_signals import schedule, select_limited
from run_development_account import date_range, summarize
from run_portfolio_ablation import CFG, CODE, load_inputs
from train_cutoff_candidates import historical_targets
from validate_rank_risk_history import FACTOR_PACK, MODEL_RUN, load_factors, load_scores

YEARS = (2022, 2023, 2024)
MODELS = ('repaired_labels', 'master', 'mom75_lowvol25')
SCENARIOS = (('base', 5, 1), ('double_cost', 5, 2), ('ten_sessions', 10, 1))
FEES = ['commission_cent', 'transfer_cent', 'stamp_cent', 'slippage_cent', 'dividend_tax_cent']
HISTORY = ROOT / 'private_runs' / 'master-matrix-20261129-a'
LOWVOL_RUN = 'master-explore-20261206-d'


def load_rankings(parent, meta):
    folder = ROOT/'private_runs'/CFG['parent']
    filename = 'issued.csv.gz'
    repaired = pd.read_csv(checked(folder/filename, parent['private_files'][filename]),
                           usecols=['date','symbol','close','repaired_labels'], float_precision='round_trip')
    meta['ranking_inputs'] = {'repaired': parent['private_files'][filename]}
    model_meta, model_hash = sealed(MODEL_RUN.name)
    meta['ranking_inputs']['momentum_and_features_manifest'] = model_hash
    checked(FACTOR_PACK, model_meta['private_sha256'][FACTOR_PACK.name])
    for year in YEARS:
        name = f'issued/{year}.csv.gz'
        checked(MODEL_RUN/name, model_meta['private_sha256'][name])
    lowvol = load_scores(load_factors())[ ['date','symbol','close','mom75_lowvol25'] ]
    parts = []
    for year in YEARS:
        p = HISTORY/str(year)/'issued'/'full-ensemble.csv.gz'
        seal = json.loads((p.parent/'full-ensemble.json').read_bytes())
        frame = pd.read_csv(checked(p, seal['sha256']), float_precision='round_trip')
        assert len(frame) == seal['issued']
        meta['ranking_inputs'][f'master_{year}'] = seal['sha256']
        parts.append(frame.rename(columns={'close_yuan':'close', 'rank_position':'master_rank'}))
    master = pd.concat(parts, ignore_index=True)
    # Sort ascending on the negative rank score, as with the other signals (best score first).
    master['master'] = -master.master_rank
    return dict(repaired_labels=repaired, master=master, mom75_lowvol25=lowvol)


def reference_days(model, year, parent):
    if model == 'master':
        folder = HISTORY/str(year)/'account'
        digest = json.loads((folder/'seal.json').read_bytes())['files']['days.csv.gz']
    else:
        run = CFG['parent'] if model == 'repaired_labels' else LOWVOL_RUN
        manifest = parent if model == 'repaired_labels' else sealed(run)[0]
        folder = ROOT/'private_runs'/run
        digest = manifest['private_files']['days.csv.gz']
    full = pd.read_csv(checked(folder/'days.csv.gz', digest), float_precision='round_trip')
    return full.loc[(full.model == model) & (full.year == year)].set_index('date')


def historical_switches(orders, decisions, labels, calendar):
    # Only executed entries and discretionary rank exits. Re-sizing a retained name is a different decision.
    matched = orders.merge(decisions[['signal_date','symbol','selection','held']],
                           on=['signal_date','symbol'], how='left', validate='one_to_one')
    assert matched.selection.notna().all()
    buys = matched.side.eq('buy') & matched.selection.eq('add') & matched.held.eq(0)
    sells = matched.side.eq('sell') & matched.selection.eq('rank_exit')
    matched = matched.loc[matched.filled.gt(0) & (buys | sells)].copy()
    matched['fees'] = matched[FEES].sum(axis=1)
    matched = matched.merge(labels.rename(columns={'date':'signal_date'}), on=['signal_date','symbol'],
                            how='left', validate='one_to_one')
    sessions = list(calendar)
    entries = []
    for signal, next_open in schedule(sessions).items():
        batch = matched.loc[matched.signal_date.eq(signal)]
        end = sessions.index(signal)+6
        row = dict(signal_date=signal, entry=next_open, exit=sessions[end] if end<len(sessions) else None)
        assert batch.date.eq(next_open).all()
        for side in ('buy','sell'):
            trades = batch.loc[batch.side.eq(side)]
            row[side+'_orders'] = len(trades)
            row[side+'_cent'] = int(trades.gross_cent.sum())
        if not (row['buy_orders'] and row['sell_orders']):
            row['status'] = 'missing_side'
        elif not row['exit']:
            row['status'] = 'horizon_outside_year'
        elif not (batch.status.eq('ok') & batch.gross.notna() & batch.exit.eq(row['exit'])).all():
            row['status'] = 'incomplete_outcomes'
        else:
            row['status'] = 'scored'
            rates = {}
            for side in ('buy','sell'):
                trade = batch[batch.side.eq(side)]
                rates[side] = np.average(trade.gross, weights=trade.gross_cent)
                row[side+'_cost_pct'] = 100*trade.fees.sum()/row[side+'_cent']
            row['matched_cent'] = min(row['buy_cent'], row['sell_cent'])
            row['spread_pct'] = 100*(rates['buy']-rates['sell'])
            row['net_spread_pct'] = row['spread_pct'] - row['buy_cost_pct'] - row['sell_cost_pct']
        entries.append(row)
    return pd.DataFrame(entries)


def run(run_id):
    sources = [*CODE, 'scripts/run_history_sensitivity.py', 'scripts/train_cutoff_candidates.py',
               'scripts/validate_rank_risk_history.py']
    with recorded(run_id, sources, 'Historical sensitivity and actual MASTER replacements') as (out, local, meta, log):
        parent, market, listing, halts = load_inputs()
        listing = corroborated_listing(market, listing, CFG['listing_event'])
        scores = load_rankings(parent, meta)
        labels, _, _ = historical_targets()
        meta.update(scenarios=SCENARIOS, models=MODELS, rankings_refitted=0,
                    parent_manifest=CFG['parent_manifest'], market_manifest=parent['market_manifest'],
                    halt_manifest=parent['halt_manifest'])
        rows, switches, tables = [], [], defaultdict(list)
        selector = partial(select_limited, cap=CFG['ranking_exit_cap'])
        for year in YEARS:
            days = [d for d in market.calendar if d.startswith(str(year))]
            for model in MODELS:
                year_scores = scores[model].loc[scores[model].date.str.startswith(str(year))]
                assert sorted(year_scores.date.unique()) == days and not year_scores.duplicated(['date','symbol']).any()
                for name, interval, scale in SCENARIOS:
                    appointments = schedule(days, interval)
                    view = copy(market)
                    view.info = {}
                    subset = year_scores.loc[year_scores.date.isin(appointments)]
                    ordered = subset.sort_values(['date',model,'symbol'], ascending=[True,False,True])
                    for date, group in ordered.groupby('date'):
                        view.info[model,date] = appointments[date], list(zip(group.symbol, range(1,len(group)+1), group.close))
                    rates = dict(commission=str(Decimal(AC['commission'])*scale), minimum_cent=AC['minimum_cent']*scale,
                                 slippage_bp=AC['slippage_bp']*scale)
                    with patch.dict(AC, rates):
                        book = date_range(view, days[0], days[-1], year, model, listing, halts, selector, interval=interval)
                    account = f'{year}-{model}-{name}'
                    tags = dict(account=account, year=year, model=model, scenario=name, multiplier=scale)
                    frames = {k:pd.DataFrame(v) for k,v in book.items() if v}
                    if name == 'base':
                        original = reference_days(model, year, parent)
                        cols = ['cash_cent','stock_cent','receivable_cent','nav_cent','n_holdings']
                        pd.testing.assert_frame_equal(original[cols], frames['days'].set_index('date')[cols], check_exact=True)
                        if model == 'master':
                            swaps = historical_switches(frames['orders'], frames['decisions'], labels, days)
                            switches.append(swaps.assign(year=year))
                    for k,v in frames.items():
                        tables[k].append(v.assign(**tags))
                    rows.append(dict(**tags, interval=interval, decisions=len(appointments), **summarize(book)))
            log(f'{year} finished. Three base accounts match the archived daily balances.')
        metrics = pd.DataFrame(rows)
        assert len(metrics) == len(YEARS)*len(MODELS)*len(SCENARIOS)
        disk = {}
        for name, parts in tables.items():
            path = local/(name+'.csv.gz')
            save(pd.concat(parts, ignore_index=True), path)
            disk[name] = pd.read_csv(path, float_precision='round_trip')
        audits = []
        for scale in (1,2):
            inputs = [disk[k].loc[disk[k].multiplier.eq(scale)] for k in ('days','orders','positions','equities')]
            audits.extend(verify_tables(*inputs, metrics[metrics.multiplier.eq(scale)], prefunded=True, group_key='account',
                                        commission_slippage_multiplier=scale))
        save(pd.DataFrame(audits), out/'reconciliation.csv')
        save(metrics, out/'comparison.csv')
        detail = pd.concat(switches, ignore_index=True)
        save(detail, local/'master-switch-days.csv')
        summaries = []
        for year, group in detail.groupby('year'):
            valid = group[group.status.eq('scored')]
            summary = dict(year=year, decision_dates=len(group), scored_dates=len(valid),
                           missing_side=int(group.status.eq('missing_side').sum()),
                           outside_year=int(group.status.eq('horizon_outside_year').sum()),
                           incomplete=int(group.status.eq('incomplete_outcomes').sum()),
                           positive_dates=int(valid.net_spread_pct.gt(0).sum()), matched_yuan=valid.matched_cent.sum()/100)
            for col in ('spread_pct','buy_cost_pct','sell_cost_pct','net_spread_pct'):
                summary[col] = np.average(valid[col], weights=valid.matched_cent) if len(valid) else None
            summaries.append(summary)
        save(pd.DataFrame(summaries), out/'master-switches.csv')
        meta.update(reconciled=len(audits), daily_closes=sum(r['days'] for r in audits),
                    orders=sum(r['orders'] for r in audits), max_nav_error_cent=max(r['max_nav_difference_cent'] for r in audits))
        log(f"Verified {len(audits)} accounts. Scored {detail.status.eq('scored').sum()} actual replacement dates.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    run(parser.parse_args().run_id)
