"""Run the preregistered 36 historical accounts on frozen D31 predictions, without refitting."""
import argparse
from collections import defaultdict
from itertools import product
import json
import re
import subprocess
import sys

import pandas as pd

from a3_listing_event import corroborated_listing
from account_common import AC, RAW, ROOT, recorded
from account_market import Market, check_inputs
from build_lightgbm_labels import checked, save, sealed
from check_development_account import verify_tables
from fetch_issuer_halts import resolve
from fetch_model_history import LOCK, input_sources
from historical_gap_quotes import disclosures
from plot_portfolio_ablation import render
from portfolio_policies import audit_budgets, check_decisions, exit_selector, fit_static, market_with_budget, supplemental_metrics
from rebalance_signals import schedule
from run_development_account import EXTRA, SOURCES, corporate_evidence, one, summarize
from run_history_repair import P as REPAIR, V as REV, decision_table


CONFIG = 'configs/portfolio-a3-v1.json'
CFG = json.loads((ROOT/CONFIG).read_bytes())
CODE = [*SOURCES, CONFIG, *([str(EXTRA.relative_to(ROOT))] if EXTRA.exists() else []), 'configs/history-repair-v1.json', 'configs/lightgbm-revision-v1.json',
        'configs/development-model-v1.json', 'configs/development-env-v1.txt', 'scripts/build_lightgbm_labels.py',
        'scripts/fetch_issuer_halts.py', 'scripts/historical_gap_quotes.py', 'scripts/check_development_account.py',
        'scripts/run_history_repair.py', 'scripts/portfolio_policies.py', 'scripts/plot_development.py', 'scripts/a3_listing_event.py',
        'scripts/plot_portfolio_ablation.py', 'scripts/run_portfolio_ablation.py', 'tests/test_portfolio_ablation.py']


def load_inputs():
    parent, digest = sealed(CFG['parent'])
    if digest != CFG['parent_manifest'] or parent['execution'] != CFG['execution']:
        raise ValueError('wrong frozen parent')
    cal, _, gaps, lock = input_sources()
    if gaps or cal[-1] != '2024-12-31' or lock != json.loads(LOCK.read_bytes()):
        raise ValueError('historical input lock')
    scores_path = ROOT/'private_runs'/CFG['parent']/'issued.csv.gz'
    scores = pd.read_csv(checked(scores_path, parent['private_files'][scores_path.name]), float_precision='round_trip')
    expected_dates = [d for d in cal if int(d[:4]) in CFG['years']]
    if sorted(scores.date.unique()) != expected_dates:
        raise ValueError('future or missing dates in issued scores')
    dates = {d: next_d for y in CFG['years'] for d, next_d in schedule([dd for dd in expected_dates if int(dd[:4]) == y]).items()}
    for fold in parent['folds']:
        y = fold['year']; yearly = scores[scores.date.str.startswith(str(y))]
        if not (fold['last_training_answer'] < f'{y}-01-01' and len(yearly) == fold['issued'] and yearly.date.min() == fold['first_evaluation']):
            raise ValueError('score set vs historical training fold')
    info = {key: group for key, group in decision_table(scores, dates).items() if key[0] in CFG['rankers']}
    if len(info) != len(dates)*len(CFG['rankers']) or check_inputs(REV['data_parent']) != parent['market_manifest']:
        raise ValueError('market or ranking table mismatch')
    market = Market(info)
    if market.calendar != cal:
        raise ValueError('wrong trading calendar')
    listing, halts = corporate_evidence(cal, REV['notices_parent'])
    hm, hhash = sealed(REPAIR['halts_run'])
    if hhash != parent['halt_manifest']:
        raise ValueError('wrong suspension data')
    path = checked(ROOT/'evidence'/REPAIR['halts_run']/'verified.json', hm['public_files']['verified.json'])
    notices = json.loads(path.read_bytes())
    for row in notices['notices'].values():
        checked(RAW/'market-notices'/row['file'], row['sha256'])
    disclosures(REPAIR)
    for intervals in (notices['intervals'], REPAIR['valuation_only_halts']):
        halts.update(resolve(market, intervals))
    return parent, market, listing, halts


def compare_references(tables, ref_ids, parent):
    # Every row, not just the six terminal balances. Keep same-session order sequence intact.
    keys = {'days': ['date'], 'orders': ['date'], 'positions': ['date','symbol'], 'decisions': ['signal_date','symbol'],
            'equities': ['date','symbol','event'], 'stale_marks': ['date','symbol']}
    counts = {}
    for name, order in keys.items():
        fname = name+'.csv.gz'; path = ROOT/'private_runs'/CFG['parent']/fname
        before = pd.read_csv(checked(path, parent['private_files'][fname]), float_precision='round_trip')
        before = before[before.model.isin(CFG['rankers'])]
        current = tables[name]; current = current.loc[current.account.isin(ref_ids), before.columns]
        def normalized(frame):
            return frame.sort_values(['year','model',*order], kind='stable').reset_index(drop=True)
        pd.testing.assert_frame_equal(normalized(before), normalized(current), check_dtype=False, check_exact=False, rtol=0, atol=1e-9)
        counts[name] = len(before)
    return counts


def run(rid, fetch_listing=False):
    with recorded(rid, CODE, CFG['scope']) as (out, local, meta, log):
        if not __debug__:
            raise RuntimeError('independent audits require assertions enabled')
        if not (CFG['years'] == AC['years'] == REPAIR['years'] and CFG['slots'] == AC['slots'] == REV['top']
                and CFG['buffer'] == AC['hold_buffer'] == REV['hold'] and CFG['ranking_exit_cap'] == REPAIR['turnover_limit']
                and CFG['slippage_bp'] == AC['slippage_bp'] and CFG['decision_every_sessions'] == 5 and CFG['execution'] == 'prefunded'):
            raise ValueError('unexpected portfolio controls')
        parent, market, listing, halts = load_inputs()
        event = CFG['listing_event']; listing = corroborated_listing(market, listing, event, fetch_listing)
        tested_listing = {**listing, (event['symbol'],event['ex']): market.calendar[market.calendar.index(event['listing'])+1]}
        meta['listing_sensitivity'] = []
        calibrations = {y: fit_static(market.vol, y, CFG['static_start']) for y in CFG['years']}
        if any(cal['median_vol'] != market.typical[y] for y, cal in calibrations.items()):
            raise ValueError('different median from D31')
        oracle = audit_budgets(market.total, calibrations, CFG['static_start'])
        meta.update(score_parent=CFG['parent'], parent_manifest=CFG['parent_manifest'], issued_sha256=parent['private_files']['issued.csv.gz'],
                    market_manifest=parent['market_manifest'], halt_manifest=parent['halt_manifest'], execution=CFG['execution'], account_group='account',
                    calibration=calibrations, fits=0, score_parent_seed=parent['seed'], pandas=pd.__version__)
        log('Sealed historical scores loaded. Three pre-year static budgets independently verified from past index closes.')
        grid = list(product(CFG['years'], CFG['rankers'], CFG['budgets'], CFG['exits']))
        if len(set(grid)) != len(grid) or len(grid) != 36:
            raise ValueError('unexpected preregistered roster')
        results, refs, issues = [], [], []; frames = defaultdict(list)
        for y, model, budget, exits in grid:
            key = f'{y}-{model}-{budget}-{exits}'; tags = dict(year=y, model=model, account=key)
            view = market_with_budget(market, budget, calibrations); select = exit_selector(exits, CFG['ranking_exit_cap'])
            try:
                book = one(view, y, model, listing, halts, select, execution=CFG['execution'])
            except ValueError as exc:
                issues.append((key, str(exc))); continue
            if any(r['event']=='ex' and r['date']==event['ex'] and r['symbol']==event['symbol'] for r in book['equities']):
                delayed = one(view, y, model, tested_listing, halts, select, execution=CFG['execution'])
                diffs = [abs(r['nav_cent']-s['nav_cent']) for r,s in zip(book['days'],delayed['days'],strict=True)]
                meta['listing_sensitivity'].append(dict(account=key, orders_identical=book['orders']==delayed['orders'],
                        max_daily_nav_diff_cent=max(diffs), ex_date_shares_sold=sum(o['filled'] for o in book['orders']
                        if o['date']==event['listing'] and o['symbol']==event['symbol'] and o['side']=='sell')))
            policy = check_decisions(book, market, y, model, budget, exits, oracle[y], CFG)
            stats = summarize(book)
            results.append(dict(**tags, budget=budget, exit_rule=exits, **stats, **policy, **supplemental_metrics(book, stats)))
            if (budget, exits) == (CFG['reference']['budget'], CFG['reference']['exits']):
                refs.append(key)
            for name, rows in book.items():
                if rows:
                    frames[name].append(pd.DataFrame(rows).assign(**tags))
        if issues:
            raise ValueError('Unresolved inputs; no partial comparison published: '+str(issues))
        if len(refs) != 6:
            raise ValueError('missing references')
        # Verify the serialized results, as later readers will see them.
        tables = {}
        for name, parts in frames.items():
            path = local/(name+'.csv.gz'); save(pd.concat(parts, ignore_index=True), path)
            tables[name] = pd.read_csv(path, float_precision='round_trip')
        meta['reference_accounts'] = refs; meta['reference_rows'] = compare_references(tables, refs, parent)
        log('Six unchanged D31 accounts match the original daily balances, decisions, orders, positions, entitlements and suspension marks.')
        results = pd.DataFrame(results)
        audited = verify_tables(*(tables[k] for k in ('days','orders','positions','equities')), results, prefunded=True, group_key='account')
        meta['reconciliation'] = dict(accounts=len(audited), closing_balances=sum(r['days'] for r in audited), orders=sum(r['orders'] for r in audited),
                                      max_nav_difference_cent=max(r['max_nav_difference_cent'] for r in audited), checked_decision_dates=int(results.decision_dates.sum()))
        test = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests'], cwd=ROOT, text=True, capture_output=True)
        if test.returncode:
            raise RuntimeError('regression suite failed: '+test.stderr)
        meta['passed_tests'] = int(re.search(r'Ran (\d+) tests?', test.stderr)[1])
        save(results, out/'comparison.csv'); render(out/'comparison.csv', out/'comparison.svg', rid)
        log(f"All 36 accounts independently reconciled: {meta['reconciliation']}; {meta['passed_tests']} tests passed.")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--run-id', required=True)
    p.add_argument('--fetch-listing-source',action='store_true'); a = p.parse_args(); run(a.run_id, a.fetch_listing_source)
