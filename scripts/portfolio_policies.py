"""Budget and turnover switches for the frozen-score development experiment."""
from copy import copy
from functools import partial
from math import isclose, isfinite, sqrt
from statistics import fmean, median, pstdev, stdev

from rebalance_signals import select_limited, select_targets


def budget_fraction(typical, vol):
    if not (isfinite(typical) and typical > 0 and isfinite(vol) and vol >= 0):
        raise ValueError('invalid index volatility')
    return min(1., typical / vol) if vol else 1.


def fit_static(vol, year, start):
    if not vol.index.is_unique or not vol.index.is_monotonic_increasing:
        raise ValueError('unordered or duplicate risk history')
    train = vol.loc[start:f'{year - 1}-12-31']
    if train.empty or not all(isfinite(v) and v >= 0 for v in train):
        raise ValueError('missing pre-year volatility')
    typical = float(train.median())
    return dict(first=train.index[0], last=train.index[-1], sessions=len(train), median_vol=typical,
                fraction=fmean(budget_fraction(typical, v) for v in train))


def market_with_budget(market, kind, calibration):
    if kind == 'dynamic':
        return market
    if kind not in ('full', 'static'):
        raise ValueError('unknown budget')
    # Share the same quotes, corporate actions and ranks; never mutate the original market.
    view = copy(market)
    view.fraction = (lambda y, d: 1.) if kind == 'full' else (lambda y, d: calibration[y]['fraction'])
    return view


def exit_selector(kind, cap):
    if kind == 'cap2' and cap == 2:
        return partial(select_limited, cap=cap)
    if kind == 'uncapped':
        return select_targets
    raise ValueError('unknown exit policy')


def audit_budgets(total, calibrations, start):
    """Recompute 20 trailing returns from index levels independently of market.vol."""
    days = sorted(total); closes = [total[d] for d in days]
    if any(not (isfinite(p) and p > 0) for p in closes):
        raise ValueError('invalid benchmark close')
    changes = [b/a - 1 for a, b in zip(closes, closes[1:])]
    vol = {days[i]: pstdev(changes[i-20:i]) for i in range(20, len(days))}
    expected = {}
    for y, cal in calibrations.items():
        history = [d for d in days if start <= d < f'{y}-01-01']
        if (not history or (history[0], history[-1], len(history)) != (cal['first'], cal['last'], cal['sessions'])
                or any(d not in vol for d in history)):
            raise ValueError('risk calibration window differs from index history')
        med = median(vol[d] for d in history)
        fraction = lambda d: 1. if vol[d] <= med else med/vol[d]
        fixed = fmean(fraction(d) for d in history)
        if not (isclose(med, cal['median_vol'], rel_tol=1e-12) and isclose(fixed, cal['fraction'], abs_tol=1e-12, rel_tol=0)):
            raise ValueError('pre-year calibration differs from independent index calculation')
        expected[y] = {'dynamic': {d: fraction(d) for d in days if d.startswith(str(y))}, 'full': 1., 'static': fixed}
    return expected


def check_decisions(account, market, year, model, budget, exits, expected, cfg):
    """Compare each decision against ranks, eligible names, actual closing holdings and budget."""
    from collections import defaultdict
    groups, holdings = defaultdict(list), defaultdict(dict)
    for r in account['positions']:
        holdings[r['date']][r['symbol']] = r['shares']
    for r in account['decisions']:
        groups[r['signal_date']].append(r)
    ds = [r['date'] for r in account['days']]; dates = ds[:-1:cfg['decision_every_sessions']]
    if set(groups) != set(dates):
        raise ValueError('calendar vs decision log')
    budget_series = []; rank_exits = forced = no_slot = no_cash = 0
    for d in dates:
        next_day, published = market.info[model,d]
        assert ds[ds.index(d)+1] == next_day
        ranked = [s for s, _, _ in published if s[2:] in market.pool[d]]
        held = set(holdings[d]); eligible = set(ranked); forced_out = held-eligible
        losers = [s for s in ranked[cfg['buffer']:] if s in held]
        cap = cfg['ranking_exit_cap']; rank_out = set(losers if exits == 'uncapped' else losers[-cap:])
        keep = held-forced_out-rank_out
        add = [s for s in ranked[:cfg['slots']] if s not in held][:cfg['slots']-len(keep)]
        choices = {s: tag for names, tag in ((keep, 'keep'), (add, 'add'), (forced_out, 'ineligible_exit'), (rank_out, 'rank_exit')) for s in names}
        rows = groups[d]; oracle = expected[budget][d] if budget == 'dynamic' else expected[budget]
        assert len(choices) == len(rows) and choices == {r['symbol']: r['selection'] for r in rows}, (model, d, exits)
        assert all(r['execution_date'] == next_day and r['held'] == holdings[d].get(r['symbol'],0)
                   and isclose(r['fraction'], oracle, rel_tol=0, abs_tol=1e-12) for r in rows), (budget, d)
        budget_series.append(rows[0]['fraction']); rank_exits += len(rank_out); forced += len(forced_out)
        no_slot += sum(r.get('reservation') == 'no_prior_slot' for r in rows)
        no_cash += sum(r.get('reservation') == 'no_prior_cash' for r in rows)
    return dict(decision_dates=len(dates), mean_decision_budget_pct=100*fmean(budget_series),
                planned_rank_exits=rank_exits, planned_ineligible_exits=forced,
                targets_blocked_prior_slot=no_slot, targets_blocked_prior_cash=no_cash)


def supplemental_metrics(account, stats):
    nav = [r['nav_cent'] for r in account['days']]
    exposure = 100*fmean(r['stock_cent']/r['nav_cent'] for r in account['days'])
    turnover = 50*sum(o['gross_cent'] for o in account['orders'])/fmean(nav)
    if not (isclose(exposure, stats['exposure_pct'], abs_tol=1e-8, rel_tol=0)
            and isclose(turnover, stats['turnover_oneway_pct'], abs_tol=1e-8, rel_tol=0)):
        raise ValueError('exposure or turnover reconciliation failed')
    daily = [b/a-1 for a,b in zip(nav,nav[1:])]; sd = stdev(daily)
    return dict(mean_close_holdings=fmean(r['n_holdings'] for r in account['days']),
                sharpe_252_rf0=sqrt(252)*fmean(daily)/sd if sd else None)
