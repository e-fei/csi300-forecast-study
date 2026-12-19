"""Export the frozen LightGBM account as a static public or local replay.

Amounts are integer fen. A day carries decisions from the preceding close,
not signals computed retrospectively from that day's prices. Public rows
are day-local and anonymous except for six orders already in the paper.
"""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from replay_formal_drawdown import FEES, ROOT, attribution, load_book


# Only these simulated order examples have already been published.
EXAMPLE_DATE = '2026-01-14'
EXAMPLES = {'600015', '000651', '600600', '002352', '601169', '601018'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def daily_index(frame, key='date'):
    result = {}
    for row in frame.itertuples(index=False):
        day = result.setdefault(getattr(row, key), {})
        require(row.symbol not in day, f'duplicate {key} and symbol')
        day[row.symbol] = row
    return result


def trade_row(symbol, decision, order, parts, held):
    target = int(decision.target) if decision else held
    rank = score = None
    state = 'unchanged'
    if decision:
        require(decision.held == held, 'prior shares differ from decision')
        if pd.notna(decision.repaired_rank):
            rank = int(decision.repaired_rank)
            score = float(decision.repaired_score)
        state = decision.reservation if pd.notna(decision.reservation) else decision.state
    if order:
        require(decision and order.signal_date == decision.signal_date, 'unmatched order')
        action, state = order.side, order.reason
    else:
        # An intended purchase below one lot has a rounded target of zero.
        action = 'buy' if decision and decision.selection == 'add' else 'hold'
    require(state in {'filled', 'no_prior_slot', 'below_one_lot', 'unchanged'},
            f'unexpected execution state {state}')
    return dict(
        rank=rank, action=action, state=state, pnl=int(parts.pnl_cent) if parts else 0,
        symbol=symbol[2:], plan=abs(target-held), filled=int(order.filled) if order else 0,
        fee=int(parts.fees_cent) if parts else 0, score=score, held=held, target=target,
        requested=int(order.requested) if order else 0, open=int(order.open_cent) if order else None,
        cashAfter=int(order.cash_after_cent) if order else None,
        start=int(parts.start_cent) if parts else 0, end=int(parts.end_cent) if parts else 0,
        bought=int(parts.bought_cent) if parts else 0, sold=int(parts.sold_cent) if parts else 0,
        income=int(parts.equity_income_cent) if parts else 0,
    )


def build():
    book, ref, _, _ = load_book()  # Reads only files checked against sealed manifests.
    days = book['days'].set_index('date', verify_integrity=True)
    require(days.index.is_monotonic_increasing and len(days) == ref.sessions == 252,
            'invalid session calendar')
    decisions = daily_index(book['decisions'], 'execution_date')
    orders = daily_index(book['orders'])
    positions = daily_index(book['positions'])
    flows = book['equities'].groupby('date')[['cash_cent', 'due_cent']].sum().reindex(
        days.index, fill_value=0)
    require(list(sorted(decisions)) == list(days.index[1::5]), 'rebalance calendar mismatch')
    require(set(orders) == set(decisions), 'unexpected order dates')
    nav = days.nav_cent
    drawdown = 1 - nav / nav.cummax()
    trough = drawdown.idxmax()
    peak = nav.loc[:trough].idxmax()
    require((peak, trough) == (ref.peak, ref.trough) and
            abs(drawdown.max()*100 - ref.max_dd_pct) < 1e-8, 'drawdown mismatch')
    focus = nav.pct_change().loc[sorted(d for d in orders if peak < d <= trough)].idxmin()
    require(focus == EXAMPLE_DATE, 'published case date mismatch')

    sessions = []
    previous = None
    prior_cash = prior_nav = 10_000_000
    prior_due = 0
    for date, closing in days.iterrows():
        prior = positions.get(previous, {})
        current = positions.get(date, {})
        trades = orders.get(date, {})
        intents = decisions.get(date, {})
        require(trades.keys() <= intents.keys() and all(
            item.signal_date == previous for item in intents.values()), 'incorrect signal date')
        parts = {} if previous is None else {
            r.symbol: r for r in attribution(book, previous, date).itertuples(index=False)}
        rows = []
        for symbol in sorted(parts.keys() | intents.keys()):
            held = int(prior[symbol].shares) if symbol in prior else 0
            row = trade_row(symbol, intents.get(symbol), trades.get(symbol), parts.get(symbol), held)
            change = row['filled'] * (-1 if row['action'] == 'sell' else 1)
            require(held + change == (current[symbol].shares if symbol in current else 0),
                    f'share balance mismatch on {date}')
            rows.append(row)
        rows.sort(key=lambda r: (r['rank'] is None, r['rank'] or 0, r['pnl']))
        fees = sum(r['fee'] for r in rows)
        cash = int(closing.cash_cent)
        stock = int(closing.stock_cent)
        due = int(closing.receivable_cent)
        value = int(closing.nav_cent)
        require(fees == sum(getattr(o, col) for o in trades.values() for col in FEES)
                and cash == prior_cash + flows.at[date, 'cash_cent'] - fees
                + sum(r['sold'] - r['bought'] for r in rows)
                and due == prior_due + flows.at[date, 'due_cent']
                and stock == sum(p.market_cent for p in current.values())
                and cash + stock + due == value
                and sum(r['pnl'] for r in rows) == value - prior_nav,
                f'accounting mismatch on {date}')
        sessions.append(dict(date=date, nav=value, cash=cash, stock=stock, due=due, fees=fees,
                             signal=previous if intents else None, rows=rows))
        previous, prior_cash, prior_due, prior_nav = date, cash, due, value
    require(prior_nav == round(100*ref.final_yuan)
            and sum(day['fees'] for day in sessions) == round(100*ref.frictions_yuan)
            and sum(r['state'] == 'filled' for d in sessions for r in d['rows']) == ref.filled_orders,
            'replay differs from sealed totals')
    return dict(private=True, peak=peak, trough=trough, focus=focus, days=sessions)


def public_view(full):
    # Build a fresh allowlist projection. Never serialize private rows into a site asset.
    sessions = []
    for d in full['days']:
        rows = []
        for r in d['rows']:
            row = {k: r[k] for k in ('rank', 'action', 'state', 'pnl')}
            if d['date'] == EXAMPLE_DATE and r['symbol'] in EXAMPLES:
                row.update({k: r[k] for k in ('symbol', 'plan', 'filled', 'fee')})
            rows.append(row)
        day = {k: d[k] for k in ('date', 'nav', 'cash', 'stock', 'due', 'fees', 'signal')}
        sessions.append(dict(day, rows=rows))
    return dict(private=False, peak=full['peak'], trough=full['trough'],
                focus=full['focus'], days=sessions)


def write_js(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False, encoding='utf-8') as out:
        out.write('window.CSI_REPLAY=' + payload + ';\n')
    tmp = Path(out.name)
    if not data['private']:
        tmp.chmod(0o644)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public', required=True, type=Path)
    parser.add_argument('--private', type=Path)
    args = parser.parse_args()
    public = args.public.resolve()
    private = args.private.resolve() if args.private else None
    if private:
        roots = (ROOT/'private_runs', Path('/private/tmp'))
        if (not any(private.is_relative_to(r) for r in roots)
                or private == public or any((p/'.git').exists() for p in private.parents
                                             if p != ROOT and p != ROOT.parent)):
            parser.error('private output must stay in a non-repository directory under private_runs or /private/tmp')
    full = build()
    write_js(public, public_view(full))
    if private:
        write_js(private, full)


if __name__ == '__main__':
    main()
