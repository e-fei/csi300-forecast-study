"""Independent worksheet: reconstruct both accounts in yuan from the second quote feed."""
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path


def read_table(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def reconcile(private, raw, conf):
    root = Path(__file__).resolve().parents[1]
    calendar = json.loads((root/'data/raw/tdx/20261127/calendar-2024.json').read_bytes())['rows']
    days = [r['day'] for r in calendar]
    alt = json.loads((raw/'case-prices.json').read_bytes())
    if alt['query_execution_status'] != 'Success' or alt['sql_query'] != conf['files']['case-prices.json'][3]:
        raise ValueError('wrong independent price query')
    prices = {(r['symbol'], r['tradedate']): (Decimal(r['open']), Decimal(r['close'])) for r in alt['rows']}
    bank, broker = 'SH600036', 'SH601211'
    buy_bank, pay, buy_broker, start, resume = '2024-07-10', '2024-07-11', '2024-09-05', '2024-09-06', '2024-10-10'
    share_count = 100; start_cash = Decimal('100000.00'); one_cent = Decimal('0.01')
    # An independent hand worksheet uses the RMB 5 minimum on these two small tickets.
    def bought(symbol, day):
        gross = prices[symbol, day][0] * share_count
        assert gross * Decimal('0.0003') < Decimal(5)
        fee = (gross/100000).quantize(one_cent, rounding=ROUND_HALF_UP)
        return start_cash - gross - 5 - fee, gross, fee

    ca, gb, fb = bought(bank, buy_bank); cb, gs, fs = bought(broker, buy_broker)
    dividend = Decimal('197.20'); zero = Decimal(0)
    expected = {}
    def expect(case, day, stage, cash, due, close):
        market = close * share_count
        expected[case, day, stage] = (cash, due, market, cash + due + market)

    expect('dividend', buy_bank, 'registered_close', ca, zero, prices[bank, buy_bank][1])
    expect('dividend', pay, 'ex_close_before_settlement', ca, dividend, prices[bank, pay][1])
    expect('dividend', pay, 'after_settlement', ca + dividend, zero, prices[bank, pay][1])
    expect('halt', buy_broker, 'bought_close', cb, zero, prices[broker, buy_broker][1])
    for day in days:
        if start <= day < resume:
            expect('halt', day, 'halted_close', cb, zero, prices[broker, buy_broker][1])
    expect('halt', resume, 'resumed_close', cb, zero, prices[broker, resume][1])
    led = read_table(private/'ledger.csv'); seen = set(); gaps = {'dividend': [], 'halt': []}
    for r in led:
        key = r['case'], r['date'], r['stage']
        if key not in expected or key in seen or int(r['shares']) != share_count:
            raise ValueError('unexpected/duplicate ledger stage or wrong share count')
        seen.add(key)
        gaps[key[0]].append(max(abs(int(r[k])-int(w*100)) for k, w in zip(
            ('cash_cent','receivable_cent','market_cent','nav_cent'), expected[key])))
    if seen != set(expected) or any(max(v) for v in gaps.values()):
        raise ValueError('missing valuation stage or nonzero cash/receivable/market/NAV discrepancy')
    wanted = [('dividend', bank.lower(), buy_bank, 'buy', 'filled', 100, gb, 5, fb, ca),
              ('halt', broker.lower(), buy_broker, 'buy', 'filled', 100, gs, 5, fs, cb),
              ('halt', broker.lower(), start, 'sell', 'official_suspension', 0, zero, 0, zero, cb)]
    orders = read_table(private/'orders.csv')
    if len(orders) != len(wanted): raise ValueError('missing or unplanned order')
    for r, (case, sym, day, side, reason, n, gross, commission, transfer, cash) in zip(orders, wanted):
        if ((r['case'], r['symbol'], r['date'], r['side'], r['reason'], r['signal_date']) !=
            (case, sym, day, side, reason, days[days.index(day)-1]) or
            [int(r[k]) for k in ('requested','filled','shares_after','gross_cent','commission_cent','transfer_cent',
                                 'stamp_cent','slippage_cent','cash_after_cent')] !=
            [100, n, 100, int(100*gross), int(100*commission), int(100*transfer), 0, 0, int(100*cash)]):
            raise ValueError('order/fee/cash reconciliation failed')
    return [dict(case=k, stages=len(v), cash_fields_per_stage=4, share_checks=len(v), max_diff_cent=max(v)) for k, v in gaps.items()]
