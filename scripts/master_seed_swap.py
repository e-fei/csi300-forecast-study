"""Value a non-tradable Cinda-to-CICC claim separately from quotes, cash, and executed orders."""
import math
from fractions import Fraction

from account_common import AC, ROOT
from build_lightgbm_labels import checked

OLD, NEW = 'sh601059', 'sh601995'
RECORD, DELIST, END = '2026-10-16', '2026-10-19', '2026-10-23'
RATIO = Fraction(521, 1000)
FOLDER = ROOT / 'data/raw/master-seed-actions-20261129'
# Issuer filings: https://pdf.dfcfw.com/pdf/H2_<notice-id>_1.pdf (archive locally, not redistributed).
NOTICES = {'AN202610151830511655': '9553a01c4278f46f18fcc05665640fbe39a759c546d5f2f6a47010cc1c7d94cf',
           'AN202610151830512910': '887cfa1be991d9cf7a7f1b73113b5e4197a13b62e519b33536efbb4bfa8bc473'}
POST_PERIOD = {'AN202610261830951392': '2e12d49d0221f54d6d4b492058e844efd7cc7a2835c9e356bc6531a87e9b9694'}


def filings(documents):
    for name, digest in documents.items():
        checked(FOLDER / (name + '.pdf'), digest)


def entitlement(units):
    return math.floor(units * RATIO), math.ceil(units * RATIO)


def revalue(book, market, secondary):
    """The carried legacy lot reserves a slot; prove replacing its stale mark cannot change an order."""
    assert book['days'][-1]['date'] == END and AC['slots'] == 10
    pos = {(p['date'], p['symbol']): p for p in book['positions']}
    held = pos.get((RECORD, OLD), {}).get('shares', 0)
    lo, hi = entitlement(held); claims = []; daily = []; scenarios = [[], []]
    assert not any(o['symbol'] == OLD and o['date'] >= DELIST and o['filled'] for o in book['orders'])
    for row in book['days']:
        d = row['date']; stale = 0; values = (0, 0)
        if d >= DELIST:
            assert not market.opens[OLD].get(d) and OLD[2:] not in market.pool[d] and not market.bars[OLD].get(d)
            old = pos.get((d, OLD), {}); assert old.get('shares', 0) == held
            if held:
                stale = old['market_cent']; mark = market.bars[NEW][d].close
                assert mark == secondary[NEW, d][1] and mark > 0
                values = (lo * mark, hi * mark)
                claims.append(dict(date=d, old_symbol=OLD, old_units=held, successor=NEW, units_low=lo, units_high=hi,
                                   successor_close_cent=mark, value_low_cent=values[0], value_high_cent=values[1]))
        ordinary = row['stock_cent'] - stale
        nav = [row['nav_cent'] - stale + value for value in values]
        assert all(n == row['cash_cent'] + row['receivable_cent'] + ordinary + v for n, v in zip(nav, values))
        if held and d >= DELIST:
            # Independently value all other holdings, then add the integer claim at the second-source close.
            equity = sum(p['shares'] * secondary[sym, d][1] for (date, sym), p in pos.items() if date == d and sym != OLD)
            assert equity == ordinary
            for n, q in zip(nav, (lo, hi)):
                assert n == row['cash_cent'] + row['receivable_cent'] + equity + q * secondary[NEW, d][1]
            # NAV affects sizing only via equal budgets. Cash/slots before the open are identical.
            for decision in (r for r in book['decisions'] if r['signal_date'] == d):
                for n in nav:
                    target = (math.floor((n * decision['fraction'] / AC['slots']) / (100 * decision['close_cent'])) * 100
                              if decision['selection'] in ('keep', 'add') else 0)
                    assert target == decision['target'], 'claim bounds change an order; exact scenario replay required'
        daily.append(dict(date=d, cash_cent=row['cash_cent'], dividend_due_cent=row['receivable_cent'],
                          ordinary_stock_cent=ordinary, swap_low_cent=values[0], swap_high_cent=values[1],
                          nav_low_cent=nav[0], nav_high_cent=nav[1], occupied_slots=row['n_holdings']))
        for dst, value, n in zip(scenarios, values, nav):
            dst.append(dict(row, nav_cent=n, stock_cent=ordinary+value, exposure_pct=100*(ordinary+value)/n))
    return scenarios, daily, claims
