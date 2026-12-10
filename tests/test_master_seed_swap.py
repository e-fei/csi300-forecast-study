import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from master_seed_swap import END, NEW, OLD, RECORD, entitlement, revalue


class SwapTests(unittest.TestCase):
    def fixture(self):
        pos = [dict(date=d, symbol=OLD, shares=600, market_cent=933600) for d in (RECORD, END)]
        day = dict(date=END, nav_cent=1033600, cash_cent=100000, stock_cent=933600, receivable_cent=0, n_holdings=1)
        book = dict(days=[day], positions=pos, decisions=[], orders=[])
        m = SimpleNamespace(opens={OLD: {}}, pool={END: set()}, bars={OLD: {}, NEW: {END: SimpleNamespace(close=3146)}})
        return book, m, {(NEW, END): (0, 3146, 0, 0)}

    def test_entitlement_uses_whole_shares_not_nearest_integer(self):
        self.assertEqual(entitlement(600), (312, 313))
        self.assertEqual(entitlement(500), (260, 261))
        self.assertEqual(entitlement(1000), (521, 521))

    def test_mark_not_cash_and_no_double_count(self):
        _, rows, claims = revalue(*self.fixture())
        self.assertEqual((rows[0]['cash_cent'], rows[0]['ordinary_stock_cent']), (100000, 0))
        self.assertEqual(rows[0]['nav_low_cent'], 100000 + 312 * 3146)
        self.assertEqual(rows[0]['nav_high_cent'] - rows[0]['nav_low_cent'], 3146)
        self.assertEqual(claims[0]['old_units'], 600)

    def test_reject_changed_order_and_trade_of_locked_claim(self):
        for modify in (lambda b: b['decisions'].append(dict(signal_date=END, selection='add', fraction=1, close_cent=1082, target=0)),
                       lambda b: b['orders'].append(dict(symbol=OLD, date=END, filled=100))):
            b, m, q = self.fixture(); modify(b)
            with self.assertRaises(AssertionError):
                revalue(b, m, q)
