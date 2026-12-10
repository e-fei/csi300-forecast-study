import sys
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_event_data import basket, benchmark, pdf_changes
from event_ledger import Account, Dividend, main_board_band


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.a = Account(100510, Decimal('.0003'), 500, Decimal('.00001'))
        self.s = 'TEST01'
        self.event = Dividend(self.s, '2024-01-02', '2024-01-03', '2024-01-05', Decimal('1.972'))

    def trade(self, side='buy', price=1000, status='trading', day='2024-01-02', limits=(900, 1100)):
        return self.a.order(side, self.s, 100, '2023-12-29', day, price, limits, status)

    def test_purchase_cost_to_cent_and_cash_short(self):
        r = self.trade(); self.assertEqual((r['commission_cent'],r['transfer_cent'],r['cash_after_cent']), (500,1,9))
        self.assertEqual(self.trade(day='2024-01-03')['reason'], 'insufficient_cash')
        self.assertEqual(self.a.qty[self.s], 100)

    def test_suspension_overrules_a_stale_price_and_keeps_stock(self):
        self.trade(); self.a.mark_close(self.s, 1001); initial = self.a.nav()
        r = self.trade('sell', price=1000, status='suspended', day='2024-01-03')
        self.a.mark_close(self.s, 800, suspended=True)
        self.assertEqual((r['filled'], r['gross_cent'], r['commission_cent'], r['transfer_cent']), (0,0,0,0))
        self.assertEqual((self.a.qty[self.s], self.a.nav()), (100, initial))

    def test_unexplained_missing_quote_is_not_official_suspension(self):
        self.assertEqual(self.trade(price=None, status='unknown')['reason'], 'unverified_open_or_status')
        with self.assertRaises(ValueError): self.a.mark_close(self.s, None)
        with self.assertRaises(ValueError): self.a.mark_close(self.s, None, suspended=True)

    def test_tplusone_and_adverse_limits(self):
        self.trade(); self.assertEqual(self.trade('sell')['reason'], 'insufficient_sellable_shares')
        self.assertEqual(self.trade(price=1100)['reason'], 'adverse_open_limit')
        self.assertEqual(self.trade('sell', price=900, day='2024-01-03')['reason'], 'adverse_open_limit')
        with self.assertRaises(ValueError): self.trade(price=1101)

    def test_delayed_payment_not_spendable_and_settles_once(self):
        e = self.event; self.trade(); self.a.mark_close(self.s, 1000)
        self.a.register(e, e.record); self.a.accrue(e, e.ex)
        self.assertEqual((self.a.cash,self.a.receivable), (9,19720))
        # This small purchase fits cash plus the dividend but not available cash.
        self.assertEqual(self.trade(price=100, limits=(90,110), day=e.ex)['reason'], 'insufficient_cash')
        nav = self.a.nav()
        with self.assertRaises(ValueError): self.a.pay(e, e.ex)
        self.a.pay(e, e.pay)
        self.assertEqual((self.a.cash,self.a.receivable,self.a.nav()), (19729,0,nav))
        with self.assertRaises(ValueError): self.a.pay(e, e.pay)
        with self.assertRaises(ValueError): self.a.accrue(e, e.ex)

    def test_exdate_buyer_has_no_entitlement(self):
        e = self.event; self.a.register(e, e.record); self.trade(day=e.ex)
        self.a.accrue(e,e.ex); self.a.pay(e,e.pay); self.assertEqual(self.a.cash,9)

    def test_wrong_event_dates_and_duplicate_register(self):
        e = self.event
        with self.assertRaises(ValueError): self.a.register(e,e.ex)
        with self.assertRaises(ValueError): self.a.accrue(e,e.ex)
        self.a.register(e,e.record)
        with self.assertRaises(ValueError): self.a.register(e,e.record)
        with self.assertRaises(ValueError): self.a.accrue(e,e.record)
        with self.assertRaises(ValueError): Dividend(self.s,e.record,e.ex,e.record,Decimal(1))

    def test_ordinary_shanghai_rounding_and_signal_timing(self):
        self.assertEqual(main_board_band(1005), (905,1106))
        with self.assertRaises(ValueError): self.a.order('buy',self.s,100,'2024-01-03','2024-01-03',1000,(900,1100),'trading')
        with self.assertRaises(ValueError): self.a.order('buy',self.s,13,'2024-01-02','2024-01-03',1000,(900,1100),'trading')


class SourceTests(unittest.TestCase):
    def row(self, day='20250102', code='H00300', close='100'):
        return dict(tradeDate=day, indexCode=code, indexNameCnAll='沪深300全收益指数', close=close)

    def test_total_return_identity_and_positivity(self):
        for row in (self.row(code='000300'), self.row(close='0'), self.row(close='NaN')):
            with self.subTest(row=row), self.assertRaises(ValueError):
                benchmark(dict(data=[row], success=True, code='200'), ['2025-01-02'])

    def test_calendar_set_and_order_are_checked(self):
        days = ['2025-01-02','2025-01-03']; a, b = self.row(), self.row('20250103')
        for seq in ([a,a],[a],[b,a],[a,b,b]):
            with self.subTest(seq=seq), self.assertRaises(ValueError):
                benchmark(dict(data=seq, success=True, code='200'), days)
        self.assertEqual(benchmark(dict(data=[a,b], success=True, code='200'),days)['matched'],2)

    def test_official_pdf_section_boundaries(self):
        text = '沪深 300 指数样本调整名单：\n调出名单 调入名单\n000001 测试甲 000002 测试乙\n中证 500 指数名单\n000009 丙 000008 丁'
        self.assertEqual(pdf_changes(text), ({'000001'},{'000002'}))
        with self.assertRaises(ValueError): pdf_changes(text.replace('000002','XX'))

    def test_stale_and_duplicate_baskets_rejected(self):
        meta = [dict(label='基金代码',value='510330'),dict(label='最新公告日期',value='2025-12-12'),
                dict(label='基金名称',value='沪深300 ETF')]
        body = dict(status=1, data=dict(secondDate='2025-12-12',baseInfoContent=meta,
                    stockResponseList=[dict(stockCode=f'{i:06d}') for i in range(300)]))
        self.assertEqual(len(basket(body, '2025-12-12')), 300)
        with self.assertRaises(ValueError): basket(body,'2025-12-15')
        body['data']['stockResponseList'][1]['stockCode'] = '000000'
        with self.assertRaises(ValueError): basket(body,'2025-12-12')
