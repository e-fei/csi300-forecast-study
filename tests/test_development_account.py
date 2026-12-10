import sys
import unittest
from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from account_ledger import Book, PrefundedBook, costs, reserve_orders, taxrate, suspended_ex_mark
from account_market import split_session_quotes
from tdx_daily import Bar
from run_development_account import drawdown, plan


def order(side,n,stamp='2024-01-03'):
    return dict(signal_date=stamp,symbol='sh600000',rank=1,side=side,requested=n)


class AccountChecks(unittest.TestCase):
    band=(1000,1000,1000,1100,900); quote=SimpleNamespace(open=1000); sym='sh600000'
    def test_prefund_does_not_spend_same_auction_sells_or_slots(self):
        sell=order('sell',100); buy=dict(order('buy',100),symbol='new')
        args=([sell,buy],{'new':1000})
        self.assertEqual(reserve_orders(*args,0,{self.sym},'2024-01-04'),[sell])
        full={self.sym,*[str(i) for i in range(9)]}
        self.assertEqual(reserve_orders(*args,10_000_000,full,'2024-01-04'),[sell])

    def test_prefund_reserves_cash_in_lots_with_fees(self):
        date='2024-01-04';a=order('buy',200);b=dict(a,symbol='next')
        debit=110000+sum(costs(110000,date,'buy').values())
        rows=reserve_orders([a,b],{self.sym:1000,'next':1000},debit,[],date)
        self.assertEqual(rows,[dict(a,requested=100,buy_cap_cent=1100)])

    def test_prefund_rejects_open_above_personal_limit(self):
        b=PrefundedBook();cash=b.cash
        r=b.transact('2024-01-04',dict(order('buy',100),buy_cap_cent=950),self.quote,self.band,True)
        self.assertEqual((r['filled'],r['reason'],b.cash),(0,'above_buy_cap',cash))

    def test_prefund_fails_closed_without_reservation_or_official_bands(self):
        b=PrefundedBook();day='2024-01-04';buy=order('buy',100)
        with self.assertRaises(ValueError): b.transact(day,buy,self.quote,self.band,True)
        r=b.transact(day,dict(buy,buy_cap_cent=1100),self.quote,None,True)
        self.assertEqual((r['reason'],r['filled'],b.cash),('missing_published_limits',0,10000000))

    def test_open_order_never_uses_later_bar_fields(self):
        day='2024-01-04'
        def split(bar):return split_session_quotes({day:bar})
        opens,closes=split(Bar(1000,1010,990,1005,100000.,100));other,bad_closes=split(Bar(1000,0,0,0,float('nan'),0))
        self.assertIn(day,closes);self.assertNotIn(day,bad_closes);self.assertEqual(opens,other)
        trade=lambda q,band:Book().transact(day,order('buy',100),q,band,True)
        self.assertEqual(trade(opens[day],self.band),trade(other[day],(1000,0,1000,1100,900)))
        self.assertEqual(trade(other[day],None)['filled'],0)
    def test_fees_change_on_effective_dates(self):
        self.assertEqual([costs(10000000,d,'sell')['transfer'] for d in ('2022-04-28','2022-04-29')],[200,100]);self.assertEqual([costs(10000000,d,'sell')['stamp'] for d in ('2023-08-25','2023-08-28')],[10000,5000]);self.assertEqual(costs(10000000,'2022-01-01','buy')['stamp'],0)
    def test_tax_calendar(self):
        self.assertEqual([taxrate('2024-01-31',d) for d in ('2024-02-29','2024-03-01','2025-01-31','2025-02-01')],[D('.2'),D('.1'),D('.1'),D(0)])
    def test_buy_cash_lot_and_t1(self):
        b=Book();b.cash=150000
        r=b.transact('2024-01-04',order('buy',200),self.quote,self.band,True);self.assertEqual((r['filled'],r['reason']),(100,'part_cash'))
        r=b.transact('2024-01-04',order('sell',100),self.quote,self.band,True);self.assertEqual((r['filled'],r['reason']),(0,'unsellable'))
        self.assertEqual(b.transact('2024-01-05',order('sell',100),self.quote,self.band,True)['filled'],100)
    def test_rejected_not_charged(self):
        for quote,band,ok in [(None,self.band,True),(self.quote,None,True),(self.quote,(1000,1000,910,1000,800),True),(self.quote,self.band,False)]:
            b=Book();r=b.transact('2024-01-04',order('buy',100),quote,band,ok);self.assertEqual((r['filled'],b.cash,r['commission_cent']),(0,10000000,0))
    def test_fifo_deferred_cash_and_bonus_listing(self):
        b=Book();b.transact('2024-01-04',order('buy',100),self.quote,self.band,True)
        evt=dict(symbol=self.sym,record='2024-01-05',ex='2024-01-08',pay='2024-01-10',cash=D('0.15'),bonus=D(0),cap=D('.2'),problem=None)
        b.register('2024-01-05',evt);b.ex('2024-01-08',{(self.sym,'2024-01-08'):'2024-01-09'});old=b.cash
        self.assertEqual((b.qty(self.sym),sum(b.dues.values())),(120,1500));r=b.transact('2024-01-08',order('sell',120),self.quote,self.band,True)
        self.assertEqual((r['filled'],r['dividend_tax_cent'],b.qty(self.sym)),(100,300,20));self.assertGreater(b.cash,old)
        self.assertEqual(b.transact('2024-01-09',order('sell',20),self.quote,self.band,True)['filled'],20)
        before=b.cash;b.pay('2024-01-10');self.assertEqual(b.cash-before,1500);self.assertFalse(b.dues)
    def test_suspension_ex_dividend_does_not_inflate_nav(self):
        evt=dict(cash=D('.15'),bonus=D(0),cap=D(0));self.assertEqual(suspended_ex_mark(608,[evt]),593);self.assertEqual(100*608,100*593+1500)
    def test_instant_cash_credit_not_treated_as_purchase(self):
        b=Book();b.transact('2024-01-04',order('buy',100),self.quote,self.band,True)
        e=dict(symbol=self.sym,record='2024-01-05',ex='2024-01-08',pay=None,cash=D(0),bonus=D('.2'),cap=D(0),problem=None)
        b.register(e['record'],e);b.ex(e['ex'],{(self.sym,e['ex']):e['ex']}); r=b.transact(e['ex'],order('sell',120),self.quote,self.band,True)
        self.assertEqual((r['filled'],r['dividend_tax_cent']),(120,400))
    def test_peak_trough_recovery(self):
        s=pd.Series([100,120,120,90,110,121],index=list('abcdef'));self.assertEqual(drawdown(s),(25,'c','d','f'))
    def test_target_sizing_uses_only_decision_close(self):
        b=Book();d='2024-01-02';s=self.sym
        m=SimpleNamespace(info={('m',d):('2024-01-03',[(s,1,9)])},pool={d:{s[2:]}},bars={s:{d:SimpleNamespace(close=900)}},fraction=lambda *args:1.)
        p,_,_=plan(m,b,2024,'m',d);m.bars[s]['2024-01-03']=SimpleNamespace(close=999999);self.assertEqual(plan(m,b,2024,'m',d)[0],p);self.assertEqual(p[0]['requested'],1100)
