import sys
import unittest
from collections import defaultdict
from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from account_ledger import PrefundedBook
from run_continuous_rehearsal import clock_check
from run_development_account import date_range
from stage_formal_inputs import basket, month_snapshots


class ContinuousChecks(unittest.TestCase):
    ds='2023-12-22 2023-12-25 2023-12-26 2023-12-27 2023-12-28 2023-12-29 2024-01-02 2024-01-03 2024-01-04 2024-01-05 2024-01-08 2024-01-09'.split()
    a='sh600000'; b='sz000001'; model='tree'

    def fixture(self):
        days=self.ds;bars={};opens={};bands={};info={};events=defaultdict(list);calls=[]
        for s in (self.a,self.b):
            bars[s]={};opens[s]={}
            for i,d in enumerate(days):
                price=990 if s==self.a and i>=4 else 1000
                bars[s][d]=SimpleNamespace(close=price);opens[s][d]=SimpleNamespace(open=price);bands[s,d]=(price,price,price,1100,900)
        for i,s in [(0,self.a),(5,self.b),(10,self.b)]: info[self.model,days[i]]=(days[i+1],[(s,1,bars[s][days[i]].close/100)])
        events[days[3]]=[dict(symbol=self.a,record=days[3],ex=days[4],pay=days[7],cash=D('.1'),bonus=D(0),cap=D(0),problem=None)]
        def fraction(key,date): calls.append(key);return 1.
        m=SimpleNamespace(calendar=days,info=info,events=events,pool={d:{self.a[2:],self.b[2:]} for d in days},bars=bars,opens=opens,bands=bands,
                          total=dict.fromkeys(days,1000),price=dict.fromkeys(days,1000),fraction=fraction)
        return m,calls

    def account(self,m): return date_range(m,self.ds[0],self.ds[-1],2023,self.model,{},set())

    def test_pending_orders_calendar_and_fixed_risk_key(self):
        m,calls=self.fixture();data=self.account(m); rows=[r for r in data['orders'] if r['signal_date']==self.ds[5]]
        self.assertEqual(calls,[2023]*3);self.assertEqual([r['date'] for r in rows],[self.ds[6],self.ds[6]])
        # Initial fees take NAV below 100,000 yuan: a tenth of it buys 900, not 1,000, shares at ten yuan.
        self.assertEqual([(r['symbol'],r['side'],r['filled']) for r in rows],[(self.a,'sell',1000),(self.b,'buy',900)])
        self.assertGreater(data['days'][5]['stock_cent'],0);self.assertNotEqual(data['days'][6]['cash_cent'],10000000)

    def test_receivable_paid_only_in_january_after_sale_and_dividend_tax_lot_retained(self):
        m,_=self.fixture();data=self.account(m);days=data['days'];qa=data['equities']
        self.assertEqual([days[i]['receivable_cent'] for i in [4,5,6,7]],[10000,10000,10000,0]);self.assertEqual(days[7]['cash_cent']-days[6]['cash_cent'],10000)
        self.assertEqual([e['event'] for e in qa],['record','ex','pay']); self.assertEqual(next(o for o in data['orders'] if o['side']=='sell')['dividend_tax_cent'],2000)

    def test_old_lot_tax_clock_not_reset_to_january(self):
        b=PrefundedBook();q=SimpleNamespace(open=1000);band=(1000,1000,1000,1100,900)
        b.transact('2023-11-15',dict(symbol=self.a,signal_date='2023-11-14',side='buy',requested=100,buy_cap_cent=1100),q,band,True)
        ev=dict(symbol=self.a,record='2023-12-28',ex='2023-12-29',pay='2024-01-03',cash=D('1'),bonus=D(0),cap=D(0),problem=None)
        b.register(ev['record'],ev);b.ex(ev['ex'],{});r=b.transact('2024-01-02',dict(symbol=self.a,signal_date='2023-12-29',side='sell',requested=100),q,band,True)
        self.assertEqual((r['dividend_tax_cent'],sum(b.dues.values())),(1000,10000));b.pay(ev['pay']);self.assertFalse(b.dues)

    def test_refuse_missing_restarted_or_shifted_schedule(self):
        for kind in ('missing','restarted','wrong_next','escape'):
            with self.subTest(kind=kind):
                m,_=self.fixture();d=self.ds
                if kind=='missing': del m.info[self.model,d[5]]
                if kind=='restarted': m.info[self.model,d[6]]=(d[7],[])
                if kind=='wrong_next': m.info[self.model,d[5]]=(d[7],[])
                if kind=='escape': m.info[self.model,d[-1]]=('2024-01-10',[])
                with self.assertRaisesRegex(ValueError,'schedule'): self.account(m)

    def test_independent_boundary_check_detects_one_cent_or_missing_order(self):
        m,_=self.fixture();tables={k:pd.DataFrame(v) for k,v in self.account(m).items()};d=self.ds
        self.assertEqual(clock_check(tables,d,d[5],d[6])['cross_year_orders'],2)
        tables['days'].loc[6,'cash_cent']+=1
        with self.assertRaises(AssertionError): clock_check(tables,d,d[5],d[6])
        tables['days'].loc[6,'cash_cent']-=1;tables['orders']=tables['orders'].iloc[:-1]
        with self.assertRaises(AssertionError): clock_check(tables,d,d[5],d[6])

    def test_prior_month_rejects_incomplete_later_snapshot(self):
        import json
        symbols=[f'{600000+i}.SH' for i in range(300)];rows=[{'day':'2025-01-14','names':json.dumps(symbols)},{'day':'2025-01-27','names':json.dumps(symbols[:-1])}]
        latest=month_snapshots({'rows':rows});self.assertEqual(latest['2025-01'],('2025-01-14',set(symbols)))

    def test_basket_checks_fund_and_date_not_file_format(self):
        date='2025-10-10';base=[{'label':k,'value':v} for k,v in [('基金代码','510330'),('基金名称','华夏沪深300交易型开放式指数证券投资基金'),('最新公告日期',date)]]
        data=dict(secondDate=date,baseInfoContent=base,fileName='old-or-new-format',stockResponseList=[{'stockCode':f'{600000+i}'} for i in range(300)])
        self.assertEqual(len(basket(date,{'data':data})),300)
        with self.assertRaises(ValueError): basket('2025-10-13',{'data':data})
        base[0]['value']='000300'
        with self.assertRaises(ValueError): basket(date,{'data':data})
