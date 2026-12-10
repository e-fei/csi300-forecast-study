import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from a3_listing_event import listing_row
from portfolio_policies import (audit_budgets, budget_fraction, check_decisions, exit_selector,
                                fit_static, market_with_budget, supplemental_metrics)


class PortfolioPolicies(unittest.TestCase):
    def test_transfer_listing_requires_own_named_event_not_matching_ex_date(self):
        event=dict(symbol='sz002709',announcement='2022-05-07',record='2022-05-13',ex='2022-05-16',listing='2022-05-16')
        html=('<title>002709</title><tr><td>2022-05-07</td><td>2021年年度转增，10转增10转增上市日，2022-05-16</td>'
              '<td>转增上市日，分配方案</td></tr>')
        listing_row(html,event)
        for bad in [html.replace('上市日','除权日'),html.replace('002709','000001'),html+html,html.replace('2022-05-07','2022-06-07')]:
            with self.assertRaises(ValueError): listing_row(bad,event)

    def test_static_is_pre_year_time_mean_not_test_exposure(self):
        vol = pd.Series([.4, 0., .01, .03, .06, 1., .7], index=['2017-12-29','2018-01-02','2018-01-03',
                        '2019-12-30','2019-12-31','2020-01-02','2020-01-03'])
        cal = fit_static(vol, 2020, '2018-01-01')
        self.assertEqual((cal['first'],cal['last'],cal['sessions']),('2018-01-02','2019-12-31',4))
        self.assertAlmostEqual(cal['fraction'], .75)
        vol.iloc[[0,-1,-2]] = [2.,.0001,.0002]
        self.assertEqual(fit_static(vol, 2020, '2018-01-01'), cal)

    def test_risk_fails_on_missing_or_negative_inputs_and_accepts_zero_current(self):
        self.assertEqual(budget_fraction(1, 0), 1)
        self.assertEqual(budget_fraction(.4, .8), .5)
        for med, vol in [(0,1),(math.nan,1),(1,-1),(1,math.nan)]:
            with self.assertRaises(ValueError): budget_fraction(med, vol)
        with self.assertRaises(ValueError): fit_static(pd.Series([.3,math.nan],index=['2018-01-02','2018-01-03']),2019,'2018-01-01')

    def test_budget_views_share_sources_without_mutating_the_next_account(self):
        market = SimpleNamespace(bars={}, fraction=lambda y,d:.4); cal = {2022:{'fraction':.8},2023:{'fraction':.7}}
        dyn, fixed, full = [market_with_budget(market,k,cal) for k in ('dynamic','static','full')]
        self.assertIs(dyn, market); self.assertIs(full.bars, market.bars)
        self.assertEqual([v.fraction(2022,'ignored') for v in (dyn,fixed,full)],[.4,.8,1.])
        self.assertEqual(fixed.fraction(2023,'ignored'),.7)

    def test_independent_volatility_has_no_future_index_returns(self):
        dates = pd.bdate_range('2017-11-01','2019-01-11').strftime('%Y-%m-%d'); close = pd.Series(
            [100+i/20+math.sin(i*.4) for i in range(len(dates))],index=dates)
        from_raw = lambda c: c.pct_change(fill_method=None).rolling(20).std(ddof=0)
        cal = {2019:fit_static(from_raw(close),2019,'2018-01-01')}
        a = audit_budgets(close.to_dict(),cal,'2018-01-01')[2019]; close.iloc[-3:] *= 5
        b = audit_budgets(close.to_dict(),cal,'2018-01-01')[2019]
        self.assertEqual(a['static'], b['static']); self.assertEqual(a['dynamic'][dates[-4]],b['dynamic'][dates[-4]])
        self.assertNotEqual(a['dynamic'][dates[-1]],b['dynamic'][dates[-1]])
        cal[2019]['fraction'] += .001
        with self.assertRaises(ValueError): audit_budgets(close.to_dict(),cal,'2018-01-01')

    def test_one_exit_switch_preserves_buffer_and_forced_exits(self):
        ranks = [str(i) for i in range(1,31)]; held = {'2','17','21','24','28','outside'}
        limited = exit_selector('cap2',2)(ranks,held,10,20); unlimited = exit_selector('uncapped',2)(ranks,held,10,20)
        self.assertEqual(set(limited[2]), {'24','28','outside'}); self.assertEqual(set(unlimited[2]), {'21','24','28','outside'})
        self.assertIn('17',limited[0]); self.assertIn('17',unlimited[0]); self.assertIn('21',limited[0]); self.assertNotIn('21',unlimited[0])

    def test_audit_rejects_mislabelled_forced_sale_or_budget(self):
        d,n='2022-01-04','2022-01-05'; a,b='sh600000','sz000001'
        m=SimpleNamespace(info={('model',d):(n,[(a,1,10.)])},pool={d:{a[2:]}})
        rows=[dict(signal_date=d,execution_date=n,symbol=s,selection=what,fraction=.8,held=h) for s,what,h in [(a,'add',0),(b,'ineligible_exit',100)]]
        book=dict(days=[{'date':d},{'date':n}],positions=[dict(date=d,symbol=b,shares=100)],decisions=rows)
        cfg=dict(decision_every_sessions=5,buffer=20,slots=10,ranking_exit_cap=2)
        def audit(): return check_decisions(book,m,2022,'model','static','cap2',{'static':.8},cfg)
        self.assertEqual(audit()['planned_ineligible_exits'],1)
        rows[0]['fraction']=.81
        with self.assertRaises(AssertionError): audit()
        rows[0]['fraction']=.8; rows[1]['selection']='rank_exit'
        with self.assertRaises(AssertionError): audit()

    def test_turnover_is_one_way_and_exposure_uses_actual_daily_stock_value(self):
        nav = [10000,12000,11000]; stock=[0,6000,2200]
        book = dict(days=[dict(nav_cent=n,stock_cent=s,n_holdings=int(s>0)) for n,s in zip(nav,stock)],orders=[{'gross_cent':4400}])
        stats = dict(turnover_oneway_pct=20,exposure_pct=70/3)
        self.assertAlmostEqual(supplemental_metrics(book,stats)['mean_close_holdings'],2/3)
        with self.assertRaises(ValueError): supplemental_metrics(book,dict(stats,turnover_oneway_pct=40))


if __name__ == '__main__': unittest.main()
