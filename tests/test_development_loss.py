import math
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose_development_loss import FEES, assess_picks, fixed_trades


class LossAttributionTests(unittest.TestCase):
    def setUp(self):
        self.ordered = pd.DataFrame({'symbol':['A','B','C','D'], 'score':[3,2,2,1]})
        self.truth = pd.DataFrame({'symbol':['D','C','B','A'], 'rank_status':['scored']*3+['missing_quote'],
                                   'rank_y':[.1,.3,.2,float('nan')]})
        self.days = pd.DataFrame({'date':['d1','d2','d3'], 'cash_cent':[10000,4900,5000],
                                  'stock_cent':[0,5000,5100], 'receivable_cent':[0,25,0],
                                  'nav_cent':[10000,9925,10100]})
        self.orders = pd.DataFrame({'date':['d2','d2','d3'], 'filled':[2,1,0],
                                    **{k:[4,1,0] for k in FEES}})

    def test_top_not_replaced_after_missing_price_or_tie(self):
        rows, x = assess_picks(self.ordered,self.truth,2,3)
        self.assertEqual(rows.symbol.tolist(),['A','B','C','D'])
        self.assertEqual((x['top_issued'],x['top_scored'],x['pool_scored']),(2,1,3))
        self.assertAlmostEqual(x['top_move_pct'],20)
        self.assertAlmostEqual(x['top_minus_pool_pp'],0)
        self.assertAlmostEqual(x['rank_ic'],math.sqrt(3)/2)

    def test_outside_year_is_missing_not_zero(self):
        self.truth['rank_status'] = 'outside_window'; self.truth['rank_y'] = float('nan')
        _, x = assess_picks(self.ordered,self.truth,2,3)
        self.assertEqual((x['top_scored'],x['outside_window']),(0,4))
        self.assertTrue(math.isnan(x['top_minus_pool_pp']) and math.isnan(x['rank_ic']))

    def test_unissued_truth_cannot_change_outcome(self):
        truth = pd.concat([self.truth,pd.DataFrame({'symbol':['other'],'rank_status':['scored'],'rank_y':[999.]})])
        _, x = assess_picks(self.ordered,truth,2,3)
        self.assertAlmostEqual(x['pool_move_pct'],20)
        with self.assertRaises(ValueError): assess_picks(self.ordered,self.truth.iloc[:-1],2,3)

    def test_only_incurred_cash_is_returned_once_without_reinvestment(self):
        d = fixed_trades(self.days,self.orders,10000)
        self.assertEqual(d.daily_fees_cent.tolist(),[0,25,0])
        self.assertEqual(d.fixed_trades_no_cost_cent.tolist(),[10000,9950,10125])

    def test_reject_cannot_incur_fees_and_account_must_balance(self):
        self.orders.loc[2,'slippage_cent'] = 2
        with self.assertRaises(ValueError): fixed_trades(self.days,self.orders,10000)
        self.orders.loc[2,'slippage_cent'] = 0; self.days.loc[2,'nav_cent'] += 1
        with self.assertRaises(ValueError): fixed_trades(self.days,self.orders,10000)


if __name__ == '__main__': unittest.main()
