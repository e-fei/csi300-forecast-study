import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rebalance_signals import COLS,schedule,select_targets


class SignalTests(unittest.TestCase):
    def test_keep_buffer_but_no_new_stock_from_buffer(self):
        stocks=list('ABCDEFGHIJKLMNOPQRSTUV'); keep,add,remove=select_targets(stocks,['B','T','U','X'])
        self.assertEqual(keep,['B','T']); self.assertEqual(add,list('ACDEFGHI')); self.assertEqual(remove,['U','X'])
        self.assertEqual(select_targets(stocks,[])[1],stocks[:10])

    def test_no_execution_day_outside_fold_and_no_truth_columns(self):
        self.assertEqual(schedule(['01','02','05','06','07','08']),{'01':'02'})
        self.assertEqual(schedule(['01','02','05','06','07','08','09']),{'01':'02','08':'09'})
        self.assertFalse(any(x in COLS for x in ('future_close','price_y','rank_y','entry_open','exit_open','rank_status')))


if __name__=='__main__': unittest.main()
