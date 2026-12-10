import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from historical_gap_quotes import prices, validate
from run_history_repair import MODELS, decision_table


class HistoricalGapChecks(unittest.TestCase):
    def test_published_change_points_to_ex_reference_not_previous_raw_close(self):
        self.assertEqual(prices('2019-07-01,9.51,9.60,1.05,0.10'),(951,960,950))
        for row in ['2019-07-01,9.51,9.60,3.00,0.10','2019-07-01,9.51,9.60,-,-']:
            self.assertEqual(prices(row),(951,960,None))

    def test_gaps_allowed_but_no_future_duplicate_or_nonpositive_quote(self):
        a='2024-10-10,10.00,10.00,0.00,0.00'; b=a.replace('10-10','10-14')
        validate('sh600837',[a,b]);
        for rows in ([a,a],[b,a],[a.replace('2024','2025')],[],[a.replace('10.00','0.00')]):
            with self.assertRaises(ValueError): validate('sh600837',rows)

    def test_orders_cannot_receive_answers_and_ties_break_by_code(self):
        d='2024-01-02';n='2024-01-03';s=pd.DataFrame({'date':[d,d],'symbol':['zz','aa'],'close':[9.,9.],**{k:[.3,.3] for k in MODELS}})
        info=decision_table(s,{d:n}); self.assertEqual(info['repaired_labels',d],(n,[('aa',1,9.),('zz',2,9.)]))
        with self.assertRaises(ValueError): decision_table(s.assign(gross=[-.1,.2]),{d:n})
