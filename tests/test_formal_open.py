import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import pandas as pd
from formal_market import iso,limits,unique_old
from run_formal_open import at_open


class FormalOpening(unittest.TestCase):
    def test_only_exact_duplicate_prices_can_collapse(self):
        q=pd.DataFrame(dict(date=['2025-12-18']*2,symbol=['s']*2,high_limit=[11.,11.]))
        self.assertEqual(unique_old(q)[1],1);q.loc[1,'high_limit']=11.01
        with self.assertRaisesRegex(ValueError,'conflicting'):unique_old(q)

    def test_placeholder_or_bad_limit_pair(self):
        for hi,lo in [(999999.99,.01),(float('nan'),3),(10,10),(0,0),(2,3)]: self.assertEqual(limits(hi,lo),(0,0))
        self.assertEqual(limits(11,9),(1100,900))

    def test_halt_overrides_nonzero_placeholder_without_any_close_field(self):
        q=SimpleNamespace(tdx_open=1000,rq_open=1000,hi=1100,lo=900,halt=True);self.assertEqual(at_open(q),(None,None))
        q.halt=False;quote,band=at_open(q);self.assertEqual((quote.open,band),(1000,(1000,0,0,1100,900)))
        q.hi=0;self.assertIsNone(at_open(q)[1])

    def test_daily_dates_not_intraday(self):
        self.assertEqual(iso(20261023000000),iso(20261023))
        with self.assertRaises(ValueError):iso(20261023150000)
