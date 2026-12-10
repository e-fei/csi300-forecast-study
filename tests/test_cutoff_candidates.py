import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_cutoff_candidates import mature


class CutoffChecks(unittest.TestCase):
    days='2025-09-24 2025-09-25 2025-09-26 2025-09-29 2025-09-30 2025-10-09 2025-10-10'.split()

    def frame(self,h):
        n=len(self.days)-h
        return pd.DataFrame({'date':self.days,'answer_day':self.days[h:]+[None]*h,'ret':[.01]*n+[np.nan]*h})

    def test_october_holidays_and_distinct_price_rank_targets(self):
        for h,want in [(5,self.days[:2]),(6,self.days[:1])]:
            f=self.frame(h);mask=mature(f,self.days,h,'ret','answer_day');self.assertEqual(list(f.loc[mask,'date']),want)

    def test_drop_missing_quote_but_reject_future_truth(self):
        f=self.frame(5);f.loc[1,'ret']=np.nan;self.assertEqual(mature(f,self.days,5,'ret','answer_day').sum(),1)
        f.loc[6,'ret']=.02
        with self.assertRaisesRegex(ValueError,'premature'): mature(f,self.days,5,'ret','answer_day')

    def test_shifted_answer_and_unregistered_signal_fail(self):
        f=self.frame(6);f.loc[0,'answer_day']='2025-10-09'
        with self.assertRaisesRegex(ValueError,'misaligned'): mature(f,self.days,6,'ret','answer_day')
        f=self.frame(6);f.loc[0,'date']='2025-10-01'
        with self.assertRaisesRegex(ValueError,'off-calendar'): mature(f,self.days,6,'ret','answer_day')
