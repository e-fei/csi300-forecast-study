import sys
import unittest
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_formal_ledgers import check_uncorroborated_splits


class FormalLedger(unittest.TestCase):
    def test_unverified_split_blocks_prior_owner_not_ex_date_buyer(self):
        days=['2026-05-22','2026-05-25'];p=pd.DataFrame([{'date':days[1],'symbol':'s','shares':100}]);w=[('s',days[1])]
        check_uncorroborated_splits(p,days,w);p.loc[0,'date']=days[0]
        with self.assertRaisesRegex(ValueError,'carried holding'):check_uncorroborated_splits(p,days,w)
