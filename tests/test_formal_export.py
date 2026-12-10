import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from export_formal_inputs_bigquant import join_period, normal


class FormalExportChecks(unittest.TestCase):
    def test_after_removal_marks_and_unlimited_placeholders_are_not_buy_permissions(self):
        keys=pd.DataFrame({'date':['2025-10-10']*4,'instrument':['600000.SH','600001.SH','600002.SH','600003.SH']})
        actual=join_period(keys.iloc[:2],keys.assign(open=10),keys.iloc[:3].assign(upper_limit=[11.,999999.99,0],lower_limit=[9.,.01,0]))
        self.assertEqual(actual.band_status.tolist(),['reported','no_limit_placeholder','unsupported','missing'])
        self.assertEqual(actual.index_member.tolist(),[True,True,False,False]);self.assertEqual(actual.open.tolist(),[10]*4)

    def test_reject_duplicate_or_out_of_window_dates(self):
        k=pd.DataFrame({'date':['2025-10-10'],'instrument':['600000.SH']})
        for bad in [pd.concat([k,k]),k.assign(date='2026-10-24')]:
            with self.assertRaises(ValueError): normal(bad)
