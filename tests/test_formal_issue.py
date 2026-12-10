import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from formal_members import apply_change, main_names
from issue_formal import positions


class FormalIssue(unittest.TestCase):
    def test_change_is_forward_and_nonmutating(self):
        pool={'601059','600000'}
        self.assertEqual(apply_change(pool,{'601059'},{'002294'}),{'600000','002294'})
        self.assertIn('601059',pool)
        for out,ins in [({'000001'},{'002294'}),({'601059'},{'600000'}),({'601059'},set())]:
            with self.assertRaises(ValueError): apply_change(pool,out,ins)

    def test_main_board_only(self):
        self.assertEqual(main_names({'688001','300001','002294','601059'}),{'sz002294','sh601059'})

    def test_rank_ties_and_dates(self):
        rows=pd.DataFrame(dict(date=['b','a','a','b'],symbol=['z','z','a','a'],score=[.01,.3,.3,-.2]))
        self.assertEqual(positions(rows,'score').tolist(),[1,2,1,2])
