import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from selection_ties import boundary


class TieTests(unittest.TestCase):
    def test_exact_boundary_vs_ties_already_inside(self):
        vals=np.array([1.,.8,.8,.8,.5]); r=boundary(vals,2)
        self.assertEqual((r['split_tie'],r['names_at_cutoff'],r['selected_by_tiebreak']),(1,3,1))
        self.assertEqual(boundary(vals,4)['split_tie'],0)
        self.assertEqual(boundary(np.array([.8,np.nextafter(.8,0)]),1)['split_tie'],0)


if __name__=='__main__': unittest.main()
