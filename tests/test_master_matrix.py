import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from master_matrix_data import boundaries, scaler
from master_matrix_fit import PLAN, model_for
from master_matrix_issue import percentiles


class MatrixControls(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2); torch.manual_seed(18); self.x=torch.randn(7,8,20); self.dev=torch.device('cpu')

    def test_no_market_is_invariant_not_just_zeroing_last_quote(self):
        shifted=self.x.clone();shifted[:,:,16:]+=torch.randn_like(shifted[:,:,16:])*12
        for var in ('no_market','neither'):
            m=model_for(var,0,self.dev).eval(); torch.testing.assert_close(m(self.x),m(shifted),atol=0,rtol=0)
        m=model_for('full',0,self.dev).eval();self.assertFalse(torch.allclose(m(self.x),m(shifted)))

    def test_no_peer_is_per_stock_but_retains_original_one_stock_path(self):
        changed=self.x.clone();changed[1:,:,:16]+=8
        for v,original in [('no_peers','full'),('neither','no_market')]:
            m=model_for(v,2,self.dev).eval(); ref=model_for(original,2,self.dev).eval()
            torch.testing.assert_close(m(changed)[:1],m(self.x)[:1],atol=0,rtol=0)
            torch.testing.assert_close(ref(self.x[:1]),m(self.x[:1]),rtol=1e-5,atol=2e-6)
            self.assertFalse(torch.allclose(ref(self.x)[:1],ref(changed)[:1]))

    def test_daily_tied_percentiles_and_monotonic_invariance(self):
        f=pd.DataFrame({'date':['a','a','a','b','b'],'v':[1.,1.,3.,10.,3.]}); f['t']=np.exp(f.v)
        p=percentiles(f,'v');np.testing.assert_allclose(p,[1/3,1/3,5/6,.75,.25]);np.testing.assert_array_equal(p,percentiles(f,'t'))

    def test_split_comes_from_sessions_not_calendar_endpoints(self):
        days=np.array(['2021-09-30','2021-10-08','2021-12-31','2022-01-04','2022-12-30']); b=boundaries(days,2022)
        self.assertEqual((b['fit_end'],b['first_valid'],b['valid_end'],b['first_test'],b['last_test']),tuple(days))

    def test_registered_factorial_and_paired_seeds(self):
        self.assertEqual(len(PLAN['years'])*len(PLAN['variants'])*len(PLAN['seeds'])*len(PLAN['tasks']),120)
        self.assertEqual(PLAN['seeds'],list(range(5)))
        self.assertEqual(set(PLAN['variants']),{'full','no_peers','no_market','neither'})


if __name__=='__main__': unittest.main()
