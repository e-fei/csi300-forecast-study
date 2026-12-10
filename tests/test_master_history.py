import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from master_checks import coverage
from master_data import CFG, Quotes, scaling, standardized, truths
from master_network import Inputs, make_model, one_epoch, predictions, split_dates


class Flat(torch.nn.Module):
    def forward(self, x): return torch.zeros_like(x[:, -1, 0])


class MasterHistoryChecks(unittest.TestCase):
    def setUp(self):
        # One stock has no prior membership; both are eligible on the issue day.
        self.x = np.arange(12*2*20, dtype='float32').reshape(12,2,20)
        self.keys = np.array(['sh600010','sz000001']); self.mask = np.ones((12,2),bool); self.mask[:7,1] = False
        self.days = np.array('2023-09-18 2023-09-19 2023-09-20 2023-09-21 2023-09-22 2023-09-25 2023-09-26 2023-09-27 2023-09-28 2023-10-09 2023-10-10 2023-10-11'.split())
        self.view = Inputs(self.days,self.x,self.mask,8)

    def test_calendar_window_not_previous_eight_member_observations(self):
        ids,x = self.view.day(7); np.testing.assert_array_equal(ids,[0,1]); np.testing.assert_array_equal(x[1],self.x[:8,1])
        self.x[8:] += 1e4; np.testing.assert_array_equal(self.view.day(7)[1],x)
        with self.assertRaises(IndexError): self.view.day(6)

    def test_real_network_future_features_cannot_change_either_output(self):
        device=torch.device('cpu'); models=[make_model(CFG,16,device).eval() for _ in range(2)]
        close=np.ones((12,2))*9; before=predictions(self.view,7,models,close,self.keys,CFG)
        self.x[8:]=-12345; self.mask[8:]=False; close[8:]=np.nan
        after=predictions(self.view,7,models,close,self.keys,CFG)
        for col in before: np.testing.assert_array_equal(before[col],after[col])

    def test_deleting_all_future_quotes_preserves_signal_keys_and_prices(self):
        bars=np.broadcast_to(np.arange(12)[:,None,None]+10.,(12,2,6)).copy()
        q=Quotes(self.days,self.keys,bars,np.ones(12),self.mask)
        # Endpoint of Sept 20 advances across the National Day holiday for the ranking, not for price.
        r=pd.DataFrame(dict(date=[self.days[2],self.days[3]],symbol=self.keys,exit=[self.days[8],self.days[9]],gross=[.02,.05],status=['ok','ok']))
        f=truths(q,r,self.days[2],self.days[8]); self.assertEqual(list(f.price_date),list(self.days[7:9]))
        self.assertEqual(list(f.exit),[self.days[8],'9999']); self.assertTrue(np.isnan(f.gross.iloc[1])); self.assertAlmostEqual(f.price_y.iloc[1],18/13-1)
        bars[7:]=np.nan; erased=truths(q,r,self.days[2],self.days[8]); self.assertTrue(erased.price_y.isna().all())
        self.assertTrue(f[['date','symbol']].equals(erased[['date','symbol']]))

    def test_preprocessing_excludes_even_boundary_signals_and_uses_mean_for_missing_lag(self):
        m,s,last,n=scaling(self.days,self.x,self.mask); self.assertEqual(last,self.days[2]); self.assertEqual(n,3)
        self.x[3:]=1e8; m2,s2,_,_=scaling(self.days,self.x,self.mask)
        np.testing.assert_array_equal(m,m2); np.testing.assert_array_equal(s,s2)
        self.x[0,1,0]=np.nan; self.assertEqual(standardized(self.x,m,s)[0,1,0],0)

    def test_unlabelled_peer_stays_in_attention_but_not_loss(self):
        class Peers(torch.nn.Module):
            def forward(self,x): return x[:, -1, 0] + x[:, -1, 0].mean()
        y=np.full((12,2),np.nan,dtype='float32'); y[7,0]=50
        expected=(self.x[7,0,0]+self.x[7,:,0].mean()-50)**2
        loss,_=one_epoch(Peers(),self.view,y,[7],torch.device('cpu'))
        self.assertEqual(loss,expected)

    def test_training_view_rejects_future_calendar_and_ineligible_labels(self):
        y=np.ones((12,2)); cfg=dict(first_train=self.days[0],fit_end=self.days[8],first_valid=self.days[9],valid_end=self.days[-1]); y[~self.mask]=np.nan
        a,b=split_dates(self.view,y,cfg); self.assertEqual((a[-1],b[0]),(8,9))
        with self.assertRaises(ValueError): split_dates(self.view,y,dict(cfg,valid_end=self.days[-2]))
        y[0,1]=3
        with self.assertRaises(ValueError): split_dates(self.view,y,cfg)

    def test_every_eligible_name_and_lexical_ties(self):
        models=[Flat().eval(),Flat().eval()]; close=np.full((12,2),10.)
        frame=pd.DataFrame(predictions(self.view,7,models,close,self.keys,CFG)); keys=frame[['date','symbol']].copy()
        np.testing.assert_array_equal(frame.predicted_close_t5_yuan,[10.,10.]); np.testing.assert_array_equal(frame.rank_position,[1,2])
        self.assertEqual(coverage(frame,keys)['issued'],2)
        with self.assertRaises(AssertionError): coverage(frame.iloc[:1],keys)

    def test_shifted_rank_endpoint_fails_closed(self):
        q=Quotes(self.days,self.keys,np.ones((12,2,6)),np.ones(12),self.mask)
        r=pd.DataFrame(dict(date=[self.days[2]],symbol=[self.keys[0]],exit=[self.days[7]],gross=[.1],status=['ok']))
        with self.assertRaisesRegex(ValueError,'misaligned'): truths(q,r,self.days[2],self.days[8])
