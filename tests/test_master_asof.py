import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from master_asof_audit import check_label_bounds
from master_gpu_view import parse


class AsOfTest(unittest.TestCase):
    def setUp(self):
        self.days = np.array([f'2022-01-{i:02d}' for i in range(1,18)])
        self.y = np.full((17,2,2),np.nan)
        self.y[[1,9],:,:] = 1
        self.meta = dict(bounds=dict(first_train=self.days[1],fit_end=self.days[7],first_valid=self.days[9],valid_end=self.days[-1]),counts=[
            dict(task=t,split=s,rows=2,dates=1,last_signal=self.days[i],last_answer=self.days[i+h])
            for i,s in ((1,'fit'),(9,'validation')) for t,h in (('price',5),('ranking',6))])

    def test_two_objectives_have_distinct_inclusive_maturity_dates(self):
        rows=check_label_bounds(self.days,self.y,self.meta); self.assertEqual(len(rows),4)
        self.assertEqual(rows[0]['last_answer'],self.days[6]); self.assertEqual(rows[2]['last_answer'],self.days[7])

    def test_reject_fit_label_that_settles_inside_later_validation_period(self):
        self.y[5,0,0]=1
        with self.assertRaisesRegex(ValueError,'future'): check_label_bounds(self.days,self.y,self.meta)

    def test_reject_end_of_archive_and_pre_fit_targets(self):
        self.y[16,0,1]=1
        with self.assertRaisesRegex(ValueError,'future'): check_label_bounds(self.days,self.y,self.meta)
        self.y[16]=np.nan; self.y[0,1,0]=1
        with self.assertRaisesRegex(ValueError,'outside'): check_label_bounds(self.days,self.y,self.meta)

    def test_reject_incorrect_fold_counts(self):
        self.meta['counts'][0]['rows']+=1
        with self.assertRaisesRegex(ValueError,'counts'): check_label_bounds(self.days,self.y,self.meta)


class LiveViewTest(unittest.TestCase):
    fixture=('2026-11-29T08:16:11Z\n0, NVIDIA A800-SXM4-80GB, 39, 731, 81920, 37\n'
             '1, NVIDIA A800-SXM4-80GB, 39, 731, 81920, 37\n'
             'EPOCH 2026-11-29T08:16:07+00:00 2023-full-s0-price 2 of 8\n'
             'EPOCH 2026-11-29T08:16:07+00:00 2023-full-s0-ranking 2 of 8\n')

    def test_runs_link_to_driver_rows_and_beijing_clock(self):
        x=parse(self.fixture); self.assertEqual(x['beijing'],'2026-11-29 16:16:11')
        self.assertEqual([(r['index'],r['epoch_age_s']) for r in x['cards']],[(0,4.),(1,4.)])

    def test_refuses_wrong_card_identity_or_lane_and_unsanitized_log(self):
        for src,dst in [('1, NVIDIA','3, NVIDIA'),('s0-ranking','s0-price'),('s0-price','s0-price user')]:
            with self.subTest(field=src),self.assertRaises(ValueError): parse(self.fixture.replace(src,dst))

