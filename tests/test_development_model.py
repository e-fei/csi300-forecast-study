import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from development_eval import daily_rank, issue_order, prepare_exam, score_year, training_rows
from development_panel import FEATURES, aligned, labels, market_features, monthly_members, slice_bars, stock_features
from tdx_daily import Bar, RECORD


def quote_frame(n=70):
    ix=pd.bdate_range('2021-12-01',periods=n).strftime('%Y-%m-%d'); a=np.arange(n)+100.
    return pd.DataFrame(dict(open=a+2,high=a+3,low=a-1,close=a,volume=3*a,amount=4*a),index=ix)


class PanelTests(unittest.TestCase):
    def test_no_future_mutation_or_truncation_changes_features(self):
        q=quote_frame(); d=q.index[40]; base=stock_features(q,market_features(q.close))
        other=q.copy(); other.loc[other.index>d]*=2.7
        changed=stock_features(other,market_features(other.close)); short=q.loc[:d]
        pd.testing.assert_frame_equal(base.loc[:d],changed.loc[:d]); pd.testing.assert_frame_equal(base.loc[:d],stock_features(short,market_features(short.close)))
        self.assertEqual(list(base.columns),FEATURES); self.assertFalse(base.iloc[40].isna().any())
        self.assertNotEqual(labels(q).loc[d,'rank_y'],labels(other.assign(open=other.open.mask(other.index==q.index[46],800))).loc[d,'rank_y'])

    def test_raw_file_slicing_and_nontrading_bar(self):
        blob=b''.join(RECORD.pack(d,100,102,98,101,400.,4,0) for d in [20171229,20180102,20250102])
        self.assertEqual(list(slice_bars(blob,['2018-01-01','2024-12-31'])),['2018-01-02'])
        with self.assertRaisesRegex(ValueError,'closed'): aligned({'2022-01-01':Bar(100,102,98,101,100.,10)},['2022-01-03'])

    def test_calendar_horizon_stops_on_missing_quote_not_next_quote(self):
        q=quote_frame(); q.iloc[5,:]=np.nan; y=labels(q)
        self.assertTrue(np.isnan(y.price_y.iloc[0])); self.assertEqual(y.price_date.iloc[0],q.index[5]); self.assertAlmostEqual(y.rank_y.iloc[0],q.open.iloc[6]/q.open.iloc[1]-1)
        self.assertTrue(np.isnan(y.rank_y.iloc[4])); self.assertTrue(np.isnan(y.rank_y.iloc[-1]))

    def test_missing_and_flat_bars(self):
        q=quote_frame(); q.loc[q.index[30],['high','low']]=q.close.iloc[30]; q.iloc[35,:]=np.nan
        feats=stock_features(q,market_features(q.close)); self.assertEqual(feats.close_pos.iloc[30],.5)
        self.assertTrue(np.isnan(feats.vol20.iloc[50])); self.assertFalse(np.isnan(feats.vol20.iloc[56]))
        b=aligned({'2022-01-03':Bar(100,102,98,100,0.,0)},['2022-01-03','2022-01-04'])
        self.assertEqual(b.quote_status.tolist(),['no_turnover','no_bar']); self.assertTrue(b.close.isna().all())

    def test_membership_uses_previous_month_only(self):
        d=['2022-01-04','2022-01-28','2022-02-07']; snapshots={'2021-12':('2021-12-31',['A']), '2022-01':('2022-01-28',['B'])}
        m, rows=monthly_members(d,snapshots); self.assertEqual((m['2022-01'],m['2022-02']),({'A'},{'B'})); self.assertEqual(len(rows),2)
        snapshots['2021-12']=('2022-01-04',['X'])
        with self.assertRaises(ValueError): monthly_members(d,snapshots)


class ExamTests(unittest.TestCase):
    def test_crossing_labels_purged_separately(self):
        q=quote_frame(); p=labels(q).rename_axis('date').reset_index().assign(symbol='A')
        fp=training_rows(p,2022,'price'); fr=training_rows(p,2022,'rank'); self.assertEqual(fp.sum(),fr.sum()+1)
        for h,mask in [('price',fp),('rank',fr)]: self.assertLess(p.loc[mask,h+'_date'].max(),'2022-01-01')
        exam=prepare_exam(p,2021); self.assertEqual(exam.iloc[-1].rank_status,'outside_window'); self.assertTrue(np.isnan(exam.iloc[-1].rank_y))
        p.loc[0,'price_y']=np.nan; self.assertFalse(training_rows(p,2022,'price').iloc[0])

    def test_ranks_before_truth_ties_and_identical_scoring(self):
        n=12; data={'date':['2022-01-04']*n,'symbol':[f'S{i:02}' for i in range(n)],'close':[10.]*n,
              'future_close':[np.nan]+[11.]*(n-1),'price_status':['missing_quote']+['scored']*(n-1),
              'rank_status':['missing_quote']+['scored']*(n-1),'rank_y':[np.nan]+list(range(n-1)),
              'a__price_yuan':[10.]*n,'b__price_yuan':[10.5]*n,'a__rank_score':np.arange(n,0,-1)}
        exam=pd.DataFrame(data); p,r,_,bins,top,_=score_year(exam,['a','b'],['a'],2022)
        self.assertEqual(p.scored.tolist(),[11,11]); self.assertEqual(p.mae_yuan.tolist(),[1,.5]); self.assertEqual(r.top_scored.iloc[0],9)
        self.assertEqual(top.iloc[0].symbol,'S00'); self.assertEqual(bins.issued.sum(),12); self.assertAlmostEqual(r.mean_rank_ic.iloc[0],-1)
        changed=exam.copy(); changed['rank_y']=0; pd.testing.assert_frame_equal(issue_order(changed,'a__rank_score'),issue_order(exam,'a__rank_score'))
        changed['a__rank_score']=1; tied=issue_order(changed.iloc[::-1],'a__rank_score'); self.assertEqual(tied.iloc[0].symbol,'S00')

    def test_tied_spearman_and_too_few_names(self):
        a=pd.DataFrame({'date':['D']*4,'score':[1,1,4,2],'actual':[4,2,2,1]})
        self.assertAlmostEqual(daily_rank(a,3).iloc[0],a.score.corr(a.actual,method='spearman'))
        self.assertTrue(np.isnan(daily_rank(a,5).iloc[0])); self.assertTrue(np.isnan(daily_rank(a.assign(score=1.),3).iloc[0]))


if __name__=='__main__': unittest.main()
