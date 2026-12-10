import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_lightgbm_labels import one_symbol
from fetch_issuer_halts import resolve
from rebalance_signals import select_limited, select_targets
from run_revised_lightgbm_account import blind_table
from train_revised_lightgbm import fit_targets


class EntitlementLabels(unittest.TestCase):
    days=pd.bdate_range('2023-06-12',periods=10).strftime('%Y-%m-%d').tolist()

    def labels(self,ex,c=0,s=0,valid=True,missing=None):
        price=np.full(10,12.0);price[ex:]=(12-c)/(1+s)
        other=np.column_stack((price,price,price)); quotes=price.copy()
        if missing is not None: quotes[missing]=np.nan; other[missing]=np.nan
        return one_symbol(self.days,quotes,quotes,other,[(self.days[ex-1],self.days[ex],c,s,valid)])

    def test_cash_credit_at_exit_open_not_at_entry_open(self):
        raw,gross,status,hits=self.labels(6,c=1.2)
        self.assertAlmostEqual(raw[0],-.1);self.assertAlmostEqual(gross[0],0);self.assertEqual((status[0],hits[0]),('ok',1))
        self.assertEqual(self.labels(1,c=1.2)[3][0],0);self.assertAlmostEqual(self.labels(1,c=1.2)[1][0],0)

    def test_stock_distribution_and_cash_follow_record_close(self):
        raw,gross,status,hits=self.labels(2,c=1.2,s=.2)
        self.assertAlmostEqual(raw[0],-.25);self.assertAlmostEqual(gross[0],0);self.assertEqual(hits[0],1)
        self.assertEqual(self.labels(7,c=1.2,s=.2)[3][0],0)

    def test_ambiguous_event_excludes_only_outcome(self):
        raw,gross,status,_=self.labels(3,c=1.,valid=False)
        self.assertTrue(np.isfinite(raw[0]));self.assertTrue(np.isnan(gross[0]));self.assertEqual(status[0],'uncertain_entitlement')

    def test_missing_entry_or_exit_is_not_zero_return(self):
        for i in (1,6):
            raw,gross,status,_=self.labels(3,missing=i)
            self.assertEqual(status[0],'missing_open');self.assertTrue(np.isnan(raw[0]) and np.isnan(gross[0]))

    def test_unexplained_reference_jump_rejects_holding_window(self):
        vals=np.full(10,12.);other=np.column_stack((vals,vals,vals));other[3,2]=8
        raw,gross,status,_=one_symbol(self.days,vals,vals,other,[])
        self.assertEqual(raw[0],0);self.assertTrue(np.isnan(gross[0]));self.assertEqual(status[0],'reference_conflict')


class RevisionRules(unittest.TestCase):
    def test_year_end_purge_and_same_date_midranks(self):
        f=pd.DataFrame({'date':['2021-12-01']*3+['2021-12-02','2021-12-30','2022-01-04','2021-12-01'],
                        'exit':['2021-12-09']*4+['2022-01-06','2022-01-12','2021-12-09'],
                        'gross':[2,2,5,-1,12,33,7],'raw':[1,2,3,4,5,6,7],'status':['ok']*6+['quote_conflict']})
        mask,train=fit_targets(f,2022);self.assertEqual(list(mask),[True]*4+[False]*3)
        np.testing.assert_allclose(train.relative,[-1/6,-1/6,1/3,0],atol=1e-15)

    def test_initial_fill_unlimited_and_worst_first(self):
        order=list('ABCDEFGHIJKLMNOPQRSTUVWX');self.assertEqual(select_limited(order,[]),select_targets(order,[]))
        kept,added,gone=select_limited(order,list('ABCUVWX')+['OUT'])
        self.assertEqual(kept,list('ABCUV'));self.assertEqual(added,list('DEFGH'));self.assertEqual(gone,['OUT','W','X'])

    def test_zero_cap_still_exits_disqualified_and_large_cap_matches_old(self):
        order=list('ABCDEFGHIJKLMNOPQRSTUVWX');held=['B','U','V','OUT1','OUT2'];k,a,g=select_limited(order,held,cap=0)
        self.assertEqual(k,['B','U','V']);self.assertEqual(g,['OUT1','OUT2']);self.assertTrue(set(a)<=set(order[:10]));self.assertEqual(select_limited(order,held,cap=10),select_targets(order,held))

    def test_no_future_column_and_code_order_on_ties(self):
        x=pd.DataFrame({'date':['d','d'],'next_open':['n','n'],'symbol':['z','a'],'close':[1,3],'legacy':[0,0],'gross':[0,0],'relative':[1,1]})
        info=blind_table(x,{'d':'n'});self.assertEqual(info['relative','d'][1],[('a',1,3),('z',2,1)])
        with self.assertRaisesRegex(ValueError,'decision-only'):blind_table(x.assign(gross_actual=.1),{'d':'n'})
        with self.assertRaisesRegex(ValueError,'execution'):blind_table(x,{'d':'wrong'})

    def test_halt_needs_verified_calendar_interval_and_two_quoted_boundaries(self):
        market=SimpleNamespace(calendar=['before','start','last','resume'],bars={'s':{'before':1,'resume':1}},bands={('s','before'):(100,),('s','resume'):(100,)})
        row=dict(symbol='s',start='start',last='last',resume='resume');self.assertEqual(resolve(market,[row]),{('s','start'),('s','last')})
        market.bands['s','last']=(120,)
        with self.assertRaisesRegex(ValueError,'unexpected trade'):resolve(market,[row])


if __name__=='__main__':unittest.main()
