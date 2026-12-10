import datetime as dt
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from tdx_daily import Bar, RECORD, binary_bars, course_bars, coverage, unchanged
from run_tdx_intake import checked_days


DATES = ('2024-01-02','2024-01-03','2024-01-04','2024-01-05','2024-01-08','2024-01-09','2024-01-10')


def valid(p=1000):
    return Bar(p,p+10,p-10,p,1000.0,100)


class DailyTests(unittest.TestCase):
    def test_binary_layout(self):
        price = RECORD.pack(20240102,101,103,99,100,15000.,1200,0)
        self.assertEqual(binary_bars(price)[DATES[0]],Bar(101,103,99,100,15000.,1200))

    def test_truncation_and_duplicate(self):
        rec=RECORD.pack(20240102,101,103,99,100,15000.,1200,0)
        for bad in (b'',rec[:-1],rec+rec):
            with self.subTest(size=len(bad)), self.assertRaises(ValueError): binary_bars(bad)

    def test_volume_and_ohlc(self):
        self.assertEqual(Bar(10,20,9,21,100,1).status(),'invalid')
        self.assertEqual(Bar(10,20,9,12,float('nan'),1).status(),'invalid')
        self.assertEqual(Bar(10,20,9,12,100,0).status(),'no_turnover')

    def test_text_and_binary_agree_on_scale(self):
        raw=('399006 创业板指 日线 不复权\r\n 日期 开盘 最高 最低 收盘 成交量 成交额\r\n'
             '2024/01/02 1.01 1.03 0.99 1.00 1200 15000.00\r\n#数据来源:通达信')
        for enc in ('gb18030','utf-8-sig'):
            v=course_bars(raw.encode(enc),'sz399006')[DATES[0]]
            self.assertEqual(v,Bar(101,103,99,100,15000.,1200))
        with self.assertRaises(ValueError): course_bars(raw.replace('不复权','前复权').encode(),'sz399006')

    def test_missing_and_weekend_are_separate(self):
        status,gaps=coverage({DATES[0]:valid(),'2024-01-06':valid()},DATES[:2],'2024-01-01','2024-01-07')
        self.assertEqual((status['usable'],status['off_calendar'],status['missing']),(1,1,1))
        self.assertEqual(gaps,[(DATES[1],'missing'),('2024-01-06','off_calendar')])

    def test_exact_fifth_market_session_no_forward_fill(self):
        bars={d:valid() for d in DATES}; del bars[DATES[5]]
        records=list(unchanged(bars,DATES,5))
        self.assertEqual(records[0],(DATES[0],DATES[5],1000,None,'no_target_quote'))
        self.assertEqual(records[1],(DATES[1],DATES[6],1000,1000,'scored'))

    def test_future_changes_cannot_change_prediction(self):
        bars={d:valid() for d in DATES}; before=next(unchanged(bars,DATES,5))
        bars[DATES[5]]=valid(2500); after=next(unchanged(bars,DATES,5))
        self.assertEqual(before[:3],after[:3]); self.assertNotEqual(before[3],after[3])

    def test_boundary_never_scores_next_window(self):
        bars={d:valid() for d in DATES}; rows=list(unchanged(bars,DATES[:5],5))
        self.assertTrue(all(r[1] is None and r[-1]=='outside_window' for r in rows))

    def test_weekend_duplicate_and_wrong_query_rejected(self):
        for dates,sql in ((['2024-01-06'],'ok'),([DATES[0]]*2,'ok'),([DATES[0]],'other')):
            doc={'query_execution_status':'Success','sql_query':sql,'rows':[{'day':d} for d in dates]}
            with self.assertRaises(ValueError): checked_days(doc,'ok','2024-01-01','2024-12-31')


if __name__=='__main__': unittest.main()
