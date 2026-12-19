"""Static, public-only regression checks for the study's interactive replay."""
from pathlib import Path
import json
import unittest


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'docs'
if (ROOT / 'project-page' / 'dist').is_dir():
    SITE = ROOT / 'project-page' / 'dist'


def asset(name, variable):
    content = (SITE / name).read_text(encoding='utf-8')
    target, sep, body = content.partition('=')
    if not sep or target.strip() != 'window.' + variable:
        raise ValueError(f'Unexpected assignment in {name}')
    return json.loads(body.strip().removesuffix(';'))


class ReplayPage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.replay = asset('replay-data.js', 'CSI_REPLAY')
        cls.days = cls.replay['days']
        cls.main = asset('data.js', 'STUDY_DATA')

    def test_entire_period_and_balances(self):
        nav = next(s['nav'] for s in self.main['frozen'] if s['id'] == 'repaired')
        self.assertEqual(len(self.days), 252)
        self.assertEqual([d['date'] for d in self.days], self.main['dates'])
        self.assertEqual([d['nav'] for d in self.days], [round(100*v) for v in nav])
        previous = 10000000
        for day in self.days:
            self.assertEqual(day['stock'] + day['cash'] + day['due'], day['nav'])
            self.assertEqual(sum(r['pnl'] for r in day['rows']), day['nav']-previous)
            previous = day['nav']
        self.assertEqual(previous, 9967469)
        self.assertEqual(sum(d['fees'] for d in self.days), 328178)

    def test_signal_dates_and_decisions(self):
        for i, day in enumerate(self.days):
            expected = self.days[i-1]['date'] if i % 5 == 1 else None
            self.assertEqual(day['signal'], expected)
        rows = [r for d in self.days if d['signal'] for r in d['rows']]
        self.assertEqual(sum(bool(d['signal']) for d in self.days), 51)
        self.assertEqual(sum(r['state']=='filled' for r in rows), 312)
        self.assertEqual(sum(r['state']=='no_prior_slot' for r in rows), 81)
        self.assertEqual(sum(r['state']=='below_one_lot' for r in rows), 22)

    def test_public_allowlist(self):
        self.assertIs(self.replay['private'], False)
        self.assertEqual(set(self.replay), {'private','peak','trough','focus','days'})
        self.assertEqual(self.replay['focus'], '2026-01-14')
        named = []
        for day in self.days:
            self.assertEqual(set(day), {'date','nav','cash','stock','due','fees','signal','rows'})
            for row in day['rows']:
                keys = {'rank','action','state','pnl'}
                if 'symbol' in row:
                    self.assertEqual(day['date'], self.replay['focus'])
                    named.append((row['symbol'],row['rank'],row['plan'],row['filled'],row['fee']))
                    keys.update(('symbol','plan','filled','fee'))
                self.assertEqual(set(row),keys)
                self.assertIn(row['action'], ('buy','sell','hold'))
                self.assertIn(row['state'], ('filled','unchanged','below_one_lot','no_prior_slot'))
        self.assertCountEqual(named, [
            ('600015',23,1400,1400,1457), ('000651',29,200,200,1314),
            ('600600',2,100,100,819), ('002352',3,200,200,896),
            ('601169',8,1700,0,0), ('601018',9,2600,0,0)
        ])
