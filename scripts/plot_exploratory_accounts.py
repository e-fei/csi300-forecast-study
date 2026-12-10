"""Plot every candidate from the post-period exploration with its independently checked ledger."""
import argparse
import csv
import math

from account_common import ROOT, recorded, sha
from plot_development import Fig, INK, LINE, MUTED, RUST, TEAL

NAMES = {
    'lgb_mom75':'动量 75% ＋ LightGBM 25%',
    'master12_mom75':'动量 75% ＋ MASTER 25%',
    'momentum20':'纯动量',
    'mom75_lowvol25':'动量 75% ＋ 低波动 25%',
    'mom75_lowvol25_bearhalf':'动量＋低波动，弱市减半仓',
    'master12_mom75_bearhalf':'动量＋MASTER，弱市减半仓',
    'lgb_mom75_bearhalf':'动量＋LightGBM，弱市减半仓',
    'tri_mom50_lgb25_master25':'动量 50% ＋ 两个模型各 25%',
    'mom75_lowdown25':'动量 75% ＋ 低下行波动 25%',
}
PARENT = ROOT/'evidence'/'master-explore-20261206-e'


def render(run_id):
    with recorded(run_id,['scripts/plot_exploratory_accounts.py','scripts/plot_development.py'],
                  'Visual comparison of all nine already published post-period accounts') as (out,local,meta,log):
        files = {'comparison.csv':'0c22c5099b9b9f10f462cba7c32ec710b34103c3ae390d8c7295181e8d7c3f28',
                 'reconciliation.csv':'2785f15d1da38fa831d695ba0ba8e267a30c87ddc64b7414d5f94b48f24c3abf'}
        for file,digest in files.items():
            if sha(PARENT/file) != digest:
                raise ValueError('Input changed: '+file)
        with (PARENT/'comparison.csv').open() as stream:
            rows = {r['model']:r for r in csv.DictReader(stream)}
        with (PARENT/'reconciliation.csv').open() as stream:
            audit = {r['model']:r for r in csv.DictReader(stream)}
        assert set(rows)==set(audit)==set(NAMES)
        f = Fig('正式期后调优 / 探索性结果', '九种选股组合的收益与回撤',
                '2025-10-10 至 2026-10-23，每个账户独立从 10 万元起步，同期沪深 300 全收益指数下跌 8.82%。', 722)
        panels = [(330,675,-4,12,TEAL,'累计收益（%）','return_pct',4),
                  (788,1168,0,20,RUST,'最大回撤（%）','max_dd_pct',5)]
        for left,right,lo,hi,color,title,field,step in panels:
            x = lambda v: left+(right-left)*(v-lo)/(hi-lo)
            f.text(left,181,title,19,INK,True)
            for tick in range(lo,hi+1,step):
                f.line(x(tick),223,x(tick),616,INK if tick==0 else LINE,.9)
                f.text(x(tick),215,str(tick),13,MUTED,anchor='middle')
            for i,(model,name) in enumerate(NAMES.items()):
                r=rows[model]; a=audit[model]; val=float(r[field]); y=248+43*i
                assert lo<=val<=hi and int(a['max_nav_difference_cent'])==0
                assert round(float(r['final_yuan'])*100)==int(a['final_cent'])
                assert math.isclose(float(r['max_dd_pct']),float(a['drawdown_pct']),abs_tol=1e-8)
                if field=='return_pct': f.text(44,y+5,name,16,INK)
                f.line(x(0),y,x(val),y,color,3)
                f.dots(x(val),y,color,4.5)
                f.text(x(val)+8,y-7,f'{val:+.2f}' if field=='return_pct' else f'{val:.2f}',13,INK)
        f.line(42,635,1198,635,LINE)
        f.text(42,667,'收益已扣全部模拟费用；最大回撤为收盘资产从前高到低点的最大跌幅。权重指选股分数占比。',16,MUTED)
        f.text(42,698,'弱市减半仓指大盘过去 20 个交易日下跌时，将原股票仓位预算减半。',15,MUTED)
        (out/'exploration.svg').write_text('\n'.join([*f.svg,'</g>','</svg>'])+'\n')
        meta.update(input_sha256=files, years=[2025,2026], accounts=len(rows), parent=PARENT.name)
        log('All nine reconciled exploratory accounts plotted.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',required=True)
    render(p.parse_args().run_id)
