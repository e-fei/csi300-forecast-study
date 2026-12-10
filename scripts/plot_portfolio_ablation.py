"""Rebuild the whole A3 comparison figure from its one public aggregate CSV (no private data)."""
import argparse
import csv
from itertools import product
from math import ceil, floor, log10
from pathlib import Path

from plot_development import BLUE, INK, LINE, MUTED, RUST, TEAL, Fig


def axis(values):
    low, high = min(0., min(values)), max(0., max(values)); span = (high-low) or 1.
    base = 10.**floor(log10(span/4)); step = next(s*base for s in (1,2,2.5,5,10) if s*base >= span/4)
    left = floor(low/step); right = max(left+1, ceil(high/step))
    return [n*step for n in range(left,right+1)]


def render(table, figure, rid):
    with table.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    data = {(r['model'], r['budget'], r['exit_rule'], int(r['year'])): r for r in rows}
    models = {'repaired_labels': 'LightGBM 选股', 'momentum20': '20 日动量选股'}
    budgets = {'dynamic':'动态预算', 'full':'100% 预算', 'static':'固定比例'}
    exits = {'cap2':'限 2 只', 'uncapped':'不限'}; colors = {2022: BLUE, 2023: RUST, 2024: TEAL}
    if set(data) != set(product(models, budgets, exits, colors)) or len(data) != len(rows):
        raise ValueError('missing or duplicate chart observation')
    metrics = [('return_pct', '扣费后收益', '%', 1), ('max_dd_pct', '最大回撤', '%', 1),
               ('exposure_pct', '实际平均仓位', '%', 1), ('turnover_oneway_pct', '单边换手', '倍', 100),
               ('frictions_yuan', '交易总摩擦', '千元', 1000)]
    f = Fig('历史实验  /  A3 · 仓位和换手', '同一份股票名单，交易规则怎样改变结果？',
            '每个点是一个从 10 万元起步的独立年度账户。按同一颜色竖着读，可比较只改交易规则会发生什么。', 820)
    for j,(y,c) in enumerate(colors.items()):
        f.key(44+101*j,166,str(y),c)
    f.text(405,166,'“限 2 只”只限制因名次落后而换出；资格退出和调整股数另算。',15,MUTED)
    axes = []
    for j,(field,title,unit,divisor) in enumerate(metrics):
        x0 = 244+195*j; x1 = x0+155
        ticks = axis([float(r[field])/divisor for r in rows]); axes.append((x0,x1,ticks[0],ticks[-1]))
        f.text((x0+x1)/2,209,f'{title}（{unit}）',15,INK,True,'middle')
        for v in ticks:
            x = x0+(x1-x0)*(v-ticks[0])/(ticks[-1]-ticks[0]); f.text(x,236,f'{v:g}',12,MUTED,anchor='middle')
            f.line(x,246,x,703,'#abbabc' if v==0 else LINE,1,'3 3')
    for i,(model,name) in enumerate(models.items()):
        top = 266+226*i; f.text(43,top,name,19,INK,True)
        for j,((b,bname),(e,ename)) in enumerate(product(budgets.items(),exits.items())):
            y0 = top+30+31*j
            f.text(46,y0+5,f'{bname} · {ename}',15,MUTED)
            if j in (1,3,5): f.line(42,y0+15,1195,y0+15,LINE,.8)
            for k,(field,_,_,divisor) in enumerate(metrics):
                x0,x1,lo,hi=axes[k]
                for h,(year,col) in enumerate(colors.items()):
                    v = float(data[model,b,e,year][field])/divisor
                    f.dots(x0+(x1-x0)*(v-lo)/(hi-lo), y0+(h-1)*5, col, 3.8)
    f.line(42,718,1198,718,INK,1)
    f.text(43,745,'仓位按每日收盘实际持股市值计算；换手 1 倍指全年买卖成交金额合计为平均账户资产的 2 倍。',15,MUTED)
    f.text(43,773,'收益含股息，已扣佣金、过户费、印花税、适用的红利税及单边 0.05% 滑点；按各年最后收盘计价。',15,MUTED)
    f.text(43,802,rid+'  |  2022、2023、2024 历史开发年；完整数值及同期基准见比较原表。',13,MUTED)
    figure.write_text('\n'.join([*f.svg,'</g>','</svg>'])+'\n',encoding='utf-8')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('folder',type=Path); a=p.parse_args()
    render(a.folder/'comparison.csv', a.folder/'comparison.svg', a.folder.name)
