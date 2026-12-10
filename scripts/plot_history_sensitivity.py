"""Plot the sealed one-at-a-time historical return changes using only the standard library."""
import argparse
import csv
import json
import math
from pathlib import Path

from fetch_tdx_intake import sha
from plot_development import BLUE, Fig, INK, LINE, MUTED, RUST


def plot(folder, output):
    table = folder/'comparison.csv'
    manifest = json.loads((folder/'manifest.json').read_bytes())
    if manifest['status'] != 'success' or sha(table) != manifest['public_files']['comparison.csv']:
        raise ValueError('Unverified sensitivity results')
    with table.open() as stream:
        rows = {(row['model'],int(row['year']),row['scenario']):float(row['return_pct'])
                for row in csv.DictReader(stream)}
    names = {'repaired_labels':'LightGBM 原主策略','master':'MASTER 五种子','mom75_lowvol25':'动量与低波动'}
    changes = {key:value-rows[key[:2]+('base',)] for key,value in rows.items() if key[-1]!='base'}
    low = 2*math.floor(min(changes.values())/2)
    high = 2*math.ceil(max(changes.values())/2)
    f = Fig('2022–2024 历史开发期 · 交易规则敏感性', '交易成本和调仓频率怎样改变收益？',
            '每次只改一项。点位表示扣费收益相对原设置的变化，单位为百分点。', 590)
    f.key(44,170,'佣金与滑点加倍',RUST)
    f.key(250,170,'每十日调仓',BLUE)
    for i,(model,name) in enumerate(names.items()):
        x0 = 96+i*394
        width = 316
        x = lambda v: x0+width*(v-low)/(high-low)
        f.text(x0+width/2,218,name,21,INK,True,'middle')
        for tick in range(low,high+1,2):
            f.line(x(tick),248,x(tick),440,INK if tick==0 else LINE,1.3 if tick==0 else .8)
            f.text(x(tick),464,str(tick),12,MUTED,anchor='middle')
        for j,year in enumerate((2022,2023,2024)):
            y0 = 280+64*j
            f.text(x0-8,y0+4,str(year),13,MUTED,anchor='end')
            for scene,dy,col in [('double_cost',-8,RUST),('ten_sessions',8,BLUE)]:
                v = changes[model,year,scene]
                f.line(x(0),y0+dy,x(v),y0+dy,col,2)
                f.dots(x(v),y0+dy,col,4)
    f.line(42,490,1198,490,LINE)
    f.text(43,530,'原设置每五个交易日调仓，每笔单边滑点为 0.05%，最低佣金为 5 元。双倍情形同时提高佣金费率、最低佣金与滑点。',16,MUTED)
    f.text(43,562,'每个策略每年独立从 10 万元起步，扣除实际模拟费用，期末按收盘估值。',15,MUTED)
    output.write_text('\n'.join([*f.svg,'</g>','</svg>'])+'\n',encoding='utf-8')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    plot(args.folder,args.output)
