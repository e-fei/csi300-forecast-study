"""One paired development figure from comparison.csv; requires no private data."""
import argparse
import csv
import math
from pathlib import Path

from plot_development import BLUE, GRAY, INK, LINE, MUTED, RUST, TEAL, Fig


def render(table,figure,rid):
    with table.open() as src: rows=list(csv.DictReader(src))
    by={(int(r['year']),r['model']):r for r in rows}; years=sorted({y for y,_ in by})
    kinds=[('index','沪深300全收益',GRAY),('momentum20','20日动量',RUST),('original_labels','补数据前',BLUE),('repaired_labels','补数据后',TEAL)]
    f=Fig('实验  /  九只历史股票的数据修补','补回历史数据，选股结果变了多少？','2022、2023、2024 年各从 10 万元起步。三个模拟账户用相同的前夜现金、仓位、调仓规则和费用。',666)
    for i,(_,name,color) in enumerate(kinds): f.key(75+275*i,169,name,color)
    for i,(metric,bm,title) in enumerate([('return_pct','benchmark_pct','全年收益（%，越高越好）'),('max_dd_pct','benchmark_max_dd_pct','最大回撤（%，越小越好）')]):
        x0=110+600*i; x1=x0+438
        vals={(y,k):float(by[y,'repaired_labels'][bm] if k=='index' else by[y,k][metric]) for y in years for k,_,_ in kinds}
        lo=10*math.floor(min(0,*vals.values())/10); hi=max(lo+10,10*math.ceil(max(0,*vals.values())/10));x=lambda a:x0+(x1-x0)*(a-lo)/(hi-lo)
        f.text(x0-59,215,title,21,INK,True)
        for step in range(lo,hi+1,10):
            f.line(x(step),239,x(step),559,INK if step==0 else LINE);f.text(x(step),581,str(step),13,MUTED,anchor='middle')
        for j,year in enumerate(years):
            y0=250+107*j;f.text(x0-60,y0+33,str(year),16,INK,True)
            for h,(k,_,c) in enumerate(kinds):
                val=vals[year,k]; yy=y0+22*h; xval=x(val);f.rect(min(x(0),xval),yy,max(.9,abs(xval-x(0))),9,c)
                f.text(xval+5 if val>=0 else xval-5,yy+9,f'{val:.1f}',12,c,True,'start' if val>=0 else 'end')
    f.line(42,604,1198,604);f.text(43,629,'收益已计股息、手续费、税费与单边 0.05% 滑点；指数为同区间全收益比较基准。',15,MUTED)
    f.text(43,650,rid+'  |  仅历史开发期，非课程正式投资期。',13,MUTED);figure.write_text('\n'.join([*f.svg,'</g>','</svg>'])+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dir',type=Path);a=p.parse_args();render(a.dir/'comparison.csv',a.dir/'comparison.svg',a.dir.name)
