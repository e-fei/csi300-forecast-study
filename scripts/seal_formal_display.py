"""Create one report-ready private chart and the fixed price scorecard, without logging performance."""
import argparse
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd

from account_common import ROOT, recorded
from build_lightgbm_labels import checked, save, sealed
from formal_market import F, parent
from plot_development import BLUE, GRAY, INK, LINE, MUTED, RUST, TEAL, Fig
from run_formal_ledgers import CF
from stage_formal_inputs import formal_calendar

LEDGER='formal-ledger-20261129-a'; DIGEST='2f6e962130fd2d4460f319e091ede63368488f56cdaa7c564949b0437338a3da'


def plot(d,cal,fig,rid):
    cnt=d.pivot(index='date',columns='model',values='nav_cent').reindex(cal)
    if cnt.isna().any().any() or list(cnt[F['rank']].iloc[0])!=[10000000]*3:raise ValueError('incomplete account graph')
    cars=cnt/1000000; benchmark=d.groupby('date').h00300
    if not benchmark.nunique().eq(1).all():raise ValueError('mixed benchmarks')
    b=benchmark.first().reindex(cal);cars['benchmark']=10*b/b.iloc[0]
    draw=100*(cars/cars.cummax()-1); colors={'benchmark':GRAY,'momentum20':RUST,'price_head':BLUE,'repaired':TEAL}
    labels=['沪深 300 全收益','20 日动量','按价格模型涨幅选股','按排序模型选股']; f=Fig('正式测试   /   已封存','相同十万元起点：净值与回撤',f'{cal[0]} 至 {cal[-1]}，每日收盘估值。三策略用相同交易规则，基准按同日起点归一化。',750)
    for i,(name,color) in enumerate(colors.items()):f.key(50+i*290,170,labels[i],color)
    x=lambda i:110+1035*i/(len(cal)-1)
    for series,top,bottom,title in [(cars,235,405,'收盘总资产（万元）'),(draw,480,631,'距此前最高点（%）')]:
        f.text(45,top-20,title,16,INK,True);lo=float(series.min().min());hi=float(series.max().max());pad=max((hi-lo)*.04,.001);low=lo-pad;high=hi+pad
        y=lambda v:bottom-(v-low)/(high-low)*(bottom-top)
        for val in np.linspace(lo,hi,5):f.line(105,y(val),1148,y(val),LINE);f.text(94,y(val)+4,f'{val:.1f}',13,MUTED,anchor='end')
        for name,color in colors.items():f.poly([(x(i),y(v)) for i,v in enumerate(series[name])],color,2)
    for i in (0,len(cal)//2,len(cal)-1):f.text(x(i),657,cal[i],14,MUTED,anchor='middle')
    f.line(42,681,1198,681);f.text(43,707,'模拟交易扣佣金、过户费、印花税、适用红利税及单边 5 个基点滑点，期末不强行卖出。',15,INK)
    f.text(43,735,LEDGER+'  |  '+rid,13,MUTED);fig.write_text('\n'.join([*f.svg,'</g>','</svg>'])+'\n')
    curves=ET.parse(fig).findall('.//{*}polyline')
    if len(curves)!=8 or any(len(v.get('points').split())!=len(cal) for v in curves):raise ValueError('incomplete plotted series')


def run(rid):
    with recorded(rid,['scripts/seal_formal_display.py','scripts/plot_development.py','configs/formal-issuance-v1.json','configs/formal-ledger-v1.json'],
                  'Held-back price MAE and NAV/drawdown figure; no comparative performance logged') as (out,local,m,log):
        lm,h=sealed(LEDGER); qm,qh=sealed(CF['quote_run']); sm,sp=parent('signals_run','signals_manifest');cal=formal_calendar()
        if h!=DIGEST or qh!=CF['quote_manifest']:raise ValueError('unverified ledger/quote inputs')
        def artifact(run,name,manifest):return checked(ROOT/'private_runs'/run/name,manifest['private_files'][name])
        d=pd.read_csv(artifact(LEDGER,'days.csv.gz',lm));plot(d,cal,local/'nav-and-drawdown.svg',rid)
        proj=pd.read_csv(artifact(CF['quote_run'],'quote-projection.csv.gz',qm)); pred=pd.read_csv(checked(sp/'issued.csv.gz',sm['private_files']['issued.csv.gz']),float_precision='round_trip')
        comparable=proj.loc[~proj.halt & proj.tdx_close.gt(0) & proj.tdx_close.eq(proj.rq_close),['date','symbol','rq_close']].rename(columns={'date':'target_date_in_period'})
        targets=pred.date.map(dict(zip(cal,cal[5:])))
        if not targets.equals(pred.target_date_in_period):raise ValueError('incorrect five-session price horizon')
        scored=pred[pred.target_date_in_period.notna()].merge(comparable,on=['target_date_in_period','symbol'],validate='one_to_one',how='inner')
        actual=scored.rq_close/100; rows=[]
        for k in F['price']:
            err=(scored[k+'_yuan']-actual).abs();rows.append(dict(model=k,common_stock_days=len(scored),mae_yuan=err.mean(),median_abs_error_yuan=err.median(),p90_abs_error_yuan=err.quantile(.9)))
        save(pd.DataFrame(rows),local/'five-day-price-sealed.csv');m.update(seed=73,years=[2025,2026],ledger=h,period=[cal[0],cal[-1]],
              price_rows_issued=len(pred),horizon_inside=int(targets.notna().sum()),common_price_targets=len(scored),
              target_quote_unavailable=int(targets.notna().sum())-len(scored),out_of_window=int(targets.isna().sum()),chart_series=8,chart_sessions=len(cal))
        log(f'{len(scored):,} common five-day price outcomes and two chart panels saved privately. No returns or price-error values printed.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);run(p.parse_args().run_id)
