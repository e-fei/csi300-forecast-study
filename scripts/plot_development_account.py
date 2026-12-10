"""Build account-only report figures from a verified run, plus readable local audit tables."""
import argparse
import json
import subprocess

import numpy as np
import pandas as pd

from account_common import AC, ROOT, recorded, sha
from plot_development import Fig, INK, MUTED, TEAL, BLUE, RUST, LINE

NAMES={'lightgbm':'LightGBM','momentum20':'20 日动量','h00300':'沪深 300 全收益'}
COLORS={'lightgbm':TEAL,'momentum20':BLUE,'h00300':'#9b532d'}
REASONS={'filled':'成交','no_open_quote':'无开盘报价','adverse_open_limit':'买时涨停或卖时跌停','positions_full':'旧仓未卖出，已满 10 只',
         'missing_published_limits':'缺少可靠的涨跌停价','basket_exit_at_open':'开盘不在确认名单','opening_source_conflict':'开盘数据冲突',
         'part_cash':'现金仅够部分成交','insufficient_cash':'可用现金不足','unsellable':'不可卖数量','part_unsellable':'部分股份当日不可卖'}


def finish(f,path,run,note):
    f.line(44,f.h-67,1196,f.h-67);f.text(44,f.h-43,note,15,MUTED);f.text(44,f.h-17,run+'  |  2022–2024 历史模拟  |  各年独立，期末按收盘市值估值。',13,MUTED)
    path.write_text('\n'.join([*f.svg,'</g>','</svg>'])+'\n')


def curves(days,agg,out,run):
    f=Fig('投资实验  07','十万元的去向：账户总额与回撤','每个面板是一笔独立的十万元；账户含分红、扣税费和模拟滑点，基准按含股息的指数折算。',h=776)
    for i,k in enumerate(('lightgbm','momentum20','h00300')): f.key(54+i*228,163,NAMES[k],COLORS[k])
    f.text(45,209,'账户总额（万元）',18,INK,True); f.text(45,478,'从此前最高点跌了多少（%）',18,INK,True)
    for col,y in enumerate(AC['years']):
        frames={m:days[(days.year==y)&(days.model==m)].sort_values('date') for m in AC['models']}
        ix=frames['lightgbm'].h00300.to_numpy(); curves={m:row.nav_cent.to_numpy()/1_000_000 for m,row in frames.items()};curves['h00300']=10*ix/ix[0]
        x=80+col*393;w=332;f.text(x+w/2,237,str(y),20,INK,True,'middle')
        for k,(top,height,lo,hi,ticks) in enumerate(((255,159,6,14,[6,8,10,12,14]),(504,146,-40,0,[-40,-30,-20,-10,0]))):
            yp=lambda a:top+height*(hi-a)/(hi-lo)
            for t in ticks:
                f.line(x,yp(t),x+w,yp(t),'#b1bab9' if t in (10,0) else LINE,1);f.text(x-7,yp(t)+4,str(t),12,MUTED,anchor='end')
            for label,pos in [('1 月',0),('年中',.5),('12 月',1)]: f.text(x+pos*w,top+height+21,label,12,MUTED,anchor='middle')
            for name in ('h00300','momentum20','lightgbm'):
                a=curves[name] if k==0 else (curves[name]/np.maximum.accumulate(curves[name])-1)*100
                if min(a)<lo or max(a)>hi: raise ValueError('fixed chart bounds clip observations')
                f.poly([(x+w*i/(len(a)-1),yp(v)) for i,v in enumerate(a)],COLORS[name],2.2 if name!='h00300' else 1.8,'5,4' if name=='h00300' else '')
        gg=agg[(agg.year==y)&(agg.model=='lightgbm')].iloc[0];f.text(x,696,f'模型最大回撤 {gg.max_dd_pct:.1f}% · 基准 {gg.benchmark_max_dd_pct:.1f}%',15,INK,True)
    finish(f,out/'account-curves.svg',run,'上排越高，期末的钱越多；下排从 0 向下，表示相对该账户前期最高点的跌幅。')


def costs(agg,out,run):
    f=Fig('投资实验  08','交易花费：每一笔小额买卖都要付费','两条规则使用相同费率。左侧按项目拆开实际扣除的金额，右侧同时列成交数、总花费及平均股票仓位。',h=620)
    costs=[('commission_yuan','佣金','#1d7d71'),('stamp_yuan','印花税','#647ab2'),('slippage_yuan','滑点','#c18a4c'),('transfer_yuan','过户费','#6c7376'),('dividend_tax_yuan','红利税','#af627a')]
    for i,(_,lab,c) in enumerate(costs): f.key(48+125*i,172,lab,c)
    f.text(805,204,'成交 / 委托',15,MUTED);f.text(957,204,'总花费（元）',15,MUTED);f.text(1090,204,'平均仓位',15,MUTED)
    for i,r in agg.iterrows():
        yy=234+i*49; f.text(48,yy+4,f'{r.year}  {NAMES[r.model]}',16,INK,i%2==1);x=210
        for key,_,color in costs:
            width=565*r[key]/9000;f.rect(x,yy-13,width,18,color);x+=width
        f.text(805,yy+3,f'{r.filled_orders} / {r.orders}',17,INK);f.text(962,yy+3,f'{r.frictions_yuan:,.2f}',17,INK);f.text(1094,yy+3,f'{r.exposure_pct:.1f}%',17,INK)
        if i%2: f.line(46,yy+23,1192,yy+23)
    finish(f,out/'account-costs.svg',run,'费用按人民币计；滑点每笔模拟 0.05% 的开盘成交金额。平均仓位指收盘时股票市值占账户总额的日均比例。')


def views(local,raw):
    orders=pd.read_csv(raw/'orders.csv.gz'); dates=pd.read_csv(raw/'days.csv.gz');orders['模型']=orders.model.map(NAMES);orders['策略信号日']=orders.signal_date;orders['尝试成交日']=orders.date
    orders['股票']=orders.symbol;orders['买卖']=orders.side.map({'sell':'卖','buy':'买'});orders['委托股数']=orders.requested;orders['成交股数']=orders.filled
    orders['结果']=orders.reason.map(REASONS);orders['开盘价（元）']=orders.open_cent/100;orders['成交金额（元）']=orders.gross_cent/100
    orders['本笔费用及滑点（元）']=orders[['commission_cent','stamp_cent','transfer_cent','dividend_tax_cent','slippage_cent']].sum(axis=1)/100
    orders['成交后现金（元）']=orders.cash_after_cent/100
    cols=['模型','策略信号日','尝试成交日','股票','买卖','委托股数','成交股数','结果','开盘价（元）','成交金额（元）','本笔费用及滑点（元）','成交后现金（元）']
    orders.loc[orders.open_cent.eq(0),'开盘价（元）']=np.nan;orders[cols].to_csv(local/'逐笔买卖.csv',index=False,encoding='utf-8-sig',float_format='%.2f')
    ret=pd.DataFrame({'年份':dates.year,'策略':dates.model.map(NAMES),'收盘日期':dates.date,'可用现金（元）':dates.cash_cent/100,'股票市值（元）':dates.stock_cent/100,'待收分红（元）':dates.receivable_cent/100,'账户总额（元）':dates.nav_cent/100,'持仓股票数':dates.n_holdings,'股票仓位（%）':dates.exposure_pct})
    ret.to_csv(local/'每日十万元账户.csv',index=False,encoding='utf-8-sig',float_format='%.2f')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('parent');ap.add_argument('--check',required=True);ap.add_argument('--run-id',required=True);ap.add_argument('--png',action='store_true');a=ap.parse_args()
    with recorded(a.run_id,['scripts/plot_development_account.py','scripts/plot_development.py','scripts/render_event_png.cjs'],'Reproduce figures and local Chinese transaction views from verified historical accounts') as (out,local,m,log):
        ck=json.loads((ROOT/'evidence'/a.check/'manifest.json').read_bytes());src=ROOT/'evidence'/a.parent;raw=ROOT/'private_runs'/a.parent;parent=json.loads((src/'manifest.json').read_bytes());m.update(parent=a.parent,check=a.check)
        if ck['status']!='success' or ck['account_manifest']!=sha(src/'manifest.json') or sha(src/'comparison.csv')!=parent['public_files']['comparison.csv']: raise ValueError('results must match successful check')
        for name in ('days.csv.gz','orders.csv.gz'):
            if sha(raw/name)!=parent['private_files'][name]: raise ValueError('altered display data')
        agg=pd.read_csv(src/'comparison.csv');days=pd.read_csv(raw/'days.csv.gz');curves(days,agg,out,a.parent);costs(agg,out,a.parent);views(local,raw)
        if a.png:
            for f in out.glob('*.svg'): subprocess.run(['node',str(ROOT/'scripts/render_event_png.cjs'),str(f),str(f.with_suffix('.png'))],check=True)
        log('Two publishable figures, full-resolution exports as requested, and two local readable audit tables')
