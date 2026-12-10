"""Tables and reproducible figures from sealed development runs; never a model-selection loop."""
import argparse
import json
import math
import subprocess

import numpy as np
import pandas as pd

from account_common import AC, RAW, ROOT, recorded, sha
from build_lightgbm_labels import checked, save, sealed
from development_panel import FACTORS
from fetch_lightgbm_actions import CONFIG, V
from plot_development import BLUE, GRAY, INK, LINE, MUTED, RUST, TEAL, Fig

PRIMARY=V['main'];BASE='legacy_original'; YEARS=V['years']
NAMES={'legacy':'旧版涨幅','raw_matched':'同样本未复权涨幅','gross':'含分红涨幅','relative':'同日相对名次'}
POLICIES={'original':'旧换仓','limited':'最多主动换出两只'}
FEES=['commission_cent','transfer_cent','stamp_cent','slippage_cent','dividend_tax_cent']
SOURCES=[CONFIG,'scripts/plot_revised_lightgbm.py','scripts/plot_development.py','scripts/render_event_png.cjs',
         'scripts/build_lightgbm_labels.py','scripts/development_panel.py','scripts/fetch_lightgbm_actions.py','scripts/run_tdx_intake.py','scripts/fetch_tdx_intake.py']


def table(run,m,key,private=False,**kwargs):
    name='private_files' if private else 'public_files';path=ROOT/('private_runs' if private else 'evidence')/run/key
    return pd.read_csv(checked(path,m[name][key]),**kwargs)


def week_diagnostics(tr,tm,labels,src,accounts):
    daily=[];ranked=[]; grouped=accounts.groupby(['year','model','signal_date'])
    for y in YEARS:
        blind=table(tr,tm,f'orders-input-{y}.csv.gz',True,float_precision='round_trip');end=f'{y}-12-31'; truth=labels[labels.date.isin(blind.date)]
        for d,names in blind.groupby('date'):
            file=f'pcf-{d}.json'; basket=json.loads(checked(RAW/file,src[file]['sha256']).read_bytes())['data']
            if basket['secondDate']!=d: raise ValueError('basket date mismatch')
            members={stock['stockCode'] for stock in basket['stockResponseList']};can=names[names.symbol.str[2:].isin(members)]
            outcomes=truth[truth.date.eq(d)].set_index('symbol'); revealed=outcomes.gross.where(outcomes.exit.le(end))
            for head in V['selection_heads']:
                x=can.sort_values([head,'symbol'],ascending=[False,True])[['symbol',head]].rename(columns={head:'score'}).copy();x['rank']=np.arange(1,len(x)+1)
                for policy in V['policies']:
                    dd=grouped.get_group((y,head+'_'+policy,d));expect=dd.symbol.map(x.set_index('symbol')['rank'])
                    if not dd.eligible_count.eq(len(x)).all() or not dd['rank'].fillna(0).eq(expect.fillna(0)).all(): raise ValueError('decision rank mismatch')
                x['actual']=x.symbol.map(revealed); scored=x.dropna(subset=['actual']); top=x[x['rank']<=10]
                ic=scored.score.rank().corr(scored.actual.rank()) if len(scored)>=10 and scored.score.nunique()>1 and scored.actual.nunique()>1 else np.nan
                daily.append(dict(year=y,date=d,head=head,issued=len(x),scored=len(scored),top_scored=top.actual.count(),rank_ic=ic,
                                  top_minus_pool_pp=100*(top.actual.mean()-x.actual.mean())))
                ranked.append(x.assign(date=d,year=y,head=head))
    wd=pd.DataFrame(daily);ws=wd.groupby(['year','head']).agg(days=('date','size'),scored_days=('top_minus_pool_pp','count'),
        rank_ic=('rank_ic','mean'),top_minus_pool_pp=('top_minus_pool_pp','mean'),issued=('issued','sum'),scored=('scored','sum'),top_scored=('top_scored','sum')).reset_index()
    return wd,ws,pd.concat(ranked,ignore_index=True)


def contributions(annual,orders,pos,equity):
    keys=['year','model','symbol'];tr=orders[orders.filled.gt(0)].copy();tr['traded_cash']=np.where(tr.side.eq('sell'),tr.gross_cent,-tr.gross_cent)-tr[FEES].sum(axis=1)
    last=annual.set_index(['year','model']).end;held=pos.merge(last.rename('last_date'),on=['year','model'],validate='many_to_one');held=held[held.date.eq(held.last_date)]
    ret=pd.concat([tr.groupby(keys).traded_cash.sum(),held.groupby(keys).market_cent.sum(),equity[equity.event.eq('ex')].groupby(keys).due_cent.sum()],axis=1).fillna(0).astype('int64')
    ret['pnl_cent']=ret.sum(axis=1);ret=ret.reset_index().sort_values(['year','model','pnl_cent','symbol'],ascending=[True,True,False,True]); rows=[]
    for r in annual.itertuples():
        g=ret[ret.year.eq(r.year)&ret.model.eq(r.model)].pnl_cent;total=int(g.sum());win=int(g.iloc[0]);top3=int(g.iloc[:3].sum())
        if total!=round(r.final_yuan*100)-AC['initial_cent']: raise ValueError('attribution does not sum to verified account')
        rows.append(dict(year=r.year,model=r.model,traded_names=len(g),positive=int((g>0).sum()),negative=int((g<0).sum()),net_yuan=total/100,
                         largest_yuan=win/100,top_three_yuan=top3/100,remainder_yuan=(total-top3)/100))
    return ret,pd.DataFrame(rows)


def footer(f,path,rid,note):
    f.line(42,f.h-64,1198,f.h-64);f.text(43,f.h-40,note,15,MUTED)
    f.text(43,f.h-16,rid+'  |  2022、2023、2024 年分别验证；仅开发期。',13,MUTED);path.write_text('\n'.join([*f.svg,'</g>','</svg>'])+'\n')


def paths(days,a,out,rid):
    f=Fig('实验 10   /   账户与回撤','同样十万元，新旧策略走出了怎样的曲线？','三年分别从十万元开始。上排是每天收盘的账户总额；下排是离此前最高点有多远。',792)
    colors={'旧版':BLUE,'新版':TEAL,'沪深 300 全收益':RUST}
    for i,(label,c) in enumerate(colors.items()): f.key(55+202*i,167,label,c)
    series={}
    for y in YEARS:
        pick=lambda n: days[(days.year==y)&(days.model==n)].sort_values('date');new=pick(PRIMARY);old=pick(BASE);ix=new.h00300.to_numpy()
        series[y]={'旧版':old.nav_cent.to_numpy()/1e6,'新版':new.nav_cent.to_numpy()/1e6,'沪深 300 全收益':10*ix/ix[0]}
    navs=[v for ser in series.values() for v in ser.values()];maxnav=2*math.ceil(max(max(v) for v in navs)/2);minnav=2*math.floor(min(min(v) for v in navs)/2)
    dd=lambda v:100*(v/np.maximum.accumulate(v)-1);mindd=10*math.floor(min(min(dd(v)) for v in navs)/10)
    f.text(48,207,'账户总额（万元）',18,INK,True);f.text(48,475,'从最高点跌幅（%）',18,INK,True)
    for i,y in enumerate(YEARS):
        x=87+i*391;w=329;f.text(x+w/2,238,str(y),21,INK,True,'middle')
        for low,high,step,top,h,base,isd in [(minnav,maxnav,2,253,155,10,False),(mindd,0,10,492,139,0,True)]:
            yp=lambda v:top+h*(high-v)/(high-low)
            for t in range(low,high+1,step):
                f.line(x,yp(t),x+w,yp(t),GRAY if t==base else LINE);f.text(x-7,yp(t)+4,t,12,MUTED,anchor='end')
            for s,pos in [('1 月',0),('年中',.5),('12 月',1)]: f.text(x+w*pos,top+h+20,s,12,MUTED,anchor='middle')
            for name in ['沪深 300 全收益','旧版','新版']:
                v=series[y][name];v=dd(v) if isd else v
                f.poly([(x+w*j/(len(v)-1),yp(val)) for j,val in enumerate(v)],colors[name],2.6 if name=='新版' else 1.7,'5,3' if name=='沪深 300 全收益' else '')
        r=a[(a.year==y)&a.model.eq(PRIMARY)].iloc[0];f.text(x+w/2,692,f'新版 {r.return_pct:+.2f}%  ·  最大回撤 {r.max_dd_pct:.2f}%',16,INK,True,'middle')
    footer(f,out/'account-paths.svg',rid,'账户计入股息、实际模拟的手续费、税和滑点；基准是含股息指数的对照值，不是一笔实盘 ETF 交易。')


def ablation(a,out,rid):
    f=Fig('实验 11   /   交易消融','把选股方法和换仓规则拆开看','每年六个独立账户；每格上行是扣费收益，下行是当年费用和滑点总额。金额均为人民币。',736)
    f.text(48,196,'打分方法',18,INK,True);f.text(276,196,'换仓方式',18,INK,True)
    for i,y in enumerate(YEARS):f.text(625+236*i,196,y,20,INK,True,'middle')
    for j,(head,pol) in enumerate((h,p) for h in V['selection_heads'] for p in V['policies']):
        model=head+'_'+pol;ypos=236+65*j;special=model==PRIMARY
        if special:f.rect(43,ypos-21,1154,60,'#e4f2ef')
        f.text(49,ypos+13,NAMES[head],18,INK,special);f.text(276,ypos+13,POLICIES[pol],17,INK,special)
        for i,y in enumerate(YEARS):
            r=a[a.year.eq(y)&a.model.eq(model)].iloc[0];x=625+236*i;f.text(x,ypos+2,f'{r.return_pct:+.2f}%',21,TEAL if r.return_pct>=0 else RUST,True,'middle')
            f.text(x,ypos+24,f'费用 {r.frictions_yuan:,.0f} 元',14,MUTED,anchor='middle')
        if j%2==1:f.line(43,ypos+43,1197,ypos+43)
    footer(f,out/'policy-ablation.svg',rid,'着色行为看新结果前指定的主方案；限制的是主动淘汰旧股，不是首次只买两只，也不取消失去资格时的退出。')


def ranks(allr,week,out,rid):
    f=Fig('实验 12   /   选股检验','排在前面的股票，后来真的更强吗？','左侧评每天全候选池的排序；右侧只看实际换仓日，在当天可选的范围内先选前十，再核对五日结果。',660)
    f.text(42,186,'每日预测与实际排名的相关度',21,INK,True);f.text(655,186,'换仓日前十相对可选池均值（百分点）',21,INK,True)
    f.line(629,210,629,498)
    for i,y in enumerate(YEARS):
        f.text(294+i*127,239,y,17,INK,True,'middle');f.text(880+i*123,239,y,17,INK,True,'middle')
    for j,head in enumerate(('legacy','raw_matched','gross','relative')):
        yp=292+j*61; bold=head=='relative';f.text(48,yp,NAMES[head],16,INK,bold);f.text(657,yp,NAMES[head],16,INK,bold)
        for i,y in enumerate(YEARS):
            v=allr.at[(y,head),'mean_rank_ic'];f.text(294+i*127,yp,f'{v:+.4f}',19,TEAL if v>0 else RUST,bold,'middle')
            if head!='raw_matched':
                v=week.at[(y,head),'top_minus_pool_pp'];s=f'{v:+.3f}';c=TEAL if v>0 else RUST
            else:s='不入账';c=MUTED
            f.text(880+i*123,yp,s,18,c,bold,'middle')
        f.line(45,yp+19,602,yp+19);f.line(655,yp+19,1193,yp+19)
    f.text(48,550,'正数表示预测顺序与现实方向一致，0 表示没有排名关系。',16,INK);f.text(655,550,'正数表示前十的含分红涨幅平均更高；不代表账户收益。',16,INK)
    footer(f,out/'stock-selection.svg',rid,'真值计入持有期分红送转，不扣交易费用；右侧只用同年内已揭晓的五日结果，不按事后可评分状态补选前十。')


def training(curves,gain,fits,coverage,out,rid):
    f=Fig('实验 13   /   训练留痕','九次训练：误差变化与模型使用的因子','三个年度分别训练；误差按各自第一轮折算为 100。下排显示不同因子组占各模型分裂收益的比例。',730)
    hs=['raw_matched','gross','relative'];cs=[GRAY,BLUE,TEAL]
    for i,(h,c) in enumerate(zip(hs,cs)):f.key(49+212*i,167,NAMES[h],c)
    curves=curves.sort_values('round').copy();curves['scaled']=100*curves.training_mse/curves.groupby(['year','model']).training_mse.transform('first')
    low=math.floor(curves.scaled.min()/2)*2;high=max(100,math.ceil(curves.scaled.max()/2)*2)
    if low==high:low-=2
    groups={key:g for key,g,_ in FACTORS};gain=gain.assign(group=gain.feature.map(groups));gdata=gain.groupby(['year','model','group']).gain.sum();frac=100*gdata/gdata.groupby(level=[0,1]).transform('sum')
    cats=[('trend','走势','#267a70'),('risk','波动','#5977a7'),('activity','活跃度','#bb8556'),('market','市场','#aaaab4')]
    for i,(g,label,c) in enumerate(cats):f.key(50+147*i,445,label,c)
    for i,y in enumerate(YEARS):
        x=90+390*i;w=327;f.text(x+w/2,212,y,18,INK,True,'middle');yp=lambda v:238+109*(high-v)/(high-low)
        for t in (low,(high+low)/2,high):f.line(x,yp(t),x+w,yp(t));f.text(x-6,yp(t)+4,f'{t:g}',12,MUTED,anchor='end')
        for h,c in zip(hs,cs):
            s=curves[curves.year.eq(y)&curves.model.eq(h)];f.poly([(x+w*(r['round']-1)/(len(s)-1),yp(r['scaled'])) for r in s.to_dict('records')],c,2)
        f.text(x,370,'第 1 轮',12,MUTED);f.text(x+w,370,'第 80 轮',12,MUTED,anchor='end');f.text(x+w/2,399,f'训练 {fits[fits.year.eq(y)].train.iloc[0]:,} 条 / 每个模型',15,INK,anchor='middle')
        for j,h in enumerate(hs):
            yp2=482+42*j;f.text(x-35,yp2+8,['未复权','含分红','名次'][j],14,INK);left=x+29
            for cat,_,c in cats:
                wid=(w-38)*frac[y,h,cat]/100;f.rect(left,yp2-4,wid,13,c);left+=wid
        ys=coverage[coverage.year.eq(y)];n=ys[ys.status.eq('ok')].rows.sum();f.text(x+w/2,620,f'当年已核实标签 {n:,} / {ys.rows.sum():,}',14,MUTED,anchor='middle')
    footer(f,out/'training.svg',rid,'训练误差不代表验证年收益；模型重要性是训练集内部统计，不是因果贡献。所有训练均在 CPU 完成。')


def pnl_chart(p,out,rid):
    f=Fig('实验 14   /   盈亏集中度','盈利来自一只股票，还是多只股票？','把实际买卖、股息、费用和年末市值按股票归集；三组金额相加，等于该年的账户净盈亏。仅主方案。',590)
    rows=p[p.model.eq(PRIMARY)];f.text(44,200,'年度',18,INK,True)
    for x,lab in [(264,'最大贡献一只'),(490,'第 2 和第 3 只'),(720,'其他全部股票'),(1030,'全年净盈亏')]:f.text(x,200,lab,18,INK,True,'middle')
    for i,r in enumerate(rows.itertuples()):
        yp=259+80*i;f.text(47,yp,r.year,23,INK,True)
        for x,v in [(264,r.largest_yuan),(490,r.top_three_yuan-r.largest_yuan),(720,r.remainder_yuan),(1030,r.net_yuan)]:f.text(x,yp,f'{v:+,.2f} 元',20,TEAL if v>=0 else RUST,x==1030,'middle')
        f.text(47,yp+25,f'{r.traded_names} 只成交',14,MUTED);f.line(44,yp+39,1196,yp+39)
    footer(f,out/'pnl-concentration.svg',rid,'金额是原交易路径上的盈亏贡献；剔除一只股票后资金如何再投是另一个实验，这里没有假设替代交易。')


def run(account,check,rid,png):
    with recorded(rid,SOURCES,'Post-reconciliation tables and charts; attribution and signal diagnostics, no additional trades') as (out,local,m,log):
        am,m['account_manifest']=sealed(account);cm,m['check_manifest']=sealed(check);m.update(account=account,check=check)
        if cm['account_manifest']!=m['account_manifest'] or am['primary']!=PRIMARY:raise ValueError('check/account mismatch')
        tr=am['training_run'];tm,m['training_manifest']=sealed(tr);lab=tm['labels'];lm,m['labels_manifest']=sealed(lab);dm,ds=sealed(V['data_parent'])
        if tm['label_manifest']!=m['labels_manifest'] or am['training_manifest']!=m['training_manifest'] or ds!=am['input_manifest']:raise ValueError('input lineage')
        a=table(account,am,'comparison.csv');days=table(account,am,'days.csv.gz',True);orders=table(account,am,'orders.csv.gz',True);pos=table(account,am,'positions.csv.gz',True);equity=table(account,am,'equities.csv.gz',True);dec=table(account,am,'decisions.csv.gz',True)
        ck=table(check,cm,'reconciliation.csv');
        if len(ck)!=18 or ck.max_nav_difference_cent.ne(0).any():raise ValueError('incomplete independent reconciliation')
        allr=table(tr,tm,'rank-by-year.csv').set_index(['year','model']);labels=table(lab,lm,'labels.csv.gz',True,usecols=['date','symbol','exit','gross'],dtype={'exit':str})
        inventory=json.loads(checked(ROOT/'evidence'/V['data_parent']/'sources.json',dm['public_files']['sources.json']).read_bytes())
        wd,ws,picks=week_diagnostics(tr,tm,labels,inventory,dec);save(wd,out/'rebalance-by-day.csv');save(ws,out/'rebalance-by-year.csv');save(picks,local/'rebalance-ordered-and-scored.csv.gz')
        byname,profit=contributions(a,orders,pos,equity);save(byname,local/'pnl-by-stock.csv.gz');save(profit,out/'pnl-concentration.csv');pnl_chart(profit,out,rid)
        pm,m['price_manifest']=sealed(V['model_parent']);key='price-by-year.csv';price=pd.read_csv(checked(ROOT/'evidence'/V['model_parent']/key,pm['public_sha256'][key]));price=price[price.model.eq('lightgbm')].set_index('year')
        main=a[a.model.eq(PRIMARY)].set_index('year').copy();old=a[a.model.eq(BASE)].set_index('year');main['old_return_pct']=old.return_pct;main['net_improvement_pp']=main.return_pct-old.return_pct
        main['old_max_dd_pct']=old.max_dd_pct;main['old_fees_yuan']=old.frictions_yuan;main['dd_minus_benchmark_pp']=main.max_dd_pct-main.benchmark_max_dd_pct
        main['rank_ic']=allr.xs('relative',level='model').mean_rank_ic;main['price_ratio']=price.norm_ratio_vs_unchanged
        save(main.reset_index(),out/'primary-by-year.csv'); npos=int(main.rank_ic.gt(0).sum());dd=main.dd_minus_benchmark_pp.median();px=main.price_ratio.median()
        save(pd.DataFrame([('rank_positive_years','>=2',npos,npos>=2),('median_normalised_price_error_ratio','<=1',px,px<=1),('median_dd_minus_benchmark_pp','<=0',dd,dd<=0)],columns=['gate','threshold','value','pass']),out/'promotion-gates.csv')
        paired=[];ai=a.set_index(['year','model'])
        for y in YEARS:
            for l,r in [('legacy_original','legacy_limited'),('gross_original','gross_limited'),('relative_original',PRIMARY),('legacy_original','relative_original'),('gross_original','relative_original'),('gross_limited',PRIMARY),(BASE,PRIMARY)]:
                left,right=ai.loc[y,l],ai.loc[y,r];paired.append(dict(year=y,from_model=l,to_model=r,net_change_pp=right.return_pct-left.return_pct,
                    fees_saved_yuan=left.frictions_yuan-right.frictions_yuan,drawdown_change_pp=right.max_dd_pct-left.max_dd_pct))
        save(pd.DataFrame(paired),out/'paired-changes.csv');paths(days,a,out,rid);ablation(a,out,rid);ranks(allr,ws.set_index(['year','head']),out,rid)
        training(table(tr,tm,'train-curves.csv'),table(tr,tm,'feature-gain.csv'),table(tr,tm,'fits.csv'),table(lab,lm,'coverage.csv'),out,rid)
        if png:
            for p in sorted(out.glob('*.svg')):subprocess.run(['node',str(ROOT/'scripts/render_event_png.cjs'),str(p),str(p.with_suffix('.png'))],check=True)
        log('All six policy/head combinations retained. Annual P&L adds exactly to the ledger for all 18 accounts. Five report-ready figures.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--account',required=True);p.add_argument('--check',required=True);p.add_argument('--run-id',required=True);p.add_argument('--png',action='store_true');args=p.parse_args();run(args.account,args.check,args.run_id,args.png)
