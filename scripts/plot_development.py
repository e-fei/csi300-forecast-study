"""Report figures from frozen aggregates; the optional single-stock chart stays private."""
import argparse
import csv
import math
import re
import subprocess
import sys
from html import escape
from pathlib import Path

from fetch_tdx_intake import ROOT, sha
from run_tdx_intake import now, write_json


INK='#183944'; MUTED='#52676e'; LINE='#d9e1e2'; TEAL='#07776b'; BLUE='#536da2'; GRAY='#697980'; RUST='#a6502e'
YEARS=('2022','2023','2024'); GROUPS={'trend':'走势','risk':'波动与振幅','activity':'成交活跃度','market':'大盘环境'}


def read(folder,name):
    with (folder/(name+'.csv')).open(encoding='utf8',newline='') as f: return list(csv.DictReader(f))


class Fig:
    def __init__(self,tag,title,subtitle,h=655):
        self.h=h; self.svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="%d" viewBox="0 0 1240 %d" role="img" aria-labelledby="t d">'%(h,h),
            f'<title id="t">{escape(title)}</title><desc id="d">{escape(subtitle)}</desc>', '<rect width="1240" height="100%" fill="white"/>',
            '<g font-family="Hiragino Sans GB, PingFang SC, Noto Sans CJK SC, Arial, sans-serif">']
        self.text(42,34,tag,14,TEAL,True); self.text(41,80,title,32,INK,True); self.text(43,113,subtitle,17,MUTED); self.line(42,135,1198,135,INK,1.6)
    def text(self,x,y,s,size=15,col=INK,bold=False,anchor='start'):
        self.svg.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{col}">{escape(str(s))}</text>')
    def line(self,x1,y1,x2,y2,col=LINE,w=1,dash=''):
        self.svg.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{col}" stroke-width="{w}" stroke-dasharray="{dash or 'none'}"/>')
    def rect(self,x,y,w,h,c): self.svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{c}"/>')
    def dots(self,x,y,c,r=3.3): self.svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}"/>')
    def poly(self,coords,c,w=2,dash=''):
        points=' '.join(f'{x:.2f},{y:.2f}' for x,y in coords)
        self.svg.append(f'<polyline points="{points}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" stroke-dasharray="{dash or 'none'}"/>')
    def key(self,x,y,label,c): self.rect(x,y-10,13,8,c); self.text(x+20,y,label,15)
    def end(self,path,rid,note):
        self.line(42,self.h-69,1198,self.h-69); self.text(43,self.h-44,note,15,MUTED)
        self.text(43,self.h-17,rid+'  |  历史开发验证  |  通达信未复权日线；报价指标不含股息、交易费与滑点。',13,MUTED)
        path.write_text('\n'.join([*self.svg,'</g>','</svg>'])+'\n',encoding='utf8')


def performance(src,out):
    p={(r['year'],r['model']):float(r['mae_yuan']) for r in read(src,'price-by-year')}; rows=read(src,'rank-by-year')
    r={(v['year'],v['model']):float(v['mean_rank_ic']) for v in rows}
    f=Fig('图 01   /   预测与选股','股价预测和选股排名，要分开评分','同一天、同一批合格股票；每年重新训练一次，考试年份不参与当次拟合。')
    f.text(42,176,'五日收盘价：平均差了多少元？',23,INK,True); f.text(664,176,'选股：能否把强股排在前面？',23,INK,True)
    f.key(43,209,'价格不变',GRAY); f.key(179,209,'岭回归',BLUE); f.key(294,209,'LightGBM',TEAL)
    f.key(665,209,'20 日动量',GRAY); f.key(806,209,'岭回归',BLUE); f.key(925,209,'LightGBM',TEAL)
    xs=lambda v:122+400*v/2.5; xr=lambda v:743+(v+.04)*420/.05
    for v in [0,.5,1,1.5,2,2.5]:
        x=xs(v); f.line(x,244,x,534); f.text(x,555,f'{v:g}',13,MUTED,anchor='middle')
    for v in [-.04,-.03,-.02,-.01,0,.01]:
        x=xr(v); f.line(x,244,x,534,INK if v==0 else LINE,1.4 if v==0 else 1); f.text(x,555,f'{v:.2f}',13,MUTED,anchor='middle')
    for k,year in enumerate(YEARS):
        y=258+100*k; f.text(44,y+30,year,19,INK,True); f.text(665,y+30,year,19,INK,True)
        for j,(pm,rm,col) in enumerate([('unchanged','momentum20',GRAY),('ridge','ridge',BLUE),('lightgbm','lightgbm',TEAL)]):
            yy=y+25*j; val=p[year,pm]; f.rect(xs(0),yy,xs(val)-xs(0),10,col); f.text(xs(val)+6,yy+10,f'{val:.3f}',14,col,True)
            val=r[year,rm]; f.rect(min(xr(0),xr(val)),yy,max(.5,abs(xr(val)-xr(0))),10,col)
            f.text(xr(val)+(6 if val>=0 else -6),yy+10,f'{val:+.4f}',14,col,True,'start' if val>=0 else 'end')
    f.text(307,579,'平均绝对误差（元）・越小越好',14,MUTED,anchor='middle'); f.text(938,579,'每日排名相关的年度均值・越大越好',14,MUTED,anchor='middle')
    f.end(out/'performance.svg',src.name,'左图按有五日收盘报价的股票样本计算；右图先逐日比较预测和实际名次，再求年度均值。零表示没有同向排序关系。')


def ablations(src,out):
    data={(r['year'],r['removed']):r for r in read(src,'ablations')};
    f=Fig('图 02   /   配对消融','去掉一组指标，预测会更好还是更差？','同一个 LightGBM、同一批训练和考试样本、相同树参数；每格 = 去掉该组后的结果 − 完整模型。',625)
    f.text(42,179,'价格：归一化误差的变化',23,INK,True); f.text(660,179,'选股：排名相关的变化',23,INK,True)
    f.text(43,208,'单位：百分点；负数表示误差降低。',16,MUTED); f.text(661,208,'单位：相关系数；正数表示排序改善。',16,MUTED)
    for side,field in enumerate(['norm_mae_delta_pp','rank_ic_delta']):
        left=(42,660)[side]; scale=max(abs(float(v[field])) for v in data.values()) or 1
        for i,y in enumerate(YEARS): f.text(left+177+140*i,256,y,17,INK,True,'middle')
        for j,(g,name) in enumerate(GROUPS.items()):
            top=273+60*j; f.text(left,top+31,name,17,INK,True)
            for i,y in enumerate(YEARS):
                x=left+111+140*i; val=float(data[y,g][field]); good=(val<0 if not side else val>0)
                rgb=(41,149,124) if good else (200,118,76); a=0 if val==0 else .11+.39*(abs(val)/scale)**.7
                bg='#'+''.join(f'{round(246*(1-a)+c*a):02x}' for c in rgb)
                f.rect(x,top,132,48,bg); f.text(x+66,top+31,f'{val:+.4f}' if val else '0.0000',19,INK,True,'middle')
    f.key(44,538,'绿色：拿掉后更好',TEAL); f.key(252,538,'橙色：拿掉后更差',RUST)
    f.end(out/'ablations.svg',src.name,'分左右两栏各自着色，精确比较请读数字。预测误差先除以信号日股价，再对股票样本取均值。')


def charts_panel(f,left,top,w,h,series,lo,hi,yticks,xticks,count,fmt):
    xx=lambda i:left+w*i/max(1,count-1); yy=lambda v:top+h*(hi-v)/(hi-lo)
    for v in yticks:
        f.line(left,yy(v),left+w,yy(v),MUTED if v==0 else LINE); f.text(left-10,yy(v)+4,fmt(v),13,MUTED,anchor='end')
    for i,name in xticks: f.text(xx(i),top+h+23,name,14,MUTED,anchor='middle')
    for values,color,style in series:
        pts=[]
        for i,v in enumerate(values):
            if v is None:
                if pts: f.poly(pts,color,2.3,style); pts=[]
            else: pts.append((xx(i),yy(v)))
        if pts: f.poly(pts,color,2.3,style)
        if count<=5:
            for i,v in enumerate(values):
                if v is not None: f.dots(xx(i),yy(v),color,4)


def diagnostics(src,check,out):
    yrs=list(zip(YEARS,(GRAY,BLUE,TEAL))); qs=read(src,'rank-quintiles'); curves=read(src,'train-curves'); gains=read(check,'split-gain')
    f=Fig('图 03   /   模型观察','从训练误差到真实排序','左边看模型在学习资料上拟合得怎样；右边看它划出的五档股票在考试年份实际怎样。',643)
    f.text(42,176,'训练：80 轮后的均方误差',22,INK,True); f.text(658,176,'验证：五档股票的实际报价变化',22,INK,True)
    f.text(43,207,'仅完整选股模型，第 1 轮记为 100。',15,MUTED); f.text(659,207,'每天先按预测排序分档，再平均各日五天涨跌（%）。',15,MUTED)
    for i,(yr,col) in enumerate(yrs): f.key(51+i*133,243,yr,col); f.key(665+i*133,243,yr,col)
    a=[]; b=[]
    for yr,col in yrs:
        vals=[float(r['train_mse']) for r in curves if (r['year'],r['head'],r['model'])==(yr,'rank','lightgbm')]; a.append(([100*v/vals[0] for v in vals],col,''))
        vals=[float(r['mean_daily_move_pct']) for r in qs if (r['year'],r['model'])==(yr,'lightgbm')]; b.append((vals,col,''))
    charts_panel(f,91,269,439,195,a,85,101,[85,90,95,100],[(0,'1'),(19,'20'),(39,'40'),(59,'60'),(79,'80 轮')],80,lambda v:f'{v:g}')
    allv=[v for series,_,_ in b for v in series]; low=math.floor(min(allv)*5)/5; high=math.ceil(max(allv)*5)/5
    charts_panel(f,709,269,442,195,b,low,high,[i/5 for i in range(round(low*5),round(high*5)+1)],list(enumerate(['1 最强','2','3','4','5 最弱'])),5,lambda v:f'{v:.1f}')
    f.text(43,531,'大盘变量在完整选股树中的训练分裂增益占比',17,INK,True)
    for i,(yr,col) in enumerate(yrs):
        gain=next(float(r['training_split_gain_pct']) for r in gains if (r['year'],r['head'],r['group'])==(yr,'rank','market'))
        f.text(515+220*i,532,f'{yr}：{gain:.1f}%',18,col,True)
    f.end(out/'diagnostics.svg',src.name,'训练增益占比表示树在训练资料上如何分配分裂，不代表赚到的比例。右图为重叠五日观察，不能复利成账户收益。')


def data_figure(src,out):
    cov=read(src,'signal-coverage'); monthly=read(src,'monthly-coverage'); folds=read(src,'folds')
    f=Fig('图 04   /   输入与训练窗口','哪些股票和日期真正进了模型？','前一月最后一份完整成分快照定池；当日主板成员还须连续 21 个开市日有有效个股报价。',599)
    f.text(42,179,'每年可发信号的股票日 / 研究池股票日',21,INK,True)
    for i,r in enumerate(cov):
        y=213+38*i; n=int(r['eligible']); total=int(r['member_days']); f.text(42,y+11,r['year'],15,INK,True)
        f.rect(108,y,210,10,'#e1e5e7'); f.rect(108,y,210*n/total,10,TEAL)
        f.text(335,y+11,f'{n:,} / {total:,}  ({100*n/total:.1f}%)',15)
    f.text(660,179,'每次考试，模型先学了多少例？',21,INK,True); f.text(660,220,'验证年',15,MUTED); f.text(803,220,'价格模型',15,MUTED); f.text(998,220,'排名模型',15,MUTED)
    for i,yr in enumerate(YEARS):
        y=263+i*55; f.line(660,y-27,1170,y-27); f.text(660,y,yr,19,INK,True)
        for j,head in enumerate(['price','rank']):
            row=next(r for r in folds if (r['year'],r['head'])==(yr,head)); f.text(803+195*j,y,f"{int(row['train']):,}",18,TEAL,True)
    counts=[int(r['stock_count']) for r in monthly]; f.text(660,427,f'{len(counts)} 个月度名单；每月 {min(counts)} 至 {max(counts)} 只主板股票。',17,INK,True)
    f.text(660,460,'训练样本的未来答案均在考试年开始前已经揭晓。',16,MUTED)
    f.end(out/'coverage.svg',src.name,'一个“股票日”指一只股票在一个开市日的一次机会；没有当日行情或回看历史不足的机会单列，年份间不重复。')


def showcase(src,private,dest):
    rows=read(private,'showcase'); scored=[r for r in rows if r['price_status']=='scored']; ex=scored[0];
    dates=[r['price_date'] for r in rows if r['price_date'] and r['price_date'].startswith('2024')];
    subset=[r for r in rows if r['price_date'] and r['price_date'].startswith('2024')]; n=len(dates)
    series=[]
    for key,c,style in [('future_close',INK,''),('unchanged__price_yuan',RUST,'5 3'),('lightgbm__price_yuan',TEAL,'')]:
        series.append(([float(r[key]) if r[key] else None for r in subset],c,style))
    vals=[v for s,_,_ in series for v in s if v is not None]; lo=math.floor(min(vals)/2)*2; hi=math.ceil(max(vals)/2)*2
    f=Fig('图 05   /   个股案例・课程材料','招商银行：模型报出的价格，五个交易日后兑现了吗？','2024 年全部可对照目标日；横轴按目标日对齐，同一位置的预测来自五个交易日前的收盘后。',724)
    f.key(86,176,'实际收盘（元）',INK); f.key(298,176,'价格不变对照',RUST); f.key(510,176,'LightGBM 预测',TEAL)
    ticks=[(0,dates[0][5:])]+[(i,d[5:7]+' 月') for i,d in enumerate(dates) if i>0 and d[5:7] in ('03','05','07','09','11') and dates[i-1][:7]!=d[:7]]+[(n-1,dates[-1][5:])]
    charts_panel(f,85,207,1065,188,series,lo,hi,list(range(lo,hi+1,2)),ticks,n,lambda x:str(int(x)))
    f.text(84,467,'预测 − 实际（元）',16,TEAL,True); err=[(v-w if v is not None and w is not None else None) for v,w in zip(series[2][0],series[0][0])]; bound=max(1,math.ceil(max(abs(v) for v in err if v is not None)))
    charts_panel(f,85,488,1065,86,[(err,TEAL,'')],-bound,bound,[-bound,0,bound],ticks,n,lambda v:f'{v:g}')
    f.text(84,637,f"首个样本：{ex['date']} 收盘 {float(ex['close']):.2f} 元 → 模型报 {float(ex['lightgbm__price_yuan']):.2f} 元；{ex['price_date']} 实收 {float(ex['future_close']):.2f} 元。",18,INK,True)
    f.end(dest/'showcase.svg',src.name,'预先选定股票，展示整年而非最准确的一段；误差为负表示预测偏低。个股报价及本图仅保存在本地课程材料中。')


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('parent'); ap.add_argument('--check-id',required=True); ap.add_argument('--run-id',required=True)
    ap.add_argument('--public-only',action='store_true'); ap.add_argument('--png',action='store_true'); a=ap.parse_args()
    if not all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',v) for v in [a.parent,a.run_id,a.check_id]): ap.error('invalid run id')
    src=ROOT/'evidence'/a.parent; out=src.with_name(a.run_id); check=src.with_name(a.check_id); local=ROOT/'private_runs'/a.run_id
    if out.exists() or (not a.public_only and local.exists()): ap.error('new figure run id required')
    out.mkdir(); priv=[]
    m=dict(run_id=a.run_id,parent=a.parent,start=now(),device='CPU',source_sha256=sha(Path(__file__)),parent_manifest_sha256=sha(src/'manifest.json'),
           check_sha256=sha(check/'verification.json'),command='python scripts/plot_development.py '+' '.join(sys.argv[1:]))
    try:
        performance(src,out); ablations(src,out); diagnostics(src,check,out); data_figure(src,out)
        if not a.public_only:
            local.mkdir(); showcase(src,local.with_name(a.parent),local); priv=list(local.glob('*.svg'))
        if a.png:
            for p in [*sorted(out.glob('*.svg')),*priv]:
                subprocess.run(['node',str(ROOT/'scripts/render_event_png.cjs'),str(p),str(p.with_suffix('.png'))],check=True)
        m.update(status='success',exit=0)
    except Exception as e: m.update(status='failed',exit=1,error=repr(e)); raise
    finally:
        m['end']=now(); m['outputs']={p.name:sha(p) for p in sorted(out.iterdir())}; m['private_outputs']={} if a.public_only else {p.name:sha(p) for p in sorted(local.iterdir())} if local.exists() else {}; write_json(out/'manifest.json',m)


if __name__=='__main__': main()
