"""Generate the paper's figures from frozen account and prediction files (no fitting)."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT/'evidence'
PR = ROOT/'private_runs'
FINAL = 'master-cutoff-20261129-a'
BLUE, RED, TEAL, PURPLE, GOLD, DARK = '#28649A','#B65132','#187B71','#82649B','#A27713','#232B32'
COLORS = [BLUE, RED, TEAL, PURPLE, GOLD, DARK]
TAG = ['LGB rank','MASTER','50:50 blend','LGB price','Momentum','CSI 300 TR']
MODELS = ['repaired','master','fusion','price_head','momentum20']
STYLES = ['-','--','-.',':','-','--']


def design():
    family = 'DejaVu Sans'
    plt.rcParams.update({'font.family':family,'font.size':8.4,'axes.labelsize':8.5,'axes.unicode_minus':False,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
                         'axes.edgecolor':'#737B80','xtick.color':DARK,'ytick.color':DARK,
                         'xtick.major.size':2.5,'ytick.major.size':2.5,'text.color':DARK,
                         'legend.frameon':False,'figure.facecolor':'white','savefig.facecolor':'white'})


def save(fig, dest):
    fig.savefig(dest, dpi=420, bbox_inches='tight',pad_inches=.06)
    plt.close(fig)


def architecture(dest):
    fig, ax=plt.subplots(figsize=(7.05,3.12))
    fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
    ax.set(xlim=(0,100),ylim=(0,47));ax.axis('off')
    def box(x,y,w,h,title,sub='',color=BLUE):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.12,rounding_size=.7',lw=.9,
                                   ec=color,fc='white',zorder=2))
        ax.text(x+w/2,y+h*(.66 if sub else .5),title,ha='center',va='center',fontsize=7.45,zorder=3)
        if sub: ax.text(x+w/2,y+h*.27,sub,ha='center',va='center',fontsize=6.75,color='#515D65',zorder=3)
    def arrow(x1,y1,x2,y2,col=DARK):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=8,lw=.8,color=col,shrinkA=1,shrinkB=1))
    def tree(x,y):
        for dx,dy in [(-1.6,-1.3),(1.6,-1.3)]:
            ax.plot([x,x+dx],[y,y+dy],color=BLUE,lw=.9)
        ax.plot([x-1.6,x-2.4],[y-1.3,y-2.6],color=BLUE,lw=.9)
        ax.plot([x-1.6,x-.8],[y-1.3,y-2.6],color=BLUE,lw=.9)
        ax.scatter([x,x-1.6,x+1.6,x-2.4,x-.8],[y,y-1.3,y-1.3,y-2.6,y-2.6],s=7,color=BLUE)
    ax.text(0,45,'(a)  LightGBM  |  Gradient-boosted regression trees',weight='bold',fontsize=10)
    box(.4,32,16,8,'Daily factors','20 features');arrow(16.5,36,20.2,36)
    box(20.4,32,17,8,'Histogram splits','leaf-wise growth');arrow(37.4,36,41.7,36)
    for x in [47,55,69]: tree(x,38.2)
    ax.text(62,36.3,'⋯',ha='center',fontsize=12)
    ax.text(57.4,32.2,'80 additive trees',ha='center',fontsize=7.7)
    arrow(73,36,78,36);box(78.5,32,21,8,'Single target','return or rank')
    ax.axhline(27.6,lw=.55,color='#BEC6CA')
    ax.text(0,24.7,'(b)  MASTER  |  Market-guided temporal and cross-stock attention',weight='bold',fontsize=10)
    box(.4,15.4,17,6.3,'Market inputs (4)',color=TEAL)
    box(.4,4.7,17,6.3,'Stock inputs (8 × 16)',color=TEAL)
    box(21,15.4,16,6.3,'Feature gate','softmax, β = 5',TEAL)
    arrow(17.4,18.5,21,18.5);arrow(28.8,15.4,28.8,11)
    box(21,4.7,16,6.3,'Gated projection','width 256 + position',TEAL);arrow(17.4,7.8,21,7.8)
    for x,ttl,sub,w in [(41,'Temporal attention','4 heads per stock',15),(60,'Stock attention','2 heads across stocks',16),(80,'Time pooling','linear output',19)]:
        box(x,4.7,w,6.3,ttl,sub,TEAL)
    for a,b in [(37,41),(56,60),(76,80)]:arrow(a,7.8,b,7.8)
    ax.text(40,17.4,'Separate models are fitted to price and ranking targets.',fontsize=7.8)
    ax.text(40,13.9,'At inference, rankings are computed within each day.',fontsize=7.8)
    save(fig,dest)


def checked_csv(run, file, manifest='manifest.json'):
    stamp=json.loads((EV/run/manifest).read_bytes());p=PR/run/file
    if hashlib.sha256(p.read_bytes()).hexdigest()!=stamp['private_files'][file]:raise ValueError('input digest: '+file)
    return pd.read_csv(p,float_precision='round_trip')


def prices(dest, audit):
    issued=checked_csv(FINAL,'issued.csv.gz','result.json')
    quotes=checked_csv('formal-open-20261129-b','quote-projection.csv.gz')
    good=quotes.loc[~quotes.halt & quotes.tdx_close.gt(0)&quotes.tdx_close.eq(quotes.rq_close),['date','symbol','rq_close']]
    scored=issued.loc[issued.target_date_in_period.notna()].merge(good.rename(columns={'date':'target_date_in_period'}),on=['target_date_in_period','symbol'],validate='one_to_one')
    assert len(scored)==60635
    scored['actual']=scored.rq_close/100
    orig=checked_csv(FINAL,'five-day-price.csv','result.json').query("subset=='all'").set_index('model')
    actual=scored.actual
    rows=[]
    for model in ('unchanged','ridge','lightgbm','master','fusion'):
        err=(scored[model+'_yuan']-actual).abs()
        assert abs(err.mean()-orig.loc[model,'mae_yuan'])<1e-12
        diff=(scored['unchanged_yuan']-actual).abs()-err
        groups=diff.groupby(scored.date,sort=True).agg(['sum','count'])
        n=len(groups);starts=np.random.default_rng(20261129).integers(n,size=(2000,int(np.ceil(n/10))))
        idx=((starts[:,:,None]+np.arange(10))%n).reshape(2000,-1)[:,:n]
        intervals=groups['sum'].to_numpy()[idx].sum(axis=1)/groups['count'].to_numpy()[idx].sum(axis=1)
        lo,hi=np.quantile(intervals,[.025,.975])
        rows.append(dict(model=model,stock_days=len(scored),signal_dates=n,mae=err.mean(),improvement=diff.mean(),low=lo,high=hi))
    stat=pd.DataFrame(rows);stat.to_csv(audit,index=False,float_format='%.12g')
    fig,(a,b)=plt.subplots(1,2,figsize=(7.0,2.0),gridspec_kw={'width_ratios':[1.62,1]})
    fig.subplots_adjust(left=.075,right=.98,top=.85,bottom=.24,wspace=.46)
    path=scored.loc[scored.symbol.eq('sh600036')].sort_values('target_date_in_period')
    x=pd.to_datetime(path.target_date_in_period)
    a.plot(x,path.actual,color=DARK,lw=1,label='Observed')
    a.plot(x,path.lightgbm_yuan,color=BLUE,lw=.85,label='LightGBM forecast',alpha=.95)
    a.set_title('(a)  China Merchants Bank (600036)',loc='left',fontsize=9.2)
    a.set_ylabel('Close (CNY)');a.legend(loc='lower left',ncol=1,fontsize=7.4,handlelength=1.5,columnspacing=.8)
    date_ticks(a,x);a.grid(axis='y',alpha=.18)
    b.set_title('(b)  Full-universe MAE gain',loc='left',fontsize=9.2)
    b.axvline(0,lw=.7,ls='--',color='#878C90')
    for j,(name,label) in enumerate([('ridge','Ridge'),('lightgbm','LightGBM'),('master','MASTER'),('fusion','50:50 blend')]):
        r=stat.set_index('model').loc[name];b.errorbar(r.improvement,j,xerr=[[r.improvement-r.low],[r.high-r.improvement]],fmt='o',ms=3.6,color=BLUE,elinewidth=1,capsize=2)
    b.set(yticks=range(4),yticklabels=['Ridge','LightGBM','MASTER','50:50 blend'],ylim=(3.65,-.65))
    b.set_xlabel('MAE gain over no change (CNY)');b.tick_params(axis='both',labelsize=7.5)
    save(fig,dest)


def date_ticks(ax, series):
    dates=pd.to_datetime([series.iloc[0], '2026-02-02','2026-06-01',series.iloc[-1]])
    ax.set_xticks(dates, [d.strftime('%Y-%m') for d in dates],fontsize=7.5);ax.margins(x=.008)


def accounts(dest):
    days=pd.concat([checked_csv('formal-ledger-20261129-a','days.csv.gz'),checked_csv(FINAL,'days.csv.gz','result.json')])
    fig,(a,b)=plt.subplots(2,1,figsize=(7,2.85),sharex=True,gridspec_kw={'height_ratios':[1.22,1]})
    fig.subplots_adjust(left=.095,right=.98,top=.83,bottom=.15,hspace=.28)
    for i,key in enumerate(MODELS+['benchmark']):
        g=days.loc[days.model.eq('repaired' if key=='benchmark' else key)].sort_values('date')
        nav=(g.h00300/g.h00300.iloc[0]*100 if key=='benchmark' else g.nav_cent/1e5)
        x=pd.to_datetime(g.date)
        for ax,series in [(a,nav),(b,100*(nav/nav.cummax()-1))]:
            ax.plot(x,series,lw=1.32 if i in (0,4) else .95,color=COLORS[i],ls=STYLES[i],label=TAG[i])
    a.set_ylabel("NAV (CNY '000)",fontsize=8);b.set_ylabel('Drawdown (%)')
    a.legend(bbox_to_anchor=(.5,1.0),loc='lower center',ncol=6,fontsize=7.15,handlelength=1.55,columnspacing=1)
    for ax in (a,b):ax.grid(axis='y',alpha=.22)
    a.axhline(100,lw=.5,color='#747A7F',zorder=0);date_ticks(b,x)
    save(fig,dest)


def exploration(dest):
    r=pd.read_csv(EV/'master-explore-20261206-e/comparison.csv').set_index('model')
    keys=['momentum20','lgb_mom75','master12_mom75','mom75_lowvol25','lgb_mom75_bearhalf','master12_mom75_bearhalf','mom75_lowvol25_bearhalf','tri_mom50_lgb25_master25','mom75_lowdown25']
    labels=['Momentum','Momentum + LGB','Momentum + MASTER','Momentum + low vol.','Momentum + LGB, half-risk','Momentum + MASTER, half-risk','Momentum + low vol., half-risk','Momentum + both models','Momentum + downside risk']
    fig,(a,b)=plt.subplots(1,2,figsize=(7,2.66),sharey=True)
    fig.subplots_adjust(left=.31,right=.97,top=.87,bottom=.15,wspace=.16)
    for ax,field,ttl,col,limit in [(a,'return_pct','(a)  Net return (%)',BLUE,13.0),(b,'max_dd_pct','(b)  Maximum drawdown (%)',RED,22.6)]:
        ax.set_title(ttl,loc='left',fontsize=9.2)
        vals=r.loc[keys,field]
        for y,v in enumerate(vals):
            ax.hlines(y,0,v,lw=1.1,color=col,alpha=.6);ax.scatter(v,y,s=12,color=col)
            offset = 3 if v >= 0 else -3
            ax.annotate(f'{v:.2f}', (v,y), xytext=(offset,0), textcoords='offset points',
                        ha='left' if v >= 0 else 'right', va='center', fontsize=7)
        ax.axvline(0,color='#81898F',lw=.6);ax.grid(axis='x',alpha=.15)
        ax.set_xlim(-5.6 if field=='return_pct' else 0,limit);ax.tick_params(axis='both',labelsize=7.5)
    a.set_yticks(range(len(keys)),labels);a.set_ylim(8.8,-.8);b.tick_params(axis='y',left=False)
    save(fig,dest)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('assets',type=Path);p.add_argument('audit',type=Path);a=p.parse_args()
    design();a.assets.mkdir(parents=True,exist_ok=True)
    architecture(a.assets/'architecture.png');prices(a.assets/'price.png',a.audit);accounts(a.assets/'accounts.png');exploration(a.assets/'exploration.png')
