"""Figures from real telemetry and sealed tables, never a reconstructed screenshot."""
import argparse
import csv
import json
from datetime import timedelta

import numpy as np
import pandas as pd

from build_lightgbm_labels import checked, sealed
from master_cutoff_data import EFINAL, FINAL
from master_matrix_data import EVID, PLAN, STORE
from master_matrix_fit import atom, digest
from plot_development import BLUE, GRAY, INK, LINE, MUTED, RUST, TEAL, Fig
from seal_formal_display import LEDGER


def close(f,p): p.write_text('\n'.join([*f.svg,'</g>','</svg>'])+'\n')


def snapshot():
    raw=EVID/'gpu-live.txt'; lines=raw.read_text().splitlines(); header=next(i for i,v in enumerate(lines) if v.startswith('index, name,')); cards=list(csv.DictReader(lines[header:header+3],skipinitialspace=True)); assert [r['index'] for r in cards]==['0','1']
    stamp=next(x for x in lines if x.startswith('Beijing:')).removeprefix('Beijing:').replace(' CST',''); f=Fig('原始实测  /  单次采样图（不是屏幕截图）','训练中的两张 A800',f'北京时间 {stamp}  ·  NVIDIA System Management Interface 的整卡读数',454)
    for j,row in enumerate(cards):
        util=int(row['utilization.gpu [%]'].split()[0]); mem=int(row['memory.used [MiB]'].split()[0]); cap=int(row['memory.total [MiB]'].split()[0]); temp=int(row['temperature.gpu']);x=70+600*j; color=TEAL if j==0 else BLUE
        f.text(x,192,'GPU '+row['index']+'  '+('价格训练' if j==0 else '排名训练'),22,INK,True);f.text(x,220,row['name'],15,MUTED);f.text(x,270,f'{util}%',36,color,True); f.text(x+100,267,'利用率',15,MUTED)
        f.rect(x,285,435,7,LINE); f.rect(x,285,4.35*util,7,color);f.text(x,334,f'显存 {mem:,} / {cap:,} MiB    ·    温度 {temp} °C',18,INK)
    f.line(42,379,1198,379);f.text(44,409,'单个时间点，不是整次作业平均值。原始文字：gpu-live.txt。',15,MUTED);f.text(44,436,PLAN['run_id'],13,MUTED);close(f,EVID/'gpu-observation.svg')


def audit_gpu(folder):
    sessions=[]
    for p in sorted(folder.glob('lane-*.json')):
        m=json.loads(p.read_bytes()); file=checked(folder/m['telemetry'],m['telemetry_sha256']); data=pd.read_csv(file,skipinitialspace=True)
        t=pd.to_datetime(data.timestamp,format='%Y/%m/%d %H:%M:%S.%f',utc=True); u=data['utilization.gpu [%]'].str.split().str[0].astype(int); mem=data['memory.used [MiB]'].str.split().str[0].astype(int)
        start=pd.Timestamp(m['start_utc']); end=pd.Timestamp(m['end_utc']); assert len(t)>1 and t.is_monotonic_increasing and (t.iloc[0]-start).total_seconds()<8 and (end-t.iloc[-1]).total_seconds()<8 and t.iloc[-1]<=end+timedelta(seconds=1)
        assert m['status']=='success' and m['device']=='NVIDIA A800-SXM4-80GB' and data['name'].eq(m['device']).all() and u.between(0,100).all() and max(u)>0 and mem.max()<81920
        sessions.append((m,t,u,mem))
    if not sessions: raise ValueError('no sealed telemetry')
    # Match every fitted model to its own GPU lane's recorded times, not just a device name.
    root, expected = (STORE,120) if folder==EVID else (FINAL,10)
    jobs=list((root/'jobs').glob('*/result.json'))
    if len(jobs)!=expected: raise ValueError('missing completed model receipts')
    for job in jobs:
        receipt=json.loads(job.read_bytes()); lo=pd.Timestamp(receipt['start_utc']); hi=pd.Timestamp(receipt['end_utc'])
        tracks=[m for m, *_ in sessions if m['task']==receipt['task'] and pd.Timestamp(m['start_utc'])<=lo<=hi<=pd.Timestamp(m['end_utc'])]
        if len(tracks)!=1: raise ValueError('missing or ambiguous telemetry for '+receipt['job'])
    f=Fig('设备实测  /  原始采样绘图，并非屏幕截图','两张 A800：训练期间的整卡利用率和显存','每 5 秒实采一次；空档不连线。整卡读数可能含其他进程，不等于模型独占用量。横轴为北京时间。',685)
    f.key(65,168,'0 号 · 价格任务',TEAL);f.key(330,168,'1 号 · 排名任务',RUST)
    lo=min(t.iloc[0] for _,t,_,_ in sessions); hi=max(t.iloc[-1] for _,t,_,_ in sessions); total=(hi-lo).total_seconds(); x=lambda t:110+1040*(t-lo).total_seconds()/max(total,1)
    max_mem=max(int(s.max()) for _,_,_,s in sessions); upper=200*np.ceil(max_mem/200)
    for index,top,bot,bound,label in [(2,220,345,100,'整卡利用率（%）'),(3,420,545,upper,'整卡显存（MiB）')]:
        f.text(48,top-18,label,16,INK,True); y=lambda v:bot-(bot-top)*v/bound
        for v in np.linspace(0,bound,5): f.line(105,y(v),1150,y(v),LINE);f.text(93,y(v)+4,f'{v:g}',13,MUTED,anchor='end')
        for session in sessions:
            m,t=session[:2]; v=session[index]; color=TEAL if m['task']=='price' else RUST; f.poly([(x(tt),y(vv)) for tt,vv in zip(t,v)],color,1.5)
    for t in [lo,lo+(hi-lo)/2,hi]: f.text(x(t),575,t.tz_convert('Asia/Shanghai').strftime('%H:%M:%S'),14,MUTED,anchor='middle')
    f.line(42,608,1198,608); f.text(44,636,f'{sum(len(t) for _,t,_,_ in sessions):,} 条带时间戳的观测；采样最高显存 {max_mem:,} MiB。两种颜色是两条任务，不代表模型成绩。',16,INK); f.text(44,665,folder.name,13,MUTED)
    close(f,folder/'gpu-usage.svg')
    return [(m['task'],len(t),int(mem.max()),float(u.median())) for m,t,u,mem in sessions]


def cpu_observation(m):
    if m.get('backend')!='cpu' or not m['device'].startswith('Mac CPU (') or m['threads']<1 or m['process_peak_rss_mib']<=0:
        raise ValueError('not a measured Mac CPU fit')
    begin=pd.Timestamp(m['start_utc']); end=pd.Timestamp(m['end_utc']); prev=begin
    for r in m['curve']:
        stamp=pd.Timestamp(r['end_utc'])
        if (stamp.tzinfo is None or not prev<=stamp<=end or r['process_cpu_s']<=0 or
                r['train_s']<=0 or r['train_s']>(stamp-prev).total_seconds()+2):
            raise ValueError('inconsistent CPU epoch timings')
        prev=stamp
    return dict(job=m['job'],device=m['device'],threads=m['threads'],torch=m['torch'],numpy=m['numpy'],os_version=m['os_version'],
                start_utc=m['start_utc'],end_utc=m['end_utc'],epochs=len(m['curve']),train_wall_s=sum(r['train_s'] for r in m['curve']),
                process_cpu_s=sum(r['process_cpu_s'] for r in m['curve']),process_peak_rss_mib=m['process_peak_rss_mib'])


def audit_formal_device():
    from master_matrix_issue import checked_result
    receipts=[checked_result(FINAL,'cutoff','full',s,t) for s in PLAN['seeds'] for t in PLAN['tasks']]
    backends={m.get('backend','cuda') for _,m in receipts}
    if backends=={'cuda'}: return audit_gpu(EFINAL)
    if backends!={'cpu'} or list(EFINAL.glob('lane-*.json')): raise ValueError('mixed or ambiguous formal training devices')
    rows=[dict(**cpu_observation(m),receipt_sha256=digest(p.parent/'result.json')) for p,m in receipts]
    atom(EFINAL/'cpu-training.json',dict(run_id=PLAN['final_id'],backend='cpu',fits=len(rows),epochs=sum(r['epochs'] for r in rows),jobs=rows))
    return rows


def historic():
    m=json.loads((EVID/'historical-seal.json').read_bytes()); d=pd.read_csv(checked(EVID/'history-scores.csv',m['history_scores_sha256'])); e=d[d.seed.eq('ensemble')]; assert len(e)==12
    names=['full','no_market','no_peers','neither']; label=['完整','无市场引导','无跨股信息','两者都关']; colors=[TEAL,BLUE,RUST,GRAY]; f=Fig('历史验证  /  五种子合并','同一股票池，开关两个模块','左侧：五日股价平均误差（元，越低越好）；右侧：预测与实际收益的每日排名相关（越高越好）。',620)
    for j in range(4):f.key(70+j*286,173,label[j],colors[j])
    for col,left in [('mae_yuan',96),('mean_daily_rank_ic',690)]:
        lo=e[col].min(); hi=e[col].max(); pad=max((hi-lo)*.18,.005);lo-=pad;hi+=pad;y=lambda v:445-(v-lo)*206/(hi-lo)
        for v in np.linspace(lo,hi,5): f.line(left,y(v),left+425,y(v),LINE); f.text(left-7,y(v)+3,f'{v:.3f}',12,MUTED,anchor='end')
        for j,name in enumerate(names):
            sel=e[e.variant.eq(name)].sort_values('year'); f.poly([(left+24+i*190,y(v)) for i,v in enumerate(sel[col])],colors[j],2.5)
        for i,year in enumerate(sorted(PLAN['years'])):f.text(left+24+i*190,478,str(year),15,MUTED,anchor='middle')
    f.text(55,551,'每个点合并五种子；全部单种子结果另见 history-scores.csv。价格误差不是收益率。',16,INK);close(f,EVID/'history-comparison.svg')


def accounts():
    from master_network import ROOT
    m=json.loads((EFINAL/'result.json').read_bytes()); new=pd.read_csv(checked(FINAL/'days.csv.gz',m['private_files']['days.csv.gz'])); om,_=sealed(LEDGER); old=pd.read_csv(checked(ROOT/'private_runs'/LEDGER/'days.csv.gz',om['private_files']['days.csv.gz'])); d=pd.concat([old,new]); nav=d.pivot(index='date',columns='model',values='nav_cent').sort_index()/1e6; bench=d.groupby('date').h00300.first().reindex(nav.index); nav['benchmark']=10*bench/bench.iloc[0]; assert nav.shape==(252,6) and not nav.isna().any().any()
    labels={'benchmark':('沪深 300 全收益',GRAY),'repaired':('LightGBM 排名',BLUE),'price_head':('LightGBM 价格','#898142'),'momentum20':('20 日动量',RUST),'master':('MASTER',TEAL),'fusion':('各半融合','#78568e')}
    f=Fig('正式投资期  /  模拟账户','十万元起点：五个账户的净值与回撤','2025-10-10 至 2026-10-23，同一套成交限制和费用；指数为含分红的业绩基准。',740)
    for i,(name,color) in enumerate(labels.values()):f.key(46+i*195,170,name,color)
    for frame,top,bot,title in [(nav,224,389,'净资产（万元）'),((nav/nav.cummax()-1)*100,472,617,'距此前最高点（%）')]:
        low,high=frame.min().min(),frame.max().max(); pad=max((high-low)*.04,.01);lo=low-pad;hi=high+pad; y=lambda v:bot-(v-lo)*(bot-top)/(hi-lo); x=lambda i:105+i*1045/(len(frame)-1);f.text(45,top-17,title,15,INK,True)
        for v in np.linspace(low,high,5):f.line(104,y(v),1150,y(v),LINE);f.text(94,y(v)+3,f'{v:.1f}',12,MUTED,anchor='end')
        for k,(_,c) in labels.items():f.poly([(x(i),y(v)) for i,v in enumerate(frame[k])],c,1.8)
    for i in [0,125,251]:f.text(x(i),648,nav.index[i],13,MUTED,anchor='middle')
    f.text(45,699,'扣税费及单边 5 个基点滑点；期末未强行平仓。本图使用模拟账户，不代表实盘收益。',15,INK);close(f,FINAL/'five-accounts.svg')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['snapshot','history','formal']);phase=p.parse_args().phase
    if phase=='snapshot': snapshot()
    elif phase=='history': historic();print(audit_gpu(EVID))
    else: accounts();print(audit_formal_device())
