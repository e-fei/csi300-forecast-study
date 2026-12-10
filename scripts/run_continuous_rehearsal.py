"""Rehearse one frozen development model and one account, including the New Year auction."""
import argparse
import json
import math
import re
import subprocess
import sys
from functools import partial

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from account_common import AC, ROOT, recorded, sha
from account_market import Market, check_inputs
from build_lightgbm_labels import checked, save, sealed
from check_development_account import verify_tables
from development_panel import FEATURES
from fetch_issuer_halts import resolve
from fetch_model_history import C, LOCK, input_sources
from historical_gap_quotes import disclosures
from plot_development import BLUE, GRAY, INK, LINE, MUTED, TEAL, Fig
from rebalance_signals import schedule, select_limited
from run_development_account import SOURCES, corporate_evidence, date_range, summarize

CONFIG='configs/continuous-rehearsal-v1.json'
CFG=json.loads((ROOT/CONFIG).read_bytes())
REPAIR=json.loads((ROOT/'configs/history-repair-v1.json').read_bytes())
REV=json.loads((ROOT/'configs/lightgbm-revision-v1.json').read_bytes())
CODE=[*SOURCES,CONFIG,'configs/history-repair-v1.json','configs/lightgbm-revision-v1.json','configs/development-model-v1.json',
      'configs/development-env-v1.txt','scripts/run_continuous_rehearsal.py','scripts/plot_development.py','scripts/build_lightgbm_labels.py',
      'scripts/fetch_issuer_halts.py','scripts/historical_gap_quotes.py','scripts/check_development_account.py',
      'scripts/stage_formal_inputs.py',*[str(p.relative_to(ROOT)) for p in sorted((ROOT/'tests').glob('test_*.py'))]]


def issue(appointments,folder,log):
    parent,panel_parent=CFG['parent'],CFG['panel_parent'];name=CFG['model_name']; y=CFG['calibration_year']
    meta,mhash=sealed(parent); pm,phash=sealed(panel_parent)
    if (mhash,phash)!=(CFG['parent_manifest_sha256'],CFG['panel_manifest_sha256']): raise ValueError('parent fingerprint')
    fold,=[f for f in meta['folds'] if f['year']==y]
    if fold['last_training_answer']>=CFG['start'] or fold['last_training_answer'][:4]>=str(y): raise ValueError('future training label')
    p=ROOT/'private_runs'/parent; weights=f'relative-{y}.txt';tree=lgb.Booster(model_file=str(checked(p/weights,meta['private_files'][weights])))
    if tree.feature_name()!=FEATURES or tree.current_iteration()!=CFG['rounds']: raise ValueError('different tree inputs/weights')
    panel=ROOT/'private_runs'/panel_parent/'factor-panel.npz';dates=list(appointments)
    with np.load(checked(panel,pm['private_sha256']['factor-panel.npz']),allow_pickle=False) as z:
        if list(z['features'])!=FEATURES: raise ValueError('factor order')
        dd=z['date'];mask=np.isin(dd,dates); keys=pd.DataFrame({'date':dd[mask],'symbol':z['symbol'][mask]}); x=z['X'][mask]
    quotes=pd.read_csv(checked(p/'issued.csv.gz',meta['private_files']['issued.csv.gz']),usecols=['date','symbol','close'])
    scores=keys.merge(quotes[quotes.date.isin(dates)],how='outer',on=['date','symbol'],validate='one_to_one',indicator=True,sort=False)
    if not scores._merge.eq('both').all() or not scores[keys.columns].equals(keys) or set(scores.date)!=set(dates): raise ValueError('misaligned decisions')
    scores=scores.drop(columns='_merge');scores['score']=tree.predict(x,num_threads=C['threads'])
    if not np.isfinite(scores[['close','score']]).all().all() or scores.close.le(0).any(): raise ValueError('invalid score/price')
    scores=scores.sort_values(['date','score','symbol'],ascending=[True,False,True]);scores['rank']=scores.groupby('date').cumcount()+1
    info={(name,d):(appointments[d],list(zip(g.symbol,g['rank'],g.close))) for d,g in scores.groupby('date')}
    save(scores,folder/'signals.csv.gz');log(f'{len(scores):,} stock scores, {len(info)} decision closes, same tree before and after New Year.')
    return info,dict(weights=weights,weights_sha256=sha(p/weights),parent_manifest=mhash,factor_panel_sha256=sha(panel),
                     last_training_answer=fold['last_training_answer'],training_rows=fold['training_rows'],score_rows=len(scores),seed=CFG['seed'],
                     market_manifest=meta['market_manifest'],halt_manifest=meta['halt_manifest'])


def clock_check(t,daily_calendar,signal,first_open):
    # Independent oracle: use positions in the trading calendar, not the scheduler or portfolio decisions.
    days=t['days'];dec=t['decisions'];orders=t['orders'];ds=list(days.date)
    assert ds==daily_calendar and ds[ds.index(signal)+1]==first_open
    expected={ds[i]:ds[i+1] for i in range(len(ds)-1) if i%5==0}
    pairs=dec[['signal_date','execution_date']].drop_duplicates()
    assert len(pairs)==len(expected) and dict(pairs.itertuples(index=False,name=None))==expected
    assert all(expected[r.signal_date]==r.date for r in orders.itertuples())
    # Compare every submitted order (including outright exchange rejections) with the prior night's fixed plan.
    planned={}
    for r in dec.itertuples():
        delta=r.target-r.held
        if delta<0: planned[r.execution_date,r.symbol,'sell']=-delta
        elif delta>=100 and int(r.submitted)>0: planned[r.execution_date,r.symbol,'buy']=int(r.submitted)
    assert not orders.duplicated(['date','symbol','side']).any()
    assert planned=={(r.date,r.symbol,r.side):r.requested for r in orders.itertuples()}
    before=days.set_index('date').loc[signal];after=days.set_index('date').loc[first_open];boundary=orders[orders.date.eq(first_open)]
    if before.n_holdings<=0 or boundary.empty or not boundary.signal_date.eq(signal).all(): raise ValueError('no real carried holdings or cross-year orders to check')
    prior=t['positions'].query('date==@signal').set_index('symbol').shares.to_dict(); current=t['positions'].query('date==@first_open').set_index('symbol').shares.to_dict()
    held=dict(prior);right=t['equities']; actions=right[right.date.eq(first_open)];cash=int(before.cash_cent)+int(actions.cash_cent.sum())
    for r in actions.itertuples(): held[r.symbol]=held.get(r.symbol,0)+r.shares
    for r in boundary.itertuples():
        sign=1 if r.side=='buy' else -1; held[r.symbol]=held.get(r.symbol,0)+sign*r.filled
        cash-=sign*r.gross_cent+r.commission_cent+r.transfer_cent+r.stamp_cent+r.slippage_cent+r.dividend_tax_cent
    assert {s:n for s,n in held.items() if n}==current and cash==after.cash_cent and before.receivable_cent+actions.due_cent.sum()==after.receivable_cent
    return dict(signal=signal,next_open=first_open,following_signal=ds[ds.index(signal)+5],signals=len(expected),
                holdings_before=int(before.n_holdings),holdings_after=int(after.n_holdings),unchanged_names=len(set(prior)&set(current)),
                assets_before_cent=int(before.nav_cent),assets_after_cent=int(after.nav_cent),cash_before_cent=int(before.cash_cent),cash_after_cent=int(after.cash_cent),
                cross_year_orders=len(boundary),cross_year_filled=int(boundary.filled.gt(0).sum()))


def render(dayfile,figure,rid):
    d=pd.read_csv(dayfile);value=d.nav_cent/1e6;benchmark=value.iloc[0]*d.h00300/d.h00300.iloc[0]; lo=math.floor(min(value.min(),benchmark.min()));hi=math.ceil(max(value.max(),benchmark.max()))
    f=Fig('历史演练   /   连续账户','同一笔十万元怎样走过元旦？',f'{d.date.iloc[0]} 至 {d.date.iloc[-1]}　·　模型和风控基准保持不变。每日收盘计价，期末不强行卖出。',565)
    x=lambda j:100+j*1030/(len(d)-1);y=lambda v:425-212*(v-lo)/max(1,hi-lo)
    f.key(79,170,'策略账户（扣费后）',TEAL);f.key(315,170,'沪深300全收益（同起点）',GRAY);f.text(54,199,'万元',13,MUTED)
    for n in range(lo,hi+1): f.line(95,y(n),1146,y(n),LINE);f.text(80,y(n)+5,str(n),13,MUTED,anchor='end')
    boundary=int(d.index[d.date.eq(CFG['boundary_execution'])][0]);f.line(x(boundary),203,x(boundary),433,BLUE,1.5,'5 4')
    for series,color in [(benchmark,GRAY),(value,TEAL)]: f.poly([(x(i),y(v)) for i,v in enumerate(series)],color,2.5)
    for i,label in [(0,d.date.iloc[0]),(boundary,'2024-01-02 跨年成交'),(len(d)-1,d.date.iloc[-1])]: f.text(x(i),455,label,14,INK,False,'middle')
    f.line(42,486,1198,486);f.text(43,516,'账户含股息、佣金、过户费、印花税、适用的红利税及单边 0.05% 滑点。',15,MUTED)
    f.text(43,544,rid+'  |  历史开发期；本图不代表老师指定区间的成绩。',13,MUTED);figure.write_text('\n'.join([*f.svg,'</g>','</svg>'])+'\n')


def run(rid):
    with recorded(rid,CODE,'One development account crossing New Year; no formal-period predictions or return') as (out,local,m,log):
        if not __debug__: raise RuntimeError('audit requires assertions')
        if (CFG['initial_cash_cent'],CFG['slippage_bp'],CFG['rounds'],CFG['seed'],CFG['turnover_limit'])!=(AC['initial_cent'],AC['slippage_bp'],C['rounds'],REPAIR['seed'],REPAIR['turnover_limit']): raise ValueError('configuration drift')
        calendar,_,missing,lock=input_sources(); dates=[d for d in calendar if CFG['start']<=d<=CFG['end']]
        if lock!=json.loads(LOCK.read_bytes()) or missing or dates[-1]>='2025-01-01': raise ValueError('not a locked development period')
        info,frozen=issue(schedule(dates),local,log);m.update(frozen);m.update(execution='prefunded',account_group='account',years=sorted({int(d[:4]) for d in dates}),
                period=[dates[0],dates[-1]],versions=dict(lightgbm=lgb.__version__,numpy=np.__version__,pandas=pd.__version__))
        if check_inputs(REV['data_parent'])!=m['market_manifest']: raise ValueError('different market')
        market=Market(info);y=CFG['calibration_year'];m['risk_calibration']=dict(last_date=max(d for d in calendar if d[:4]<str(y)),median=float(market.typical[y]))
        listing,halts=corporate_evidence(calendar,REV['notices_parent']);hm,hh=sealed(REPAIR['halts_run']);assert hh==m['halt_manifest']
        v=json.loads(checked(ROOT/'evidence'/REPAIR['halts_run']/'verified.json',hm['public_files']['verified.json']).read_bytes());halts.update(resolve(market,v['intervals']))
        disclosures(REPAIR);halts.update(resolve(market,REPAIR['valuation_only_halts']))
        r=date_range(market,*m['period'],y,CFG['model_name'],listing,halts,partial(select_limited,cap=CFG['turnover_limit']))
        tags=dict(account='continuous',model=CFG['model_name']);tables={k:pd.DataFrame(v).assign(**tags) for k,v in r.items() if v}
        if 'equities' not in tables: tables['equities']=pd.DataFrame(columns=['date','symbol','event','units','cash_cent','due_cent','shares']).assign(**tags)
        metrics=pd.DataFrame([{**tags,**summarize(r)}]);m['boundary']=clock_check(tables,dates,CFG['boundary_signal'],CFG['boundary_execution'])
        m['reconciliation']=verify_tables(*(tables[k] for k in ('days','orders','positions','equities')),metrics,prefunded=True,group_key='account')
        test=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests'],cwd=ROOT,text=True,capture_output=True)
        if test.returncode: raise ValueError('regression suite failed: '+test.stderr)
        m['passed_tests']=int(re.search(r'Ran (\d+) tests?',test.stderr)[1])
        for k,t in tables.items(): save(t,local/(k+'.csv.gz'))
        save(metrics,out/'comparison.csv');render(local/'days.csv.gz',out/'continuous.svg',rid)
        log(f'{len(dates)} closes, {len(tables["orders"])} orders independently reconciled; cross-year plan and asset carry verified.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);p.add_argument('--plot-only',action='store_true');a=p.parse_args()
    if a.plot_only: render(ROOT/'private_runs'/a.run_id/'days.csv.gz',ROOT/'evidence'/a.run_id/'continuous.svg',a.run_id)
    else:
        with threadpool_limits(limits=C['threads']): run(a.run_id)
