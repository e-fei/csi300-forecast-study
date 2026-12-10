"""Offline point-in-time checks on the frozen development experiment. Emit one JSON, no new portfolios to select."""
import argparse
import json
from functools import partial
from pathlib import Path
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from account_common import AC, RAW, ROOT, sha
from account_market import Market
from build_lightgbm_labels import checked, sealed
from development_panel import FEATURES, aligned, market_features, slice_bars, stock_features
from fetch_issuer_halts import resolve
from fetch_lightgbm_actions import V
from fetch_model_history import BASE, C, LOCK, STOCK_ZIP, input_sources, prev_month
from rebalance_signals import schedule, select_limited, select_targets
from run_development_account import corporate_evidence, one
from run_revised_lightgbm_account import blind_table

ACCOUNT='lgb-account-20261128-b'
FIELDS=['date','symbol','close','entry','exit','raw','gross','status']


def require(condition, msg):
    if not condition: raise ValueError(msg)


def past_features(window,index_closes):
    """Inputs are exactly 21 sessions ending at signal close, not full series."""
    require(window.shape[0]==len(index_closes)==21, 'lookback')
    _,h,l,c,v,a=window.transpose(2,0,1)
    rr=c[1:]/c[:-1]-1; rang=(h-l)/c; idx_r=index_closes[1:]/index_closes[:-1]-1
    where=np.full(c.shape[1],.5);np.divide(c[-1]-l[-1],h[-1]-l[-1],out=where,where=h[-1]!=l[-1])
    values=[*[c[-1]/c[-1-k]-1 for k in (1,5,10,20)],*[c[-1]/c[-k:].mean(axis=0)-1 for k in (5,20)],
            *[rr[-k:].std(axis=0) for k in (5,20)],rang[-1],rang[-5:].mean(axis=0),where,
            (np.minimum(rr,0)**2).mean(axis=0)**.5,
            *[np.log(z[-k:].mean(axis=0)/z[-20:].mean(axis=0)) for z in (v,a) for k in (1,5)],
            *[np.full(c.shape[1],index_closes[-1]/index_closes[-1-k]-1) for k in (1,5,20)],np.full(c.shape[1],idx_r.std())]
    return np.column_stack(values).astype(np.float32)


def matrix(days,names):
    ix={d:i for i,d in enumerate(days)};out=np.full((len(days),len(names),6),np.nan)
    checked(STOCK_ZIP,BASE['archive_sha256'])
    with ZipFile(STOCK_ZIP) as z:
        paths={p.replace('\\','/').lower():p for p in z.namelist()}
        for j,s in enumerate(names):
            bars=slice_bars(z.read(paths[f'{s[:2]}/lday/{s}.day']),[days[0],days[-1]])
            for day,b in bars.items():
                if b.status()=='usable':out[ix[day],j]=[b.open/100,b.high/100,b.low/100,b.close/100,b.volume,b.amount]
    return out


def reconstruct(f,X,days,snaps,rights):
    symbols=sorted({s for _,names in snaps.values() for s in names});nidx={s:i for i,s in enumerate(symbols)};ix={d:i for i,d in enumerate(days)}
    bars=matrix(days,symbols+[BASE['price_index']]); market=bars[:,-1,3];stock=bars[:,:-1];new=np.empty_like(X);max_factor=0.;max_label=0.
    ex_cash=np.zeros(stock.shape[:2]);ex_shares=np.zeros_like(ex_cash)
    for r in rights[rights.validated].itertuples():
        if r.symbol in nidx and r.ex in ix:
            require(ix[r.ex]==ix[r.record]+1,'unexpected ex date');ex_cash[ix[r.ex],nidx[r.symbol]]=r.cash;ex_shares[ix[r.ex],nidx[r.symbol]]=r.stock
    byday=f.groupby('date',sort=False).indices; checked_dates=0; verified_labels=0; cal=np.array(days+['9999']*6)
    for i,d in enumerate(days):
        if d<C['first_signal']:continue
        stamp,names=snaps[prev_month(d)];require(stamp<d and stamp[:7]==prev_month(d),'membership lookahead')
        ids=np.array([nidx[s] for s in sorted(names)]);w=stock[i-20:i+1,ids,:];ok=np.isfinite(w).all(axis=(0,2));ids=ids[ok];w=w[:,ok,:]
        rows=byday[d];np.testing.assert_array_equal(f.symbol.to_numpy()[rows],np.asarray(symbols)[ids]); require(len(rows)>0,'empty date')
        new[rows]=past_features(w,market[i-20:i+1]);np.testing.assert_allclose(f.close.to_numpy()[rows],w[-1,:,3],rtol=0,atol=1e-10)
        diff=float(np.max(np.abs(X[rows]-new[rows])));max_factor=max(max_factor,diff);np.testing.assert_allclose(X[rows],new[rows],rtol=2e-6,atol=2e-7)
        require((f.entry.to_numpy()[rows]==cal[i+1]).all() and (f.exit.to_numpy()[rows]==cal[i+6]).all(),'label maturity date drift')
        good=f.status.to_numpy()[rows]=='ok';observed=f.gross.to_numpy()[rows];require(np.array_equal(good,np.isfinite(observed)),'bad label mask')
        if good.any():
            require(i+6<len(days),'immature marked as known');js=ids[good];shares=np.ones(len(js));cash=np.zeros(len(js))
            # Buy after the opening of day +1: the first eligible record close is day +1.
            for ex in range(i+2,i+7):cash+=shares*ex_cash[ex,js];shares*=1+ex_shares[ex,js]
            calc=(shares*stock[i+6,js,0]+cash)/stock[i+1,js,0]-1
            np.testing.assert_allclose(calc,observed[good],rtol=1e-12,atol=2e-12);max_label=max(max_label,float(np.max(abs(calc-observed[good]))));verified_labels+=int(good.sum())
        checked_dates+=1
    return new,dict(days=checked_dates,stock_days=len(f),factor_values=X.size,max_abs_factor_difference=max_factor,
                    independently_valued_labels=verified_labels,max_abs_label_difference=max_label)


def table(parent,meta,name,*,private=True,**kwargs):
    keys=('private_files','private_sha256') if private else ('public_files','public_sha256');base='private_runs' if private else 'evidence'
    return pd.read_csv(checked(ROOT/base/parent/name,next(meta[k][name] for k in keys if k in meta)),**kwargs)


def exact_prefix(days,date,symbol):
    """Near a tree threshold, distinguish rolling-arithmetic differences from future data."""
    before=days[:days.index(date)+1]
    with ZipFile(STOCK_ZIP) as z:
        paths={p.replace('\\','/').lower():p for p in z.namelist()}
        def quotes(s):return aligned(slice_bars(z.read(paths[f'{s[:2]}/lday/{s}.day']),before),before)
        row=stock_features(quotes(symbol),market_features(quotes(BASE['price_index']).close)).iloc[-1]
    return row.to_numpy(dtype='float32')


def replay_scores(X,new,f,days,model,mm,tr,tm):
    folds=[];info={};params=dict(C['tree_params'],seed=V['seed'],num_threads=C['threads'],objective='regression',metric='l2',device_type='cpu')
    for y in V['years']:
        first=f'{y}-01-01';year_days=[d for d in days if d[:4]==str(y)];sch=schedule(year_days);test=f.date.str.startswith(str(y)); issued=f.loc[test,['date','symbol']].reset_index(drop=True)
        # The refit receives only years strictly before the exam, including the exit of each label.
        hist=f.loc[(f.date<first)&(f.exit<first)&f.gross.notna()].copy();require(hist.status.eq('ok').all(),'training status mismatch')
        target=np.concatenate([(rankdata(v,method='average')-.5)/len(v)-.5 for _,v in hist.groupby('date',sort=False).gross]);require(hist.date.is_monotonic_increasing,'training row order')
        ds=lgb.Dataset(X[hist.index],label=target,feature_name=FEATURES);tree=lgb.train(params,ds,num_boost_round=C['rounds'])
        fname=f'{y}-relative.txt';frozen=lgb.Booster(model_file=str(checked(ROOT/'private_runs'/tr/fname,tm['private_files'][fname])))
        require(tree.model_to_string()==frozen.model_to_string(),'strictly historical refit is not the frozen model')
        pred=tree.predict(new[test],num_threads=4);scores=table(tr,tm,f'scores-{y}.csv.gz',float_precision='round_trip')
        require(issued.equals(scores[['date','symbol']]),'issuance differs after removing future');roundoff=[];independent=pred.copy()
        for j in np.flatnonzero(abs(pred-scores.relative.to_numpy())>2e-12):
            r=issued.iloc[j];row=exact_prefix(days,r.date,r.symbol);orig=X[np.flatnonzero(test)[j]];rebuilt=new[np.flatnonzero(test)[j]]
            np.testing.assert_array_equal(row,orig);pred[j]=tree.predict(row.reshape(1,-1),num_threads=4)[0]
            roundoff.append(dict(date=r.date,rebalance=r.date in sch,features=[k for k,l,h in zip(FEATURES,row,rebuilt) if l!=h],score_change=float(independent[j]-pred[j])))
        np.testing.assert_allclose(pred,scores.relative,rtol=0,atol=2e-12)
        wk=table(tr,tm,f'orders-input-{y}.csv.gz',float_precision='round_trip');binfo=blind_table(wk,sch)
        p=issued.assign(score=pred,independent=independent);n_signal=0;independent_order_changes=0
        for d,g in p[p.date.isin(sch)].groupby('date'):
            ordered=g.sort_values(['score','symbol'],ascending=[False,True]).symbol.tolist();stored=[s for s,_,_ in binfo['relative',d][1]]
            require(ordered==stored,'full decision-day ordering differs');n_signal+=1
            independent_order_changes+=int(g.sort_values(['independent','symbol'],ascending=[False,True]).symbol.tolist()!=stored)
        info.update(binfo)
        # The price head did not participate in fitting or selecting the new accounts.
        fn=f'models/{y}-price-lightgbm.txt';pt=lgb.Booster(model_file=str(checked(ROOT/'private_runs'/model/fn,mm['private_sha256'][fn])))
        old=table(model,mm,f'issued/{y}.csv.gz',usecols=['date','symbol','close','lightgbm__price_yuan','future_close','price_status']);require(issued.equals(old[['date','symbol']]),'price key drift')
        px=old.close.to_numpy()*(1+pt.predict(X[test],num_threads=4));np.testing.assert_allclose(px,old.lightgbm__price_yuan,rtol=9e-12,atol=1e-11)
        ok=old.price_status=='scored';true=old.future_close[ok];base=old.close[ok];ratio=float((abs(px[ok]-true)/base).mean()/(abs(base-true)/base).mean())
        incomplete=(f.loc[test,'exit']>year_days[-1])|f.loc[test,'gross'].isna()
        folds.append(dict(year=y,fit_rows=len(hist),last_answer=hist.exit.max(),first_prediction=year_days[0],issued=len(scores),also_issued_without_inyear_answer=int(incomplete.sum()),
                          identical_tree=True,max_asof_production_score_error=float(max(abs(pred-scores.relative))),independent_rounding_cases=roundoff,
                          independent_rebalance_order_changes=independent_order_changes,full_order_matches=n_signal,frozen_price_ratio=ratio))
    return folds,info


def book_audit(info,am):
    market=Market(info);notices=am['notice_run'];listing,halts=corporate_evidence(market.calendar,notices)
    sm,digest=sealed(am['issuer_halts_run']);require(digest==am['issuer_halts_manifest'],'bad halt parent');file=ROOT/'evidence'/am['issuer_halts_run']/'verified.json'
    halts.update(resolve(market,json.loads(checked(file,sm['public_files']['verified.json']).read_bytes())['intervals']))
    src=am['data_run'];dm,digest=sealed(src);require(digest==am['input_manifest'],'bad market source');inv=json.loads(checked(ROOT/'evidence'/src/'sources.json',dm['public_files']['sources.json']).read_bytes())
    bak=table(ACCOUNT,am,'orders.csv.gz');daily=table(ACCOUNT,am,'days.csv.gz');dec=table(ACCOUNT,am,'decisions.csv.gz');n=0;closes=0;ndates=0;npcf=0
    index=pd.Series(market.total).sort_index();prev={b:a for a,b in zip(market.calendar,market.calendar[1:])}
    for d in daily.date.unique():
        file=f'pcf-{d}.json';srcdata=json.loads(checked(RAW/file,inv[file]['sha256']).read_bytes())['data'];meta={x['label']:x['value'] for x in srcdata['baseInfoContent']}
        require(meta['最新公告日期']==srcdata['secondDate']==d and srcdata['firstDate']==prev[d],'PCF date mismatch');npcf+=1
    for y in V['years']:
        historical=index[index.index<f'{y}-01-01'];base=historical.pct_change(fill_method=None).rolling(20).std(ddof=0).loc['2018-01-01':].median()
        for d,nd in schedule([dt for dt in market.calendar if dt[:4]==str(y)]).items():
            vals=index.loc[:d].iloc[-21:].to_numpy();v=(vals[1:]/vals[:-1]-1).std();frac=min(1,base/v) if v else 1
            day_dec=dec[dec.signal_date.eq(d)];require(day_dec.execution_date.eq(nd).all() and len(day_dec)>0,'decision dates');np.testing.assert_allclose(day_dec.fraction,frac,rtol=0,atol=1e-10);ndates+=1
        for head in V['selection_heads']:
            for policy in V['policies']:
                model=head+'_'+policy;r=one(market,y,head,listing,halts,partial(select_limited,cap=V['turnover_limit']) if policy=='limited' else select_targets,execution='legacy_sell_first')
                o=pd.DataFrame(r['orders']);ref=bak[bak.year.eq(y)&bak.model.eq(model)].reset_index(drop=True)
                pd.testing.assert_frame_equal(o,ref[o.columns],check_dtype=False,check_exact=True)
                require(all(prev[dt]==sig for dt,sig in zip(o.date,o.signal_date)),'not next-session order')
                d=pd.DataFrame(r['days']);rd=daily[daily.year.eq(y)&daily.model.eq(model)].reset_index(drop=True)
                for col in ['date','cash_cent','stock_cent','receivable_cent','nav_cent']:np.testing.assert_array_equal(d[col],rd[col])
                n+=len(o);closes+=len(d)
    s=daily[daily.year.eq(2024)&daily.model.eq(V['main'])].sort_values('date').set_index('date');gain=s.nav_cent.diff(5);t=gain.idxmax();i=s.index.get_loc(t);j=i-5
    return dict(accounts=18,orders=n,daily_closes=closes,changed_order_rows=0,max_abs_nav_difference_cent=0,dated_pcf=npcf,risk_budget_dates=ndates,
                best_five_session_window_2024=dict(start_close=s.index[j],end_close=t,net_yuan=float(gain[t]/100),year_profit_yuan=float((s.nav_cent.iloc[-1]-s.nav_cent.iloc[0])/100),
                                                  strategy_pct=float(100*(s.nav_cent.iloc[i]/s.nav_cent.iloc[j]-1)),benchmark_pct=float(100*(s.h00300.iloc[i]/s.h00300.iloc[j]-1))))


def audit():
    model=V['model_parent'];mm,mh=sealed(model);am,ah=sealed(ACCOUNT);tr=am['training_run'];tm,th=sealed(tr);lab=tm['labels'];lm,lh=sealed(lab)
    require(lh==tm['label_manifest'] and th==am['training_manifest'] and mh==tm['original_model_manifest'],'broken provenance')
    days,snaps,missing,lock=input_sources();require(not missing and days[-1]=='2024-12-31' and lock==json.loads(LOCK.read_bytes()),'bad development sources')
    f=table(lab,lm,'labels.csv.gz',usecols=FIELDS,dtype={'exit':str,'entry':str});rights=table(lab,lm,'entitlements.csv.gz')
    with np.load(checked(ROOT/'private_runs'/model/'factor-panel.npz',mm['private_sha256']['factor-panel.npz']),allow_pickle=False) as z:
        X=z['X'];np.testing.assert_array_equal(z['features'],FEATURES);np.testing.assert_array_equal(z['date'],f.date);np.testing.assert_array_equal(z['symbol'],f.symbol)
    new,inputs=reconstruct(f,X,days,snaps,rights);folds,info=replay_scores(X,new,f,days,model,mm,tr,tm);ledger=book_audit(info,am)
    return dict(scope='Development years only; 21-session independent inputs, no change of model/parameters; vintage of vendor restatements not tested.',
                sources={'account':ah,'training':th,'labels':lh,'price':mh,'script':sha(Path(__file__))},inputs=inputs,folds=folds,execution=ledger,status='pass')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,help='new summary path; omit to print only');args=ap.parse_args()
    result=json.dumps(audit(),ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as fh:fh.write(result)
    print(result,end='')
