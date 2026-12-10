"""Gross five-open-to-open-session entitlement labels, with independent quote/reference checks."""
import argparse
import json
import re
from collections import defaultdict
from zipfile import ZipFile

import numpy as np
import pandas as pd

from account_common import AC, RAW, ROOT, recorded, sha
from development_panel import slice_bars
from fetch_lightgbm_actions import CACHE, CONFIG, V
from fetch_model_history import BASE, LOCK, STOCK_ZIP, input_sources

SOURCES = [CONFIG,'scripts/build_lightgbm_labels.py','scripts/development_panel.py','scripts/fetch_lightgbm_actions.py',
           'scripts/fetch_model_history.py','scripts/tdx_daily.py','scripts/fetch_tdx_intake.py','scripts/run_tdx_intake.py',
           'configs/development-input-lock-v1.json','configs/development-model-v1.json']


def sealed(run):
    path = ROOT/'evidence'/run/'manifest.json'; m=json.loads(path.read_bytes())
    if m['status']!='success' or m.get('exit')!=0: raise ValueError('unsealed input: '+run)
    return m,sha(path)


def checked(path,digest):
    if sha(path)!=digest: raise ValueError('input checksum: '+path.name)
    return path


def save(df,path):
    df.to_csv(path,index=False,float_format='%.15g',compression={'method':'gzip','compresslevel':3,'mtime':0} if path.suffix=='.gz' else None)


def corporate_events(sources,names):
    ratios,notices=defaultdict(set),defaultdict(list)
    for folder,inventory in sources:
        for name,meta in inventory.items():
            if not name.startswith(('ratios-','payments-')): continue
            for r in json.loads(checked(folder/name,meta['sha256']).read_bytes())['result']['data']:
                code,exch=r['SECUCODE'].split('.'); sym=exch.lower()+code
                if sym not in names or not r.get('EQUITY_RECORD_DATE'): continue
                rec=r['EQUITY_RECORD_DATE'][:10]; ex=(r['EX_DIVIDEND_DATE'] or '')[:10]; key=sym,rec
                if name.startswith('ratios-'):
                    ratios[key].add((ex,float(r['PRETAX_BONUS_RMB'] or 0)/10,
                                         (float(r['BONUS_RATIO'] or 0)+float(r['IT_RATIO'] or 0))/10))
                elif r['ASSIGN_PROGRESS']=='实施方案':
                    notices[key].append((ex,(r.get('NOTICE_DATE') or '')[:10],r['IMPL_PLAN_PROFILE'] or ''))
    bag=defaultdict(list)
    for sym,rec in sorted(set(ratios)|set(notices)):
        texts=notices[sym,rec]; choices=ratios[sym,rec].copy()
        if not choices:
            for ex,_,text in texts:
                match=re.fullmatch(r'10派([\d.]+)元(?:\(含税\))?',text)
                if match: choices.add((ex,float(match[1])/10,0.))
        ex,cash,stock=next(iter(choices)) if len(choices)==1 else ('',0.,0.)
        valid=bool(ex>rec and len(choices)==1 and any(e==ex and ann and ann<=rec for e,ann,_ in texts)
                   and not any(e and e!=ex for e,_,_ in texts) and cash>=0 and stock>=0)
        bag[sym].append((rec,ex,cash,stock,valid))
    return bag


def one_symbol(days,opens,closes,other,events):
    """Index i is the signal close. Buy at i+1 open, sell/mark at i+6 open."""
    n=len(days); ix={d:i for i,d in enumerate(days)}; cash=np.zeros(n); stock=np.zeros(n); entitled=np.zeros(n,bool)
    bad_record=np.zeros(n,bool); bad_span=np.zeros(n,bool)
    for rec,ex,c,s,valid in events:
        if rec not in ix: continue
        i=ix[rec]; j=ix.get(ex)
        if not valid or j!=i+1:
            bad_record[i]=True
            if j is not None and j>i: bad_span[i+1:j+1]=True
            continue
        cash[j]=c;stock[j]=s;entitled[j]=bool(c or s)
    opens=np.asarray(opens,float);closes=np.asarray(closes,float)
    # Reject unidentified ex-reference changes such as a rights issue. A trading resumption
    # may have multiple actions since the previous quote: fail closed on such conflicts.
    prior=pd.Series(closes).ffill().shift().to_numpy(); oo,oc,reference=other.T
    present=np.isfinite(opens); other_present=np.isfinite(oo)&(oo>0)
    quote_bad=(present!=other_present)|(present&((np.abs(oo-opens)>.0051)|(np.abs(oc-closes)>.0051)))
    expected=(prior-cash)/(1+stock)
    tol=np.where(entitled,np.maximum(.03,.001*prior),.01001)
    reference_bad=other_present&(~np.isfinite(reference)|(reference<=0)|(np.abs(reference-expected)>tol))
    raw=np.full(n,np.nan);gross=raw.copy();status=np.full(n,'end_outside_archive',dtype='U24'); actions=np.zeros(n,int)
    m=n-6; entry=opens[1:1+m];exit_=opens[6:6+m]
    raw[:m]=exit_/entry-1; reason=np.full(m,'ok',dtype='U24')
    units=np.ones(m);claim=np.zeros(m); affected=np.zeros(m,int)
    invalid=np.zeros(m,bool); mismatched=quote_bad[1:1+m].copy(); unexpected=np.zeros(m,bool)
    for j in range(2,7):  # ex days strictly after entry and up to, including, exit open
        sl=slice(j,j+m); prev=slice(j-1,j-1+m)
        claim+=units*cash[sl]; units*=1+stock[sl]; affected+=entitled[sl]
        invalid|=bad_record[prev]|bad_span[sl]; mismatched|=quote_bad[sl]; unexpected|=reference_bad[sl]
    reason[unexpected]='reference_conflict';reason[mismatched]='quote_conflict';reason[invalid]='uncertain_entitlement'
    reason[~np.isfinite(raw[:m])]='missing_open'; status[:m]=reason;actions[:m]=affected
    gross[:m]=np.where(reason=='ok',(units*exit_+claim)/entry-1,np.nan)
    return raw,gross,status,actions


def run(rid,actions):
    with recorded(rid,SOURCES,'Development-only gross recognition of ordinary cash, bonus and capitalisation entitlements; no model here') as (out,local,m,log):
        parent=V['model_parent'];pm,m['model_manifest']=sealed(parent);dm,m['data_manifest']=sealed(V['data_parent']);am,m['actions_manifest']=sealed(actions);m['actions_run']=actions
        cache=checked(ROOT/'private_runs'/parent/'factor-panel.npz',pm['private_sha256']['factor-panel.npz'])
        with np.load(cache,allow_pickle=False) as f: date,symbol=f['date'],f['symbol']
        days,_,_,lock=input_sources(); names=set(symbol); checked(STOCK_ZIP,BASE['archive_sha256'])
        if json.loads(LOCK.read_bytes())!=lock or days[-1]!='2024-12-31': raise ValueError('development time lock')
        inventories=[]
        for runid,meta,folder in [(actions,am,CACHE),(V['data_parent'],dm,RAW)]:
            p=checked(ROOT/'evidence'/runid/'sources.json',meta['public_files']['sources.json']);inventories.append((folder,json.loads(p.read_bytes())))
        events=corporate_events(inventories,names)
        save(pd.DataFrame([(s,*ev) for s,rows in events.items() for ev in rows],columns=['symbol','record','ex','cash','stock','validated']),local/'entitlements.csv.gz')
        full=checked(RAW/'daily-source.csv',AC['hf_sha256']);m['secondary_price_sha256']=AC['hf_sha256']
        wanted={s[2:]+'.'+s[:2].upper():s for s in names}; chunks=[]
        for df in pd.read_csv(full,usecols=['code','date','open','close','prev_close'],chunksize=220000):
            sub=df[df.date.between(days[0],days[-1])&df.code.isin(wanted)].copy()
            if len(sub):chunks.append(sub)
        ext=pd.concat(chunks,ignore_index=True);ext['symbol']=ext.code.map(wanted)
        if ext.duplicated(['symbol','date']).any():raise ValueError('duplicate cross-source observation')
        by={s:g.set_index('date')[['open','close','prev_close']].reindex(days).to_numpy() for s,g in ext.groupby('symbol')}
        groups=pd.DataFrame(dict(symbol=symbol,date=date)).groupby('symbol').indices; frames=[]; idx=pd.Index(days);calendar=np.array(days+['9999']*6)
        with ZipFile(STOCK_ZIP) as z:
            paths={name.replace('\\','/').lower():name for name in z.namelist()}
            for s,take in groups.items():
                bars=slice_bars(z.read(paths[f'{s[:2]}/lday/{s}.day']),days); usable=[(d,b) for d,b in bars.items() if b.status()=='usable']
                op=np.full(len(days),np.nan);cl=op.copy(); ii=idx.get_indexer([d for d,_ in usable]);op[ii]=[b.open/100 for _,b in usable];cl[ii]=[b.close/100 for _,b in usable]
                other=by.get(s,np.full((len(days),3),np.nan)); raw,gross,status,act=one_symbol(days,op,cl,other,events.get(s,[])); j=idx.get_indexer(date[take]); pad=np.r_[op,[np.nan]*6]
                frames.append(pd.DataFrame(dict(i=take,symbol=s,date=date[take],entry=calendar[j+1],exit=calendar[j+6],
                                    close=cl[j],entry_open=pad[j+1],exit_open=pad[j+6],raw=raw[j],gross=gross[j],status=status[j],actions=act[j])))
        frame=pd.concat(frames,ignore_index=True).sort_values('i'); assert np.array_equal(frame.date,date) and np.array_equal(frame.symbol,symbol)
        if not np.array_equal(frame.status.eq('ok'),frame.gross.notna()): raise ValueError('label validity')
        save(frame.drop(columns='i'),local/'labels.csv.gz'); frame['year']=frame.date.str[:4];coverage=frame.groupby(['year','status']).size().rename('rows').reset_index()
        save(coverage,out/'coverage.csv'); effect=frame[frame.gross.notna()].groupby('year').agg(scored=('gross','count'),with_action=('actions',lambda x:(x>0).sum())).reset_index();save(effect,out/'actions-by-year.csv')
        m['rows']=len(frame);m['verified']=int(frame.gross.notna().sum());log(f'{len(frame):,} rows, {m["verified"]:,} with verified outcome; {int(effect.with_action.sum()):,} contain a distribution')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--actions',required=True);ap.add_argument('--run-id',required=True);a=ap.parse_args();run(a.run_id,a.actions)
