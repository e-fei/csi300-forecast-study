"""Prepare cutoff-only training locally; build the formal inference view in a separate call."""
import argparse
import json
from zipfile import ZipFile

import numpy as np

from account_common import ROOT, sha, write_json
from build_lightgbm_labels import checked
from development_panel import FEATURES, aligned, slice_bars
from fetch_model_history import BASE, STOCK_ZIP
from master_data import CFG, COLS, Quotes, features, standardized
from master_matrix_data import PLAN, PLAN_FILE, scaler, targets
from train_cutoff_candidates import CUTOFF, build, calendars, mature

FINAL=ROOT/'private_runs'/PLAN['final_id']; EFINAL=ROOT/'evidence'/PLAN['final_id']


def from_roster(days,roster):
    syms=np.array(sorted(set().union(*roster.values()))); days=np.array(days); mask=np.zeros((len(days),len(syms)),bool)
    for i,day in enumerate(days):
        if day in roster: mask[i]=np.isin(syms,list(roster[day]))
    raw=np.empty((*mask.shape,len(COLS)),np.float64)
    with ZipFile(checked(STOCK_ZIP,BASE['archive_sha256'])) as z:
        names={n.replace('\\','/').lower():n for n in z.namelist()}
        def bars(s): return aligned(slice_bars(z.read(names[f'{s[:2]}/lday/{s}.day']),days),days)
        for j,s in enumerate(syms): raw[:,j,:]=bars(s)[COLS].to_numpy()
        idx=bars(BASE['price_index']).close.to_numpy()
    return Quotes(days,syms,raw,idx,mask)


def cutoff():
    folder=FINAL/'cutoff'; folder.mkdir(exist_ok=True,parents=True); EFINAL.mkdir(exist_ok=True,parents=True)
    f,dc=build({},lambda t:print(t,flush=True)); _,days,active,_=calendars()
    if dc!=days or days[-1]!=CUTOFF: raise ValueError('training boundary changed')
    q=from_roster(days,{d:active[d[:7]] for d in days if d[:7] in active}); cube,mask=features(q); i,j=np.nonzero(mask)
    np.testing.assert_array_equal(q.days[i],f.date); np.testing.assert_array_equal(q.symbols[j],f.symbol); np.testing.assert_array_equal(cube[i,j],f[FEATURES].to_numpy())
    for h,target,end in [(5,'price_y','price_date'),(6,'gross','exit')]:
        if not mature(f,days,h,target,end,cutoff=CUTOFF).equals(f[target].notna()): raise ValueError('unknown future answer')
    mu,sd,sc_end,n=scaler(q,cube,mask,CUTOFF); norm=standardized(cube,mu,sd)
    args,counts=targets(q,norm,mask,[('fit',CFG['first_train'],CUTOFF)],lambda a,b:f)
    # The final five signal dates can contribute labels for earlier signals but have no
    # matured labels of their own. Do not transfer any such unused features or roster.
    last=max(c['last_signal'] for c in counts); unused=args['days']>last
    if np.isfinite(args['y'][unused]).any(): raise ValueError('would erase a trainable signal')
    args['x'][unused]=0; args['eligible'][unused]=False
    pack=folder/'fit.npz'
    if not pack.exists(): np.savez_compressed(pack,**args)
    with np.load(pack,allow_pickle=False) as z:
        for k,v in args.items():np.testing.assert_array_equal(z[k],v)
    meta=dict(fold='cutoff',bounds=dict(first_train=CFG['first_train'],fit_end=CUTOFF),plan_sha256=sha(PLAN_FILE),fit_sha256=sha(pack),counts=counts,
              scaler_last_signal=sc_end,scaler_rows=n,last_nonzero_feature_day=last)
    write_json(folder/'fit-meta.json',meta); write_json(folder/'scaler.json',dict(mean=mu.tolist(),scale=sd.tolist(),features=FEATURES,cutoff=CUTOFF))
    print(meta,flush=True)


def formal_view():
    from formal_members import F, inventory, main_names, members, read
    from stage_formal_inputs import formal_calendar
    cal=formal_calendar(); inv=inventory(); roster,_=members(cal,inv,full=True)
    bridge=[r['day'] for r in read(inv,'calendar-bridge.json')['rows']]; assert bridge[-1]==cal[0]==CUTOFF
    q=from_roster(bridge[:-1]+cal,{d:main_names(roster[d]) for d in cal}); cube,mask=features(q)
    sc=json.loads((FINAL/'cutoff/scaler.json').read_bytes()); assert sc['cutoff']==CUTOFF and sc['features']==FEATURES
    x=standardized(cube,np.array(sc['mean'],np.float32),np.array(sc['scale'],np.float32)); first=list(q.days).index(cal[0]); sl=slice(first-CFG['sequence']+1,None)
    folder=FINAL/'cutoff'; pack=folder/'issue.npz'
    if not pack.exists(): np.savez_compressed(pack,days=q.days[sl],symbols=q.symbols,x=x[sl],eligible=mask[sl],close=q.stock[sl,:,3])
    with np.load(pack,allow_pickle=False) as z:
        for k,v in dict(days=q.days[sl],symbols=q.symbols,x=x[sl],eligible=mask[sl],close=q.stock[sl,:,3]).items():np.testing.assert_array_equal(z[k],v)
    write_json(folder/'local-meta.json',dict(bounds=dict(first_test=cal[0],last_test=cal[-1]),issue_sha256=sha(pack),issued=int(mask[first:].sum()),scaler_sha256=sha(folder/'scaler.json')))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('mode',choices=['cutoff','issue']); mode=a.parse_args().mode
    (cutoff if mode=='cutoff' else formal_view)()
