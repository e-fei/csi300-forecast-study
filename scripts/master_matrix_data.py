"""Build bounded anonymous training packs and separate local, label-free inference packs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from account_common import ROOT, sha, write_json
from master_data import CFG, archived, features, history, standardized, truths

PLAN_FILE = ROOT/'configs/master-matrix-v1.json'
PLAN = json.loads(PLAN_FILE.read_bytes())
STORE = ROOT/'private_runs'/PLAN['run_id']
EVID = ROOT/'evidence'/PLAN['run_id']


def boundaries(days, year):
    y = int(year); previous = str(y-1); test = str(y)
    q3 = [d for d in days if d.startswith(previous+'-09')]
    q4 = [d for d in days if previous+'-10' <= d < test]
    hold = [d for d in days if d.startswith(test+'-')]
    return dict(first_train=CFG['first_train'], fit_end=str(q3[-1]), first_valid=str(q4[0]),
                valid_end=str(q4[-1]), first_test=str(hold[0]), last_test=str(hold[-1]))


def scaler(q, cube, mask, end):
    last = list(q.days).index(end) - max(CFG['price_horizon'], CFG['rank_exit'])
    selected = (q.days >= CFG['first_train']) & (q.days <= q.days[last]); a = cube[selected][mask[selected]]
    if not len(a) or not np.isfinite(a).all(): raise ValueError('invalid scaler inputs')
    sd = a.std(axis=0, dtype=np.float64); sd[sd == 0] = 1
    return a.mean(axis=0, dtype=np.float64).astype(np.float32), sd.astype(np.float32), str(q.days[last]), len(a)


def targets(q, norm, mask, blocks, make_truth):
    stop = list(q.days).index(blocks[-1][2])+1; y = np.full((stop, len(q.symbols), 2), np.nan, np.float32); counts = []
    for split, first, end in blocks:
        f = make_truth(first, end); i=np.searchsorted(q.days,f.date); j=np.searchsorted(q.symbols,f.symbol)
        np.testing.assert_array_equal(q.symbols[j], f.symbol); np.testing.assert_array_equal(q.days[i], f.date)
        if not mask[i,j].all() or f.duplicated(['date','symbol']).any(): raise ValueError('label key outside signal roster')
        y[i,j,0] = f.price_y * CFG['price_training_units_per_return']; good=f.gross.notna(); groups=f[good].groupby('date').gross
        y[i[good],j[good],1] = (groups.rank(method='average')-.5)/groups.transform('size')-.5
        for name, value, endpoint in [('price','price_y','price_date'),('ranking','gross','exit')]:
            valid=f.loc[f[value].notna()]; last_answer=str(valid[endpoint].max())
            if not first <= last_answer <= end: raise ValueError('unrealized target in '+split)
            counts.append(dict(split=split,task=name,dates=valid.date.nunique(),rows=len(valid),last_signal=valid.date.max(),last_answer=last_answer))
    keep=mask[:stop].any(axis=0)
    return dict(days=q.days[:stop],x=norm[:stop,keep],eligible=mask[:stop,keep],y=y[:,keep],config_sha256=PLAN['base_sha256']), counts


def emit_hist():
    if sha(ROOT/'configs/master-history-v1.json')!=PLAN['base_sha256']: raise ValueError('historical base changed')
    STORE.mkdir(exist_ok=True,parents=True); EVID.mkdir(exist_ok=True,parents=True)
    q=history(); cube,mask=features(q); repaired,keys=archived(q,cube,mask)
    for year in PLAN['years']:
        path=STORE/str(year); path.mkdir(exist_ok=True); b=boundaries(q.days,year)
        mu,sd,sc_end,sc_n=scaler(q,cube,mask,b['fit_end']); x=standardized(cube,mu,sd)
        blocks=[('fit',b['first_train'],b['fit_end']),('validation',b['first_valid'],b['valid_end'])]
        args,counts=targets(q,x,mask,blocks,lambda lo,hi:truths(q,repaired,lo,hi)); saved=path/'fit.npz'
        if year==2024:
            original=ROOT/'private_runs/master-history-20261129-a/a800-fit-input.npz'
            if sha(original)!=PLAN['reference_fit_2024_sha256']: raise ValueError('original timing input drift')
            with np.load(original,allow_pickle=False) as z:
                for k, v in args.items(): np.testing.assert_array_equal(z[k],v)
            if not saved.exists(): saved.hardlink_to(original)
        elif not saved.exists(): np.savez_compressed(saved,**args)
        with np.load(saved,allow_pickle=False) as z:
            for k,v in args.items(): np.testing.assert_array_equal(z[k],v)
        p=np.flatnonzero((q.days>=b['first_test'])&(q.days<=b['last_test'])); sl=slice(p[0]-CFG['sequence']+1,p[-1]+1)
        if not (path/'issue.npz').exists():
            np.savez_compressed(path/'issue.npz',days=q.days[sl],symbols=q.symbols,x=x[sl],eligible=mask[sl],close=q.stock[sl,:,3])
        wanted=keys.loc[keys.date.between(b['first_test'],b['last_test'])]
        if int(mask[p].sum())!=len(wanted): raise ValueError('incomplete historical roster')
        meta=dict(fold=str(year),bounds=b,fit_sha256=sha(saved),plan_sha256=sha(PLAN_FILE),counts=counts,scaler_last_signal=sc_end,scaler_rows=sc_n)
        write_json(path/'fit-meta.json',meta); write_json(path/'local-meta.json',dict(**meta,issue_sha256=sha(path/'issue.npz'),issued=len(wanted)))
        print(year,counts,flush=True)


if __name__=='__main__':
    emit_hist()
