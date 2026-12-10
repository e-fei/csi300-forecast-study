"""Frozen-weight inference only. Attach answers in the separate historical scoring function."""
import functools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from development_eval import daily_rank
from issue_formal import format_file, positions
from master_data import CFG, archived, features, history, truths
from master_matrix_data import EVID, PLAN, PLAN_FILE, STORE
from master_matrix_fit import SOURCES, atom, digest, job_key, model_for
from master_network import Inputs, predictions


def percentiles(frame,field):
    g=frame.groupby('date',sort=False)[field]; return (g.rank(method='average')-.5)/g.transform('size')


def ledger(path,frame):
    # The temporary name retains the gzip suffix so compression is never implicit.
    tmp=path.with_name('partial-'+path.name); format_file(frame,tmp); tmp.replace(path)


@functools.lru_cache(maxsize=4)
def view_for(root,fold):
    d=root/fold; spec=json.loads((d/'local-meta.json').read_bytes()); p=d/'issue.npz'
    if digest(p)!=spec['issue_sha256']: raise ValueError('issue inputs drift')
    with np.load(p,allow_pickle=False) as z:
        if set(z.files)!={'days','x','eligible','symbols','close'}: raise ValueError('labels forbidden in inference inputs')
        v=Inputs(z['days'],z['x'],z['eligible'],CFG['sequence']); syms=z['symbols']; close=z['close']
    return v,syms,close,spec


def checked_result(root,fold,variant,seed,task):
    k=job_key(fold,variant,seed,task); folder=root/'jobs'/k; m=json.loads((folder/'result.json').read_bytes()); p=folder/'best.pt'
    fm=json.loads((root/fold/'fit-meta.json').read_bytes())
    if (m['status'],m['job'],m['task'],m['variant'],m['seed'],m['fold'],m['weights_sha256'],m['pack_sha256'])!=('success',k,task,variant,seed,fold,digest(p),fm['fit_sha256']): raise ValueError('unsealed checkpoint: '+k)
    from master_network import ROOT
    final=fold=='cutoff'; sources=SOURCES
    if m.get('backend')=='cpu':
        from master_cutoff_cpu import CPU_SOURCES
        if not final or not m['device'].startswith('Mac CPU (') or m['schedule_sha256']!=digest(root/'fixed-epochs.json'):
            raise ValueError('unregistered CPU refit or epoch schedule')
        c=next(c for c in fm['counts'] if c['split']=='fit' and c['task']==task)
        if (m['fit_dates'],m['fit_rows'])!=(c['dates'],c['rows']): raise ValueError('cutoff fit sample counts changed')
        sources=CPU_SOURCES
    elif m.get('backend','cuda')!='cuda' or 'A800' not in m['device']:
        raise ValueError('unknown training backend')
    if m['code_sha256']!={str(s.relative_to(ROOT)):digest(s) for s in sources}: raise ValueError('training source changed')
    curve=m['curve']; b=m['best_epoch']
    if final:
        budget=json.loads((root/'fixed-epochs.json').read_bytes()); assert b==m['fixed_epochs']==len(curve)==budget['epochs'][task][str(seed)]
        if [r['epoch'] for r in curve]!=list(range(1,b+1)) or any(r['validation_mse'] is not None or not np.isfinite(r['train_mse']) or r['train_s']<=0 for r in curve):
            raise ValueError('invalid cutoff training curve')
    else:
        losses=[r['validation_mse'] for r in curve]; assert b==int(np.argmin(losses))+1 and (len(curve)==PLAN['max_epochs'] or len(curve)-b==PLAN['patience'])
    return p,m


def predict_pair(root,fold,variant,seed):
    folder=root/fold/'issued'; folder.mkdir(exist_ok=True); key=f'{variant}-s{seed}'; dest=folder/(key+'.csv.gz'); stamp=folder/(key+'.json')
    parents=[checked_result(root,fold,variant,seed,t) for t in PLAN['tasks']]; weights={m['task']:m['weights_sha256'] for _,m in parents}
    v,syms,close,meta=view_for(root,fold)
    if stamp.exists():
        index=json.loads(stamp.read_bytes()); assert index['weights']==weights and index['sha256']==digest(dest) and index['issue_sha256']==meta['issue_sha256']; return
    models=[]
    for p,m in parents:
        model=model_for(variant,seed,torch.device('cpu')); model.load_state_dict(torch.load(p,weights_only=True,map_location='cpu')); models.append(model.eval())
    b=meta['bounds']; days=np.flatnonzero((v.days>=b['first_test'])&(v.days<=b['last_test'])); chunks=[]
    for i in days:
        chunks.append(pd.DataFrame(predictions(v,i,models,close,syms,CFG)))
    data=pd.concat(chunks,ignore_index=True); data['percentile']=percentiles(data,'rank_score')
    assert len(data)==meta['issued'] and not data.duplicated(['date','symbol']).any() and len(days)==data.date.nunique()
    ii,jj=np.nonzero(v.eligible[days]); np.testing.assert_array_equal(data.date,v.days[days[ii]]); np.testing.assert_array_equal(data.symbol,syms[jj]); np.testing.assert_array_equal(positions(data,'rank_score'),data.rank_position)
    # Rebuild actual frozen outputs after truncating the inference input at three signal closes.
    # Compare with the full-prefix interface, not future label availability.
    for i in (days[0],days[len(days)//2],days[-2]):
        short=Inputs(v.days[:i+1],v.x[:i+1],v.eligible[:i+1],v.seq); replay=pd.DataFrame(predictions(short,i,models,close[:i+1],syms,CFG))
        pd.testing.assert_frame_equal(replay,data.loc[data.date.eq(v.days[i]),replay.columns].reset_index(drop=True),check_exact=True)
    ledger(dest,data); atom(stamp,dict(sha256=digest(dest),weights=weights,issue_sha256=meta['issue_sha256'],issued=len(data),days=len(days),prefix_checks=3))
    print('ISSUED',fold,key,len(data),flush=True)


def load_issued(folder,key):
    p=folder/(key+'.csv.gz'); m=json.loads((folder/(key+'.json')).read_bytes()); assert digest(p)==m['sha256']; return pd.read_csv(p,float_precision='round_trip'),m


def ensemble(root,fold,variant):
    folder=root/fold/'issued'; key=variant+'-ensemble'; ins=[load_issued(folder,f'{variant}-s{s}') for s in PLAN['seeds']]; f=ins[0][0]; ans=f[['date','symbol','close_yuan']].copy(); parents=[m['sha256'] for _,m in ins]
    for d,_ in ins: pd.testing.assert_frame_equal(ans,d[ans.columns],check_exact=True)
    if (folder/(key+'.json')).exists():
        d,m=load_issued(folder,key); assert m['parents']==parents; return d
    ans['predicted_close_t5_yuan']=np.mean([d.predicted_close_t5_yuan for d,_ in ins],axis=0); ans['rank_score']=np.mean([d.percentile for d,_ in ins],axis=0); ans['rank_position']=positions(ans,'rank_score')
    p=folder/(key+'.csv.gz'); ledger(p,ans); atom(folder/(key+'.json'),dict(sha256=digest(p),parents=parents,issued=len(ans))); return ans


def history_scores():
    q=history(); cube,mask=features(q); repair,_=archived(q,cube,mask); rows=[]; epochs={t:{} for t in PLAN['tasks']}; parents={}; nseen=0
    for yr in PLAN['years']:
        fold=str(yr); folder=STORE/fold/'issued'; b=json.loads((STORE/fold/'local-meta.json').read_bytes())['bounds']; actual=truths(q,repair,b['first_test'],b['last_test']); truth=actual[['date','symbol','future_close','gross']]
        for variant in PLAN['variants']:
            ensemble(STORE,fold,variant)
            for seed in [*PLAN['seeds'],'ensemble']:
                key=f'{variant}-'+('ensemble' if seed=='ensemble' else f's{seed}'); frame,m=load_issued(folder,key); parents[f'{fold}/{key}']=m['sha256']
                f=frame.merge(truth,on=['date','symbol'],how='outer',validate='one_to_one',indicator=True); assert f._merge.eq('both').all(); good=f.future_close.notna(); ok=f.gross.notna(); assert not f.loc[f.date.eq(b['last_test']),['future_close','gross']].notna().any().any()
                ic=daily_rank(f.loc[ok,['date','rank_score','gross']].rename(columns={'rank_score':'score','gross':'actual'}),CFG['rank_min_names']).dropna()
                rows.append(dict(year=yr,variant=variant,seed=seed,issued=len(f),price_scored=int(good.sum()),rank_scored=int(ok.sum()),rank_days=len(ic),mae_yuan=(f.loc[good,'predicted_close_t5_yuan']-f.loc[good,'future_close']).abs().mean(),unchanged_mae_yuan=(f.loc[good,'close_yuan']-f.loc[good,'future_close']).abs().mean(),mean_daily_rank_ic=ic.mean()))
                if seed!='ensemble':
                    for t in PLAN['tasks']:
                        _,job=checked_result(STORE,fold,variant,seed,t); nseen+=1
                        if variant=='full': epochs[t].setdefault(str(seed),[]).append(job['best_epoch'])
    assert nseen==120 and len(rows)==72
    from master_cutoff_data import FINAL
    table=EVID/'history-scores.csv'; format_file(pd.DataFrame(rows),table)
    budgets={t:{s:int(np.median(a)) for s,a in entries.items()} for t,entries in epochs.items()}; assert all(len(a)==3 for d in epochs.values() for a in d.values())
    atom(EVID/'historical-seal.json',dict(status='success',weights_checked=nseen,scored_rows=len(rows),forecasts=parents,history_scores_sha256=digest(table),plan_sha256=digest(PLAN_FILE)))
    atom(FINAL/'fixed-epochs.json',dict(epochs=budgets,source_epochs=epochs,history_seal_sha256=digest(EVID/'historical-seal.json'),plan_sha256=digest(PLAN_FILE))); print('HISTORICAL MATRIX SEALED',flush=True)
