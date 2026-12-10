"""One GPU, one task lane; anonymous bounded packs only. Each completed job is immutable."""
import argparse
import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from master_network import ROOT, Inputs, make_model, one_epoch, split_dates

PLAN_FILE=ROOT/'configs/master-matrix-v1.json'; PLAN=json.loads(PLAN_FILE.read_bytes()); BASE_FILE=ROOT/'configs/master-history-v1.json'
BASE=json.loads(BASE_FILE.read_bytes()); SOURCES=(Path(__file__), ROOT/'scripts/master_network.py', ROOT/'third_party/master/master_core.py', BASE_FILE, PLAN_FILE)


def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def utc(): return datetime.now(timezone.utc).isoformat(timespec='seconds')


def atom(path,obj):
    tmp=path.with_suffix('.partial'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); tmp.replace(path)


class UnitGate(nn.Module):
    def __init__(self,n): super().__init__(); self.n=n
    def forward(self,x): return x.new_ones((x.shape[0],self.n))


class SelfAttentionOnly(nn.Module):
    def __init__(self,layer):
        super().__init__(); self.block=layer

    def forward(self,x):
        b=self.block; x=b.norm1(x); v=b.vtrans(x); parts=v.chunk(b.nhead,dim=-1)
        # A one-key softmax equals one. Preserve one dropout draw per stock, time and head.
        vv=torch.cat([h*b.attn_dropout[i](torch.ones_like(h[...,:1])) for i,h in enumerate(parts)],dim=-1)
        z=b.norm2(x+vv); return z+b.ffn(z)


def model_for(variant,seed,device):
    if variant not in PLAN['variants'] or seed not in PLAN['seeds']: raise ValueError('unregistered variant/seed')
    m=make_model(dict(BASE,seed=seed),PLAN['width'],device)
    if variant in ('no_market','neither'): m.feature_gate=UnitGate(BASE['stock_features'])
    if variant in ('no_peers','neither'): m.layers[3]=SelfAttentionOnly(m.layers[3])
    return m


def job_key(fold,variant,seed,task): return f'{fold}-{variant}-s{seed}-{task}'


def read_pack(root,fold,final=False):
    p=root/fold; meta=json.loads((p/'fit-meta.json').read_bytes()); pack=p/'fit.npz'
    if (meta['fold'],meta['fit_sha256'],meta['plan_sha256'])!=(fold,digest(pack),digest(PLAN_FILE)): raise ValueError('pack/meta mismatch')
    with np.load(pack,allow_pickle=False) as z:
        if set(z.files)!={'days','eligible','x','y','config_sha256'} or z['config_sha256'].item()!=PLAN['base_sha256']: raise ValueError('unregistered pack layout')
        days=z['days']; x=z['x']; active=z['eligible']; y=z['y']
    if not np.all(days[1:]>days[:-1]) or len(days)!=len(x) or x.shape[:2]!=active.shape or y.shape!=(*active.shape,2) or np.isfinite(y[~active]).any(): raise ValueError('misaligned fit arrays')
    b=meta['bounds']; last=b['fit_end'] if final else b['valid_end']
    if days[-1]!=last or (last!='2025-10-10' if final else not last.startswith(str(int(fold)-1))): raise ValueError('future input in fit pack')
    if not final and not b['fit_end']<b['first_valid']<=b['valid_end']<b['first_test']: raise ValueError('overlapping splits')
    for c in meta['counts']:
        limit=b['fit_end'] if c['split']=='fit' else b['valid_end']
        if c['last_answer']>limit or c['last_signal']>=c['last_answer']: raise ValueError('immature labels')
    return meta,Inputs(days,x,active,BASE['sequence']),y


def fit_job(root,out,fold,variant,seed,task,loaded,env,epochs=None):
    meta,v,ys=loaded; y=ys[:,:,PLAN['tasks'].index(task)]; key=job_key(fold,variant,seed,task); folder=out/key
    weight=folder/'best.pt'; result=folder/'result.json'; cfg=dict(BASE,**meta['bounds']); final=epochs is not None
    spec=dict(job=key,fold=fold,variant=variant,seed=seed,task=task,pack_sha256=meta['fit_sha256'],code_sha256=env['code_sha256'],fixed_epochs=epochs)
    if result.exists():
        d=json.loads(result.read_bytes())
        if not all(d[k]==value for k,value in spec.items()) or d['status']!='success' or digest(weight)!=d['weights_sha256']: raise ValueError('completed job drift '+key)
        return
    folder.mkdir(parents=True,exist_ok=True)
    if final:
        tr=np.flatnonzero(np.isfinite(y).any(axis=1)&(v.days>=cfg['first_train'])); va=[]; limit=epochs
        if not 1<=limit<=PLAN['max_epochs']: raise ValueError('invalid fixed refit budget')
    else:
        tr,va=split_dates(v,y,cfg); limit=PLAN['max_epochs']
    for name,ids in [('fit',tr),('validation',va)]:
        if final and name=='validation': continue
        c=next(c for c in meta['counts'] if c['split']==name and c['task']==task)
        if (len(ids),int(np.isfinite(y[ids]).sum()))!=(c['dates'],c['rows']): raise ValueError('label count mismatch')
    device=torch.device('cuda:0'); torch.cuda.reset_peak_memory_stats(device); m=model_for(variant,seed,device)
    opt=torch.optim.Adam(m.parameters(),lr=PLAN['lr']); rng=np.random.default_rng(seed); best=float('inf'); be=0; curves=[]; start=utc()
    print('START',start,key,flush=True)
    for e in range(1,limit+1):
        a,t=one_epoch(m,v,y,rng.permutation(tr),device,opt); vloss,vt=(None,0.) if final else one_epoch(m,v,y,va,device)
        if (final and e==limit) or (not final and vloss<best):
            best=vloss; be=e; partial=folder/'best.partial'; torch.save(m.state_dict(),partial); partial.replace(weight)
        curves.append(dict(epoch=e,train_mse=a,train_s=t,validation_mse=vloss,validation_s=vt)); print('EPOCH',utc(),key,e,'of',limit,flush=True)
        if not final and e-be>=PLAN['patience']: break
    # Round-trip the chosen checkpoint on the exact first eligible cross-section.
    frozen=model_for(variant,seed,device); frozen.load_state_dict(torch.load(weight,map_location=device,weights_only=True)); frozen.eval()
    with torch.inference_mode():
        _,probe=v.day(int(tr[0])); pred=frozen(probe.to(device)); assert torch.isfinite(pred).all()
    atom(result,dict(**spec,status='success',start_utc=start,end_utc=utc(),device=env['device'],torch=env['torch'],best_epoch=be,curve=curves,weights_sha256=digest(weight),max_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20)); print('DONE',utc(),key,be,flush=True)


def run(task,final=False,folds=None):
    if digest(BASE_FILE)!=PLAN['base_sha256'] or digest(SOURCES[2])!=BASE['core_sha256']: raise ValueError('base/core drift')
    gpu=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not re.fullmatch(r'GPU-[A-Fa-f0-9-]+',gpu) or torch.cuda.device_count()!=1 or 'A800' not in torch.cuda.get_device_name(0) or os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8': raise RuntimeError('single authorized A800 required')
    torch.use_deterministic_algorithms(True); rid=PLAN['final_id'] if final else PLAN['run_id']; root=ROOT/'private_runs'/rid; out=root/'jobs'; out.mkdir(exist_ok=True,parents=True)
    import fcntl
    with (root/(task+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); start=utc(); tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); log=root/f'gpu-{task}-{tag}.csv'
        info=dict(run_id=rid,task=task,start_utc=start,device=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=str(torch.version.cuda),numpy=np.__version__,code_sha256={str(p.relative_to(ROOT)):digest(p) for p in SOURCES})
        with log.open('x') as f:
            proc=subprocess.Popen(['nvidia-smi','-i',gpu,'--query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,driver_version','--format=csv','-l','5'],stdout=f)
            try:
                if final:
                    budget=json.loads((root/'fixed-epochs.json').read_bytes()); rounds=budget['epochs']; loaded=read_pack(root,'cutoff',True)
                    if budget['plan_sha256']!=digest(PLAN_FILE): raise ValueError('final budget parent changed')
                    for seed in PLAN['seeds']: fit_job(root,out,'cutoff','full',seed,task,loaded,info,rounds[task][str(seed)])
                else:
                    selected=[str(y) for y in PLAN['years'] if not folds or str(y) in folds]
                    cache={fold:read_pack(root,fold) for fold in selected}
                    for variant in PLAN['variants']:
                        for fold,loaded in cache.items():
                            for seed in PLAN['seeds']:
                                fit_job(root,out,fold,variant,seed,task,loaded,info)
                                if proc.poll() is not None: raise RuntimeError('GPU telemetry exited')
                info['status']='success'
            finally:
                proc.terminate(); proc.wait(); f.flush(); info.update(end_utc=utc(),telemetry=log.name,telemetry_sha256=digest(log)); atom(root/f'lane-{task}-{tag}.json',info)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--task',choices=PLAN['tasks'],required=True); ap.add_argument('--final',action='store_true'); ap.add_argument('--fold',action='append',choices=[str(y) for y in PLAN['years']]); a=ap.parse_args()
    if a.final and a.fold: ap.error('--final and --fold are exclusive')
    run(a.task,a.final,a.fold)
