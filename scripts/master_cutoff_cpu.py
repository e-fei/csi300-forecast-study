"""Fit the fixed cutoff models on Mac CPU; never load formal-period features or answers."""
import argparse
import fcntl
import json
import os
import platform
import resource
from pathlib import Path

import numpy as np
import torch

from master_matrix_fit import (BASE, BASE_FILE, PLAN, PLAN_FILE, ROOT, SOURCES, atom,
                               digest, job_key, model_for, one_epoch, read_pack, utc)

CPU_SOURCES = (*SOURCES, Path(__file__).resolve())
DEVICE = 'Mac CPU (' + platform.machine() + ')'
THREADS = 4


def load_schedule(root, hist):
    budget = json.loads((root/'fixed-epochs.json').read_bytes())
    seal = json.loads((hist/'historical-seal.json').read_bytes())
    if not (seal['status'] == 'success' and seal['weights_checked'] == 120 and
            seal['scored_rows'] == len(seal['forecasts']) == 72 and
            seal['plan_sha256'] == budget['plan_sha256'] == digest(PLAN_FILE) and
            budget['history_seal_sha256'] == digest(hist/'historical-seal.json') and
            seal['history_scores_sha256'] == digest(hist/'history-scores.csv') and
            digest(BASE_FILE) == PLAN['base_sha256'] and digest(SOURCES[2]) == BASE['core_sha256']):
        raise ValueError('historical seal or frozen plan changed')
    for t in PLAN['tasks']:
        for s in map(str, PLAN['seeds']):
            earlier = budget['source_epochs'][t][s]
            if len(earlier) != 3 or sorted(earlier)[1] != budget['epochs'][t][s] or not all(1 <= e <= PLAN['max_epochs'] for e in earlier):
                raise ValueError('invalid historical epoch selection')
    return budget['epochs']


def fit(task):
    if platform.system() != 'Darwin':
        raise RuntimeError('this backend is registered only for a Mac CPU')
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device('cpu')
    root = ROOT/'private_runs'/PLAN['final_id']
    evidence = ROOT/'evidence'/PLAN['final_id']
    hist = ROOT/'evidence'/PLAN['run_id']
    rounds = load_schedule(root, hist)[task]
    paths = {str(p.relative_to(ROOT)): digest(p) for p in CPU_SOURCES}
    historical = ROOT/'private_runs'/PLAN['run_id']/'jobs'/job_key('2024','full',0,task)/'result.json'
    if json.loads(historical.read_bytes())['code_sha256'] != {str(p.relative_to(ROOT)): paths[str(p.relative_to(ROOT))] for p in SOURCES}:
        raise ValueError('shared fit code differs from historical jobs')
    with (root/(task+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta, view, labels = read_pack(root, 'cutoff', final=True)
        y = labels[:,:,PLAN['tasks'].index(task)]
        days = np.flatnonzero(np.isfinite(y).any(axis=1) & (view.days >= meta['bounds']['first_train']))
        count = next(c for c in meta['counts'] if c['split']=='fit' and c['task']==task)
        if (len(days), int(np.isfinite(y[days]).sum()), view.days[days[-1]]) != (count['dates'], count['rows'], count['last_signal']):
            raise ValueError('cutoff training dates or row count changed')
        def progress(status, seed, epoch, **more):
            atom(evidence/f'cpu-{task}.json', dict(run_id=PLAN['final_id'],backend='cpu',task=task,status=status,
                 updated_utc=utc(),seed=seed,epoch=epoch,fixed_epochs=rounds[str(seed)],**more))
        for seed in PLAN['seeds']:
            key = job_key('cutoff','full',seed,task)
            n = rounds[str(seed)]
            folder = root/'jobs'/key
            folder.mkdir(parents=True, exist_ok=True)
            dest, result = folder/'best.pt', folder/'result.json'
            spec = dict(job=key,fold='cutoff',variant='full',task=task,seed=seed,backend='cpu',device=DEVICE,
                        fixed_epochs=n,pack_sha256=meta['fit_sha256'],code_sha256=paths,
                        schedule_sha256=digest(root/'fixed-epochs.json'))
            if result.exists():
                old = json.loads(result.read_bytes())
                if any(old.get(k)!=v for k,v in spec.items()) or old['status']!='success' or old['weights_sha256']!=digest(dest):
                    raise ValueError('existing checkpoint does not match: '+key)
                continue
            model = model_for('full',seed,device)
            opt = torch.optim.Adam(model.parameters(),lr=PLAN['lr'])
            rng = np.random.default_rng(seed)
            curve = []
            start = utc()
            print('START',start,key,DEVICE,flush=True)
            progress('training',seed,0,start_utc=start)
            for epoch in range(1,n+1):
                before = os.times()
                loss, elapsed = one_epoch(model,view,y,rng.permutation(days),device,opt)
                after = os.times()
                stamp = utc()
                curve.append(dict(epoch=epoch,train_mse=loss,train_s=elapsed,validation_mse=None,validation_s=0.,
                                  end_utc=stamp,process_cpu_s=after.user+after.system-before.user-before.system))
                print('EPOCH',stamp,key,epoch,'of',n,round(elapsed,2),'s',flush=True)
                progress('training',seed,epoch,start_utc=start,last_epoch_s=elapsed)
            tmp = folder/'best.partial'
            torch.save(model.state_dict(),tmp)
            tmp.replace(dest)
            frozen = model_for('full',seed,device)
            frozen.load_state_dict(torch.load(dest,map_location=device,weights_only=True))
            frozen.eval(); model.eval()
            with torch.inference_mode():
                _, x = view.day(int(days[0])); pred = frozen(x)
                if not torch.isfinite(pred).all(): raise ValueError('non-finite checkpoint')
                torch.testing.assert_close(pred, model(x), rtol=0, atol=0)
            atom(result,dict(**spec,status='success',start_utc=start,end_utc=utc(),torch=str(torch.__version__),
                 numpy=np.__version__,os_version=platform.mac_ver()[0],threads=THREADS,fit_dates=len(days),fit_rows=count['rows'],
                 best_epoch=n,curve=curve,weights_sha256=digest(dest),process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20))
            print('DONE',utc(),key,flush=True)
        progress('complete',seed,rounds[str(seed)])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',required=True,choices=PLAN['tasks'])
    fit(parser.parse_args().task)
