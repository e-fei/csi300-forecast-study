"""Time the registered one-card, full-width training/validation workload. No test set or scoring."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from master_network import ROOT, Inputs, make_model, one_epoch, split_dates


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def benchmark(a):
    started=time.perf_counter(); beginning=utc(); gpu=os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not re.fullmatch(r'GPU-[0-9a-fA-F-]+', gpu) or not torch.cuda.is_available() or torch.cuda.device_count()!=1 or 'A800' not in torch.cuda.get_device_name(0):
        raise ValueError('bind a single authorized A800 by its full GPU UUID; CPU fallback is not a benchmark')
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,72}', a.run_id):
        raise ValueError('invalid run ID')
    conf=ROOT/'configs/master-history-v1.json'; cfg=json.loads(conf.read_bytes()); params=cfg['a800_timing']
    if digest(a.input)!=a.input_sha256 or digest(ROOT/'third_party/master/master_core.py')!=cfg['core_sha256']:
        raise ValueError('timing pack or model source checksum mismatch')
    with np.load(a.input,allow_pickle=False) as z:
        if z['config_sha256'].item()!=digest(conf): raise ValueError('timing config mismatch')
        view=Inputs(z['days'], z['x'], z['eligible'], cfg['sequence']); y=z['y'][:,:,('price','ranking').index(a.task)]
    dates, valid=split_dates(view,y,cfg); device=torch.device('cuda:0')
    folder=ROOT/'private_runs'/a.run_id; folder.mkdir(exist_ok=False,parents=True)
    path=folder/'summary.json'; telemetry=folder/'gpu.csv'
    status=dict(run_id=a.run_id,status='running',start_utc=beginning,task=a.task,seed=cfg['seed'],
                device=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=str(torch.version.cuda),numpy=np.__version__,
                input_sha256=a.input_sha256,config_sha256=digest(conf),training_source_sha256=digest(ROOT/'scripts/master_network.py'),
                benchmark_source_sha256=digest(Path(__file__)),train_dates=len(dates),validation_dates=len(valid),
                last_available_day=str(view.days[-1]),epochs=[])
    def update(): path.write_text(json.dumps(status,indent=2)+'\n')
    update()
    with telemetry.open('w') as f:
        proc=subprocess.Popen(['nvidia-smi','-i',gpu,'--query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,driver_version',
                               '--format=csv','-l','2'],stdout=f)
        try:
            if os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
                raise ValueError('set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
            torch.use_deterministic_algorithms(True)
            model=make_model(cfg,params['width'],device); opt=torch.optim.Adam(model.parameters(),lr=params['lr'])
            rng=np.random.default_rng(cfg['seed']); torch.cuda.synchronize(); status['cold_start_s']=time.perf_counter()-started
            for e in range(1,1+params['warmup_epochs']+params['timed_epochs']):
                torch.cuda.reset_peak_memory_stats(device)
                _, t=one_epoch(model,view,y,rng.permutation(dates),device,opt); _, v=one_epoch(model,view,y,valid,device)
                if proc.poll() is not None: raise RuntimeError('GPU telemetry stopped')
                row=dict(epoch=e,phase='warmup' if e<=params['warmup_epochs'] else 'timed',train_s=t,validation_s=v,
                         max_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,max_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20)
                status['epochs'].append(row); update(); print(a.run_id,utc(),row,flush=True)
            status['status']='success'
        except BaseException:
            status['status']='failed'; raise
        finally:
            proc.terminate(); proc.wait(); f.flush(); status.update(end_utc=utc(),total_s=time.perf_counter()-started,gpu_csv_sha256=digest(telemetry)); update()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',type=Path,required=True); p.add_argument('--input-sha256',required=True)
    p.add_argument('--task',choices=('price','ranking'),default='price'); p.add_argument('--run-id',required=True); benchmark(p.parse_args())
