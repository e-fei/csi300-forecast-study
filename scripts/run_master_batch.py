"""One resumable coursework batch. No scheduler, no system changes, no GPU jobs until historical seal."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from master_cutoff_data import EFINAL, FINAL
from master_matrix_data import EVID, PLAN, STORE
from master_matrix_fit import atom, digest, utc


def wait_for_cpu():
    rounds=json.loads((FINAL/'fixed-epochs.json').read_bytes())['epochs']; changed=None; moved=time.monotonic()
    while True:
        lanes={}; complete=epochs=0
        for task in PLAN['tasks']:
            receipt=EFINAL/f'cpu-{task}.json'; lane=json.loads(receipt.read_bytes()) if receipt.exists() else {}
            fitted={s for s in PLAN['seeds'] if (FINAL/'jobs'/f'cutoff-full-s{s}-{task}'/'result.json').is_file()}
            used=sum(rounds[task][str(s)] for s in fitted); active=lane.get('seed')
            if active is not None and active not in fitted: used+=lane['epoch']
            lanes[task]=dict(complete=len(fitted),accounted_epochs=used,current=lane)
            complete+=len(fitted); epochs+=used
            if len(fitted)<len(PLAN['seeds']):
                with (FINAL/(task+'.lock')).open('a') as lock:
                    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError: pass
                    else:
                        if not all((FINAL/'jobs'/f'cutoff-full-s{s}-{task}'/'result.json').is_file() for s in PLAN['seeds']):
                            raise RuntimeError('CPU lane not running: '+task)
        atom(EFINAL/'progress.json',dict(run_id=PLAN['final_id'],backend='cpu',updated_utc=utc(),expected=10,complete=complete,
             epochs=epochs,total_epochs=sum(sum(t.values()) for t in rounds.values()),lanes=lanes))
        if changed!=(complete,epochs):
            changed=(complete,epochs); moved=time.monotonic(); print(utc(),complete,'/10 CPU fits;',epochs,'epochs',flush=True)
        if complete==10: return
        if time.monotonic()-moved>30*60: raise TimeoutError('CPU lane has not completed an epoch in 30 minutes')
        time.sleep(10)


def work(host=None, local_only=False, finish_cpu=False):
    from master_asof_audit import run as audit_asof
    from master_cutoff_pipeline import launch
    from master_history_pipeline import collect
    from master_history_account import accounts
    from master_matrix_audit import audit
    from master_matrix_figures import accounts as plot_accounts, audit_formal_device, audit_gpu, historic
    from master_matrix_sync import pull
    path=EVID/'batch.json'
    if local_only and not all(p.is_file() for p in (EVID/'historical-seal.json', FINAL/'fixed-epochs.json', EFINAL/'result.json')):
        raise ValueError('local verification needs sealed historical and formal results; no task was started')
    if finish_cpu and not all(p.is_file() for p in (EVID/'historical-seal.json', FINAL/'fixed-epochs.json', EVID/'asof-audit.json')):
        raise ValueError('CPU continuation requires completed historical fit and audit')
    with (STORE/'batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def status(stage,**kw): atom(path,dict(run_id=PLAN['run_id'],stage=stage,updated_utc=utc(),**kw))
        try:
            if not ((EVID/'historical-seal.json').exists() and (FINAL/'fixed-epochs.json').exists()):
                status('historical collection and local inference'); collect(host)
            if not (EFINAL/'result.json').exists():
                if finish_cpu:
                    from master_formal_results import formal_issue, formal_score
                    status('cutoff fits on Mac CPU'); wait_for_cpu()
                    if not (EFINAL/'forecasts-seal.json').exists():
                        status('frozen formal inference'); formal_issue()
                    status('formal scoring and independent account reconciliation'); formal_score()
                else:
                    status('cutoff refit, frozen formal inference and account reconciliation'); launch(host)
            status('independent checks and evidence output')
            if not local_only and not finish_cpu:
                pull(host,telemetry=True); pull(host,final=True,telemetry=True)
            if not finish_cpu:
                audit(PLAN['years']); accounts(PLAN['years']); historic(); audit_gpu(EVID); audit_asof([str(y) for y in PLAN['years']])
            plot_accounts(); audit_formal_device(); audit_asof(['cutoff'])
            out=json.loads((EFINAL/'result.json').read_bytes()); assert out['status']=='success' and out['reconciled_closes']==504 and out['max_nav_difference_cent']==0
            assert all(digest(FINAL/name)==value for name,value in out['private_files'].items())
            assert digest(EFINAL/'forecasts-seal.json')==out['forecasts_seal_sha256'] and digest(EFINAL/'reconciliation.csv')==out['reconciliation_sha256']
            status('complete',historical_seal_sha256=digest(EVID/'historical-seal.json'),formal_result_sha256=digest(EFINAL/'result.json'),
                   historical_asof_sha256=digest(EVID/'asof-audit.json'),formal_asof_sha256=digest(EFINAL/'asof-audit.json'))
        except Exception as exc:
            # Full diagnostic stays private. Public progress does not contain host or login details.
            status('needs attention',reason=type(exc).__name__); raise


def start(host):
    if (EVID/'batch.json').exists() and json.loads((EVID/'batch.json').read_bytes()).get('stage')=='complete':
        print('This batch is already complete.');return
    with (STORE/'batch.lock').open('a') as check:
        try: fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: print('This batch is already running.');return
    env=os.environ.copy();env['PYTHONUNBUFFERED']='1';os.umask(0o077)
    with (STORE/'batch-private.log').open('ab') as log:
        child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),host,'--worker'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,close_fds=True,start_new_session=True,env=env)
        print('Started one-shot batch, local PID:',child.pid,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('ssh_host',nargs='?');mode=ap.add_mutually_exclusive_group();mode.add_argument('--worker',action='store_true');mode.add_argument('--verify-local',action='store_true');mode.add_argument('--finish-cpu',action='store_true');a=ap.parse_args()
    if a.verify_local or a.finish_cpu:
        if a.ssh_host: ap.error('local verification/CPU continuation does not take an SSH host')
        work(local_only=a.verify_local,finish_cpu=a.finish_cpu)
    elif a.ssh_host: (work if a.worker else start)(a.ssh_host)
    else: ap.error('provide the assigned SSH host, --finish-cpu or --verify-local')
