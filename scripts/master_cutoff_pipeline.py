"""Wait for the historical seal, transfer only the frozen epoch counts, refit, issue, reconcile."""
import argparse
import json
import subprocess
import time
from pathlib import Path

from master_cutoff_data import EFINAL, FINAL
from master_formal_results import formal_issue, formal_score
from master_matrix_data import EVID, PLAN, PLAN_FILE
from master_matrix_fit import atom, digest, utc
from master_matrix_sync import pull, remote


def launch(host):
    if any(EFINAL.glob('cpu-*.json')): raise RuntimeError('cutoff assigned to Mac CPU; do not requeue it on a GPU')
    seal=EVID/'historical-seal.json'; path=FINAL/'fixed-epochs.json'; end=time.monotonic()+4*3600
    while not (seal.exists() and path.exists()):
        if time.monotonic()>end: raise TimeoutError('historical scores not yet sealed; no final training dispatched')
        time.sleep(20)
    s=json.loads(seal.read_bytes()); b=json.loads(path.read_bytes()); assert s['weights_checked']==120 and len(s['forecasts'])==72 and s['status']=='success' and s['plan_sha256']==b['plan_sha256']==digest(PLAN_FILE) and b['history_seal_sha256']==digest(seal)
    base='cd "$HOME/master-coursework/'+PLAN['run_id']+'"'; dest='private_runs/'+PLAN['final_id']
    # Fixed commands, no user-controlled paths or remote code in the uploaded budget.
    helper=Path(__file__).with_name('queue_master_cutoff.sh'); h=digest(helper)
    install=f'''set -eu
umask 077
{base}
test "$(stat -c %a .)" = 700
p=scripts/queue_master_cutoff.sh
if test -e "$p"; then test "$(sha256sum "$p" | cut -d' ' -f1)" = {h}; else cat > "$p.tmp"; test "$(sha256sum "$p.tmp" | cut -d' ' -f1)" = {h}; mv "$p.tmp" "$p"; fi'''
    subprocess.run(remote(host,install),input=helper.read_bytes(),check=True)
    cmd=f'''set -eu
umask 077
{base}
test "$(stat -c %a .)" = 700
f={dest}/fixed-epochs.json
cat > "$f.tmp"
test "$(sha256sum "$f.tmp" | cut -d' ' -f1)" = {digest(path)}
if test -f "$f"; then cmp "$f.tmp" "$f"; else mv "$f.tmp" "$f"; fi
export MASTER_PYTHON=/data/envs/FastVideo-fresh/bin/python
mkdir -p {dest}/jobs
for card in 0 1; do
  nohup sh scripts/queue_master_cutoff.sh "$card" >> "{dest}/final-$card.log" 2>&1 </dev/null &
done'''
    subprocess.run(remote(host,cmd),input=path.read_bytes(),check=True); print('Submitted idle-checked queues for ten fixed refits. Submission is not proof of training.',flush=True)
    t=time.monotonic(); last=-1; failures=0
    while True:
        try: complete=pull(host,final=True); failures=0
        except subprocess.CalledProcessError:
            failures+=1
            if failures>8: raise
            time.sleep(15);continue
        if complete!=last: last=complete; t=time.monotonic()
        if time.monotonic()-t>32*60: raise TimeoutError('no final checkpoints for 32 min; inspect queue state; do not take occupied devices')
        atom(EFINAL/'progress.json',dict(updated_utc=utc(),expected=10,complete=complete)); print(utc(),complete,'/10 cutoff refits',flush=True)
        if complete==10: break
        time.sleep(30)
    formal_issue(); formal_score()
    for i in range(5):
        pull(host,final=True,telemetry=True)
        if len(list(EFINAL.glob('lane-*.json')))==2: break
        time.sleep(5)
    print('Final five-model scorecard and two independently reconciled accounts ready.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('ssh_host'); launch(p.parse_args().ssh_host)
