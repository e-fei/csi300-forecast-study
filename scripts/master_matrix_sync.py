"""Read only completed, expected jobs from the authorized private deployment; never transfer raw inputs."""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile

from master_matrix_data import EVID, PLAN, STORE
from master_matrix_fit import digest, job_key
from master_cutoff_data import EFINAL, FINAL

SSH=['ssh','-o','BatchMode=yes','-o','PreferredAuthentications=publickey','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3']


def remote(host,cmd):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*',host): raise ValueError('invalid configured SSH alias')
    return [*SSH,host,cmd]


def pull(host,final=False,telemetry=False):
    rid=PLAN['final_id'] if final else PLAN['run_id']; root=FINAL if final else STORE; e=EFINAL if final else EVID
    base='cd "$HOME/master-coursework/'+PLAN['run_id']+'/private_runs/'+rid+'" && '
    keys={job_key(f,v,s,t) for f in (['cutoff'] if final else map(str,PLAN['years'])) for v in (['full'] if final else PLAN['variants']) for s in PLAN['seeds'] for t in PLAN['tasks']}
    names=subprocess.check_output(remote(host,base+"find jobs -mindepth 2 -maxdepth 2 -name result.json -type f"),text=True).splitlines()
    found=set(names); assert found<={f'jobs/{k}/result.json' for k in keys}; files=[]
    for n in sorted(found):
        if not (root/n).exists(): files += [n.replace('/result.json','/best.pt'),n]
    dest=root
    if telemetry:
        names=subprocess.check_output(remote(host,base+"find . -maxdepth 1 -type f -name 'lane-*.json' -printf '%f\\n'"),text=True).splitlines(); files=[]; dest=e; e.mkdir(parents=True,exist_ok=True)
        for p in names:
            if not re.fullmatch(r'lane-(price|ranking)-[0-9TZ]+\.json',p): raise ValueError('unexpected lane file')
            files += [p,p.replace('lane-','gpu-').replace('.json','.csv')]
    if files:
        # Listed filenames come from an explicit allowlist; never call tarfile.extractall on remote bytes.
        cap=16*2**20; want=set(files); received=set(); cmd=base+'tar -cf - -- '+shlex.join(files)
        with subprocess.Popen(remote(host,cmd),stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout,mode='r|') as tf:
                for a in tf:
                    if not a.isfile() or a.name not in want or a.name in received or not 0<a.size<=cap: raise ValueError('unexpected transferred member')
                    receive=dest/a.name; receive.parent.mkdir(parents=True,exist_ok=True); temp=receive.with_suffix(receive.suffix+'.partial')
                    with temp.open('wb') as f: shutil.copyfileobj(tf.extractfile(a),f)
                    if temp.stat().st_size!=a.size: raise ValueError('incomplete SSH transfer')
                    if receive.exists() and digest(receive)!=digest(temp): raise ValueError('changed sealed file')
                    temp.replace(receive); received.add(a.name)
            if proc.wait()!=0 or received!=want: raise RuntimeError('incomplete training artifact batch')
        if telemetry:
            for n in names:
                m=json.loads((dest/n).read_bytes()); assert m.get('status')=='success' and digest(dest/m['telemetry'])==m['telemetry_sha256']
    return len(found)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('host');p.add_argument('--final',action='store_true'); p.add_argument('--telemetry',action='store_true');a=p.parse_args();print('completed weights:',pull(a.host,a.final,a.telemetry))
