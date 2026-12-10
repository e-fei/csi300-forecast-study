"""Collect the two training lanes, issue each completed historical pair, then seal scores."""
import argparse
import json
import subprocess
import tarfile
import time

import torch

from master_matrix_data import EVID, PLAN, STORE
from master_matrix_fit import atom, job_key, utc
from master_matrix_issue import ensemble, history_scores, predict_pair
from master_matrix_sync import pull


def collect(host):
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True); last=-1; moved=time.monotonic(); failures=0; offline=None
    while True:
        try: complete=pull(host); failures=0; offline=None
        except (subprocess.CalledProcessError,ConnectionError,tarfile.ReadError,EOFError) as exc:
            failures+=1
            offline=time.monotonic() if offline is None else offline
            state=EVID/'progress.json'; old=json.loads(state.read_bytes()) if state.exists() else {'run_id':PLAN['run_id'],'expected_models':120}
            old.update(connection='unavailable; remote completion count unknown',last_attempt_utc=utc()); atom(state,old)
            if time.monotonic()-offline>3*3600: raise TimeoutError('private network unavailable for three hours; rerun collection after restoration') from exc
            delay=min(120,15*2**min(failures,3)); print('Read-only transfer unavailable; retry in',delay,'s.',flush=True); time.sleep(delay); continue
        if complete!=last: last=complete; moved=time.monotonic()
        if time.monotonic()-moved>1200: raise RuntimeError('no new fit completion for 20 minutes; inspect private lane logs')
        done=0; ensemble_count=0
        for yr in PLAN['years']:
            fold=str(yr)
            for var in PLAN['variants']:
                count=0
                for s in PLAN['seeds']:
                    if all((STORE/'jobs'/job_key(fold,var,s,t)/'result.json').is_file() for t in PLAN['tasks']):
                        stamp=STORE/fold/'issued'/f'{var}-s{s}.json'
                        if not stamp.exists(): predict_pair(STORE,fold,var,s)
                        count+=1; done+=1
                if count==5:
                    if not (STORE/fold/'issued'/f'{var}-ensemble.json').exists(): ensemble(STORE,fold,var)
                    ensemble_count+=1
        atom(EVID/'progress.json',dict(run_id=PLAN['run_id'],updated_utc=utc(),connection='verified',expected_models=120,completed_models=complete,issued_pairs=done,ensembles=ensemble_count)); print(utc(),complete,'/120 fits;',done,'/60 paired forecasts',flush=True)
        if complete==120 and done==60 and ensemble_count==12: break
        time.sleep(40)
    history_scores()
    for i in range(5):
        pull(host,telemetry=True)
        if len(list(EVID.glob('lane-*.json')))>=4: break
        time.sleep(5)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('ssh_host');collect(a.parse_args().ssh_host)
