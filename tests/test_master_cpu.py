import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_master_batch as batch
from master_cutoff_cpu import CPU_SOURCES, load_schedule
from master_matrix_figures import cpu_observation
from master_matrix_fit import PLAN, PLAN_FILE, ROOT, SOURCES, atom, digest, job_key
from master_matrix_issue import checked_result


class CutoffCPUContract(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root=Path(temp.name); self.hist=self.root/'history'; self.hist.mkdir()
        (self.hist/'history-scores.csv').write_bytes(b'synthetic score seal')
        self.seal=dict(status='success',weights_checked=120,scored_rows=72,forecasts={str(i):str(i) for i in range(72)},
                       plan_sha256=digest(PLAN_FILE),history_scores_sha256=digest(self.hist/'history-scores.csv'))
        atom(self.hist/'historical-seal.json',self.seal)
        self.budget=dict(plan_sha256=digest(PLAN_FILE),history_seal_sha256=digest(self.hist/'historical-seal.json'),
                         epochs={t:{str(s):2 for s in PLAN['seeds']} for t in PLAN['tasks']},
                         source_epochs={t:{str(s):[3,1,2] for s in PLAN['seeds']} for t in PLAN['tasks']})
        atom(self.root/'fixed-epochs.json',self.budget)

    def test_only_historical_median_or_intact_seal_allowed(self):
        self.assertEqual(load_schedule(self.root,self.hist),self.budget['epochs'])
        self.budget['epochs']['ranking']['0']=1; atom(self.root/'fixed-epochs.json',self.budget)
        with self.assertRaisesRegex(ValueError,'epoch selection'): load_schedule(self.root,self.hist)
        (self.hist/'history-scores.csv').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'seal'): load_schedule(self.root,self.hist)

    def receipt(self):
        k=job_key('cutoff','full',0,'price'); folder=self.root/'jobs'/k; folder.mkdir(parents=True)
        d=self.root/'cutoff'; d.mkdir(); (folder/'best.pt').write_bytes(b'fixture only')
        atom(d/'fit-meta.json',dict(fit_sha256='fixture',counts=[dict(split='fit',task='price',rows=6,dates=2)]))
        m=dict(status='success',job=k,task='price',variant='full',seed=0,fold='cutoff',weights_sha256=digest(folder/'best.pt'),
               pack_sha256='fixture',code_sha256={str(p.relative_to(ROOT)):digest(p) for p in CPU_SOURCES},backend='cpu',
               device='Mac CPU (arm64)',fixed_epochs=2,best_epoch=2,schedule_sha256=digest(self.root/'fixed-epochs.json'),
               fit_rows=6,fit_dates=2,threads=4,process_peak_rss_mib=113.,torch='fixture',numpy='fixture',os_version='fixture',
               start_utc='2026-11-29T01:00:00+00:00',end_utc='2026-11-29T01:00:16+00:00',
               curve=[dict(epoch=i,train_mse=1./i,validation_mse=None,train_s=7.,process_cpu_s=15.,
                           end_utc=f'2026-11-29T01:00:{i*8:02d}+00:00') for i in [1,2]])
        atom(folder/'result.json',m); return folder,m

    def test_requires_the_actual_cpu_entrypoint_and_the_frozen_epoch_schedule(self):
        folder,m=self.receipt(); read=lambda: checked_result(self.root,'cutoff','full',0,'price')
        self.assertEqual(read()[1]['fixed_epochs'],2)
        m['code_sha256']={str(p.relative_to(ROOT)):digest(p) for p in SOURCES}; atom(folder/'result.json',m)
        with self.assertRaisesRegex(ValueError,'source'): read()
        m['schedule_sha256']='changed'; atom(folder/'result.json',m)
        with self.assertRaisesRegex(ValueError,'schedule'): read()

    def test_no_formal_validation_curve_while_refitting(self):
        folder,m=self.receipt(); m['curve'][0]['validation_mse']=0.; atom(folder/'result.json',m)
        with self.assertRaisesRegex(ValueError,'curve'): checked_result(self.root,'cutoff','full',0,'price')

    def test_times_are_cpu_observations_not_gpu_utilization(self):
        _,m=self.receipt(); obs=cpu_observation(m); self.assertEqual(obs['process_cpu_s'],30.); self.assertEqual(obs['train_wall_s'],14.)
        m['curve'][0]['end_utc']='2026-11-29T01:00:02+00:00'
        with self.assertRaisesRegex(ValueError,'timings'): cpu_observation(m)
        m['backend']='cuda'
        with self.assertRaisesRegex(ValueError,'CPU fit'): cpu_observation(m)

    def test_finisher_never_invents_a_worker_or_double_counts_last_epoch(self):
        with patch.object(batch,'FINAL',self.root), patch.object(batch,'EFINAL',self.hist):
            with self.assertRaisesRegex(RuntimeError,'not running'): batch.wait_for_cpu()
            for task in PLAN['tasks']:
                for s in PLAN['seeds']:
                    f=self.root/'jobs'/job_key('cutoff','full',s,task); f.mkdir(parents=True); atom(f/'result.json',{})
                atom(self.hist/f'cpu-{task}.json',dict(seed=4,epoch=2))
            batch.wait_for_cpu(); p=json.loads((self.hist/'progress.json').read_bytes())
            self.assertEqual((p['complete'],p['epochs'],p['total_epochs']),(10,20,20))
