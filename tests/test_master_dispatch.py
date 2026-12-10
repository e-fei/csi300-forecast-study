import os
import subprocess
import tempfile
import unittest
from pathlib import Path


WAITER=Path(__file__).resolve().parents[1]/'scripts/queue_master_cutoff.sh'


class IdleDispatchTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.jobs=self.root/'private_runs/master-cutoff-20261129-a/jobs';self.jobs.mkdir(parents=True)
        self.bin=self.root/'bin';self.bin.mkdir();self.scripts=self.root/'scripts';self.scripts.mkdir()
        def shell(p,body): p.write_text('#!/bin/sh\n'+body+'\n');p.chmod(0o700)
        shell(self.bin/'stat','printf "700\\n"');shell(self.bin/'flock','exit 0')
        shell(self.bin/'sleep','exit 79')  # Break the first idle wait without a real delay.
        shell(self.bin/'nvidia-smi','case "$*" in *memory.used*) echo "$MEM";; *utilization.gpu*) echo "$UTIL";; *compute-apps*) printf %s "$APPS";; *) exit 1;; esac')
        shell(self.scripts/'launch_master_lane.sh','test "$1" = 0 && test "$2" = final || exit 1\ntouch launched\nfor i in 0 1 2 3 4; do d=private_runs/master-cutoff-20261129-a/jobs/cutoff-full-s$i-price; mkdir -p "$d"; touch "$d/result.json"; done')

    def call(self,mem='0',util='0',apps=''):
        return subprocess.run(['sh',str(WAITER),'0'],cwd=self.root,text=True,capture_output=True,env=dict(os.environ,PATH=str(self.bin)+':'+os.environ['PATH'],MEM=mem,UTIL=util,APPS=apps))

    def test_does_not_launch_with_memory_utilization_or_an_existing_compute_process(self):
        for kwargs in ({'mem':'731'},{'util':'17'},{'apps':'5'}):
            with self.subTest(kwargs=kwargs):
                p=self.call(**kwargs); self.assertEqual(p.returncode,79);self.assertFalse((self.root/'launched').exists())

    def test_idle_waiter_finishes_once_and_keeps_completed_results(self):
        self.assertEqual(self.call().returncode,0); self.assertTrue((self.root/'launched').is_file()); (self.root/'launched').unlink()
        self.assertEqual(self.call(mem='731').returncode,0); self.assertFalse((self.root/'launched').exists()); self.assertEqual(len(list(self.jobs.glob('*/result.json'))),5)
