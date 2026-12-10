"""Verify saved evidence, redraw the SVG, and deliberately corrupt a temporary ledger."""
import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from fetch_event_sources import CFG
from fetch_tdx_intake import ROOT, sha
from plot_event_audit import draw
from run_tdx_intake import now, write_json
from verify_event_ledger import reconcile


def run(run_id):
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,62}', run_id): raise ValueError('invalid run id')
    out, private = ROOT/'evidence'/run_id, ROOT/'private_runs'/run_id
    qa = out.with_name(run_id+'-qa'); qa.mkdir(exist_ok=False)
    result = {'run_id': qa.name, 'start': now(), 'parent': run_id, 'cpu_or_gpu':'CPU', 'seed':None,
              'command':f'python scripts/qa_event_snapshot.py {run_id}', 'source_sha256':sha(Path(__file__)),
              'python':sys.version.split()[0], 'parent_manifest_sha256':sha(out/'manifest.json')}
    try:
        m = json.loads((out/'manifest.json').read_bytes()); conf = json.loads(CFG.read_bytes())
        for base, key in ((ROOT,'sources'),(out,'public_sha256'),(private,'private_sha256')):
            for name, digest in m[key].items():
                if sha(base/name) != digest: raise ValueError('evidence changed: '+name)
        with TemporaryDirectory() as temp:
            mock = Path(temp)/run_id; mock.mkdir()
            for file in out.glob('*.csv'): shutil.copyfile(file, mock/file.name)
            draw(mock)
            if sha(mock/'event-audit.svg') != sha(out/'event-audit.svg'): raise ValueError('redraw mismatch')
            shutil.copyfile(private/'orders.csv', mock/'orders.csv')
            with (private/'ledger.csv').open(newline='') as f: rows = list(csv.DictReader(f))
            rows[0]['cash_cent'] = str(int(rows[0]['cash_cent'])+1)
            with (mock/'ledger.csv').open('w',newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            try: reconcile(mock, ROOT/'data/raw/event-audit'/conf['snapshot'], conf)
            except ValueError as exc:
                if 'discrepancy' not in str(exc): raise
                result['one_cent_error_detected'] = True
            else: raise ValueError('failed to detect one-cent error')
        result.update(status='success', exit=0, public_files=len(m['public_sha256']), private_files=len(m['private_sha256']),
                      code_files=len(m['sources']), redraw_sha256=sha(out/'event-audit.svg'))
        print('File hashes match; figure redraw identical; injected 1-cent error detected.')
    except Exception as e:
        result.update(status='failed', exit=1, error=repr(e)); raise
    finally:
        result['end'] = now(); write_json(qa/'verification.json',result)


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('run_id'); run(ap.parse_args().run_id)
