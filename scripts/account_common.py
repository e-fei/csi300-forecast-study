"""Immutable manifests for development accounts; no trading-network dependencies."""
import argparse
import contextlib
import difflib
import json
import platform
import re
import sys
import traceback
from pathlib import Path

from fetch_tdx_intake import ROOT, sha
from run_tdx_intake import now, write_json

CFG = ROOT / 'configs/development-account-v1.json'
AC = json.loads(CFG.read_bytes())
RAW = ROOT / 'data/raw' / AC['snapshot']
SIGNALS = ROOT / 'private_runs' / AC['parent']


@contextlib.contextmanager
def recorded(rid, sources, purpose):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,72}', rid): raise ValueError('invalid run ID')
    out, private = ROOT/'evidence'/rid, ROOT/'private_runs'/rid
    if out.exists() or private.exists(): raise FileExistsError('choose a fresh run ID')
    out.mkdir(); private.mkdir()
    paths = [CFG, Path(__file__), *[ROOT/p for p in sources]]
    patch = ''.join(l for p in dict.fromkeys(paths) for l in difflib.unified_diff([], p.read_text().splitlines(True),fromfile='/dev/null',tofile='b/'+str(p.relative_to(ROOT))))
    (private/'source.patch').write_text(patch)
    m = dict(run_id=rid,start=now(),status='running',scope=purpose,device='CPU',seed=None,years=AC['years'],
             command=' '.join(['.venv/bin/python',*sys.argv]),python=platform.python_version(),machine=platform.machine(),
             source_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},source_patch=sha(private/'source.patch'),
             parent_signals=sha(ROOT/'evidence'/AC['parent']/'manifest.json'))
    write_json(out/'manifest.json',m)
    with (out/'run.log').open('w') as f:
        def log(s): print(now(),s,file=f,flush=True); print(s,flush=True)
        try:
            yield out,private,m,log
            m.update(status='success',exit=0)
        except BaseException as exc:
            log(traceback.format_exc()); m.update(status='failed',exit=1,error=repr(exc)); raise
        finally:
            f.flush(); m.update(end=now(),public_files={p.name:sha(p) for p in out.iterdir() if p.name!='manifest.json'},
                                private_files={p.name:sha(p) for p in private.iterdir() if p.is_file()})
            write_json(out/'manifest.json',m)
