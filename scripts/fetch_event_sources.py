"""Replay the event probe with the registered bytes; default is offline."""
import argparse
import json
import subprocess
from urllib.parse import quote

from fetch_tdx_intake import ROOT, sha

CFG = ROOT / 'configs/event-audit-v1.json'


def materialize(conf, fetch=False):
    raw = ROOT / 'data/raw/event-audit' / conf['snapshot']
    raw.mkdir(parents=True, exist_ok=True)
    for name, (expected, url, *request) in conf['files'].items():
        path = raw / name
        if fetch and not path.exists():
            temp = path.with_suffix(path.suffix + '.part')
            args = ['curl', '--compressed', '-fsSL', '--connect-timeout', '10', '--max-time', '60']
            if request:
                kind, value = request
                args += ['--data', value] if kind == 'POST' else ['-G', '--data-urlencode', 'q=' + value]
            subprocess.run(args + ['-o', str(temp), quote(url, safe=':/?=&%')], check=True)
            if sha(temp) != expected:
                raise ValueError(f'{name}: new bytes or an error page; do not overwrite the original snapshot')
            temp.replace(path)
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f'{name}: missing or different SHA-256')
    return raw


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fetch', action='store_true')
    materialize(json.loads(CFG.read_bytes()), ap.parse_args().fetch)
    print('Pinned event sources verified.')
