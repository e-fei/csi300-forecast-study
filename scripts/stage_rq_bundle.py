"""Download and verify the fixed monthly RQAlpha bundle; extract only named inert data files."""
import argparse
import hashlib
import json
import subprocess
import tarfile
from urllib.parse import quote

from fetch_tdx_intake import ROOT, sha

BASE = ROOT/'data/raw/formal-inputs-v1'
DEST = BASE/'rq-202611'
NAME = 'rqbundle_202611.tar.bz2'
URL = 'https://bundle.assets.ricequant.com/bundles_v4/'+NAME
SIZE = 1051112124
DIGEST = '38f649bf651e1a824c2f1bb8b959233911211dd9d642321bf612272548614c76'
WANT = {'stocks.h5','dividends.h5','suspended_days.h5','split_factor.h5','share_transformation.json','st_stock_days.h5'}


def stage(fetch=False):
    BASE.mkdir(parents=True,exist_ok=True); archive=BASE/NAME; tmp=BASE/(NAME+'.part')
    if not archive.exists():
        if fetch and (not tmp.exists() or tmp.stat().st_size<SIZE):
            subprocess.run(['curl','-fL','--retry','2','-C','-','-o',str(tmp),URL],check=True)
        if tmp.stat().st_size!=SIZE or sha(tmp)!=DIGEST: raise ValueError('incomplete or changed monthly archive')
        tmp.rename(archive)
    if archive.stat().st_size!=SIZE or sha(archive)!=DIGEST: raise ValueError('archive integrity')
    DEST.mkdir(exist_ok=True); lock=DEST/'sources.json'
    if lock.exists():
        saved=json.loads(lock.read_bytes())
        if set(saved)!=WANT or any(sha(DEST/k)!=v for k,v in saved.items()): raise ValueError('extracted file changed')
        return saved
    saved={}
    with tarfile.open(archive,'r|bz2') as src:
        for member in src:
            if member.name not in WANT: continue  # Never unpickle instruments.pk, never extract paths supplied by the archive.
            if not member.isfile() or not 0<member.size<8*1024**3 or member.name in saved: raise ValueError('unsafe/duplicate archive member')
            path=DEST/member.name; temp=path.with_suffix('.part'); digest=hashlib.sha256()
            with src.extractfile(member) as data, temp.open('wb') as out:
                for b in iter(lambda:data.read(1024**2),b''): out.write(b);digest.update(b)
            if temp.stat().st_size!=member.size: raise ValueError('short archive member')
            temp.replace(path); saved[member.name]=digest.hexdigest();print('Verified',member.name,member.size,flush=True)
    if set(saved)!=WANT: raise ValueError('missing expected bundle members')
    lock.write_text(json.dumps(saved,sort_keys=True,indent=2)+'\n'); return saved


def october_inputs(fetch=False):
    cfg=json.loads((ROOT/'configs/formal-issuance-v1.json').read_bytes())
    for name,(fingerprint,url) in cfg['october_notice'].items():
        dest=BASE/name
        if not dest.exists() and fetch:
            temp=dest.with_suffix('.part');subprocess.run(['curl','-fsSL','--max-time','60','-o',str(temp),quote(url,safe=':/?=&')],check=True)
            if sha(temp)!=fingerprint: raise ValueError('changed official notice: '+name)
            temp.rename(dest)
        if sha(dest)!=fingerprint: raise ValueError('official notice fingerprint '+name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fetch',action='store_true');arg=p.parse_args();stage(arg.fetch);october_inputs(arg.fetch)
