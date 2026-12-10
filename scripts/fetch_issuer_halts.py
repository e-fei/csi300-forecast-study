"""Pin the two issuer disclosures used to reconcile a missing historical close."""
import argparse
import json
import subprocess

from account_common import RAW, ROOT, recorded, sha, write_json

CONFIG='configs/development-issuer-halts-v1.json'


def resolve(market,rows):
    halts=set()
    for row in rows:
        s=row['symbol'];cal=market.calendar;i=cal.index(row['start']);j=cal.index(row['last'])
        if i<1 or i>j or cal[j+1]!=row['resume']: raise ValueError('notice dates vs calendar')
        for d in (cal[i-1],cal[j+1]):
            if d not in market.bars[s] or not market.bands.get((s,d),(0,))[0]: raise ValueError('missing independent boundary quote')
        for d in cal[i:j+1]:
            if d in market.bars[s] or market.bands.get((s,d),(0,))[0]: raise ValueError('unexpected trade during issuer suspension')
            halts.add((s,d))
    return halts


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fetch',action='store_true');p.add_argument('--run-id',required=True);args=p.parse_args()
    with recorded(args.run_id,[CONFIG,'scripts/fetch_issuer_halts.py'],'Authenticate issuer suspension and resumption notices for after-close valuation only') as (out,local,m,log):
        cfg=json.loads((ROOT/CONFIG).read_bytes());folder=RAW/'market-notices';folder.mkdir(parents=True,exist_ok=True)
        for notice,desc in cfg['notices'].items():
            f=folder/desc['file']
            if not f.exists() and args.fetch:
                tmp=f.with_suffix('.part');subprocess.run(['curl','-fLsS','--compressed','--retry','1','--max-time','40','-o',str(tmp),desc['url']],check=True)
                if sha(tmp)!=desc['sha256']:raise ValueError('changed remote disclosure')
                tmp.replace(f)
            if not f.read_bytes().startswith(b'%PDF') or sha(f)!=desc['sha256']: raise ValueError('issuer evidence unavailable: '+notice)
        write_json(out/'verified.json',cfg);log(f'{len(cfg["notices"])} issuer PDFs and exact hashes verified.')
