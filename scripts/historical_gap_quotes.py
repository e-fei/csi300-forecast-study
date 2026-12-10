"""Local, unadjusted Eastmoney quotes for the nine previously unverified development names."""
import argparse
from decimal import Decimal, InvalidOperation
import json
import subprocess
from urllib.parse import urlencode

from account_common import ROOT, sha

URL = 'https://push2his.eastmoney.com/api/qt/stock/kline/get'
START, END = '2017-11-01', '2024-12-31'
NAMES = ('sh600068','sh600074','sh600297','sh600837','sz000413','sz000671','sz000961','sz002411','sz002450')
SNAP = ROOT/'data/raw/history-repair-v1/eastmoney-unadjusted.json'
FIELDS = 'f51,f52,f53,f59,f60'  # session, open, close, published change %, published change in yuan


def query(symbol):
    return URL+'?'+urlencode(dict(secid=f'{int(symbol[:2]=="sh")}.{symbol[2:]}',klt=101,fqt=0,
        beg=START.replace('-',''),end=END.replace('-',''),lmt=10000,fields1='f1,f2,f3,f4',fields2=FIELDS))


def prices(row):
    _, opening, close, pct, change = row.split(',')
    def cents(text):
        v=Decimal(text)*100
        if not v.is_finite() or v!=v.to_integral_value(): raise ValueError('not a price in cents')
        return int(v)
    op,cl=cents(opening),cents(close)
    if min(op,cl)<=0: raise ValueError('nonpositive unadjusted quote')
    # This is the vendor's change from its ex-rights reference, not yesterday's raw close.
    # Fail closed when the two separately published change fields disagree or are absent.
    ref=None
    try:
        ch=cents(change); p=Decimal(pct); r=cl-ch
        if r>0 and p.is_finite() and abs(Decimal(100*ch)/r-p)<=Decimal('.02'): ref=r
    except (InvalidOperation, ValueError): pass
    return op,cl,ref


def validate(symbol, rows):
    if not rows: raise ValueError(f'empty quote history: {symbol}')
    dates=[r.split(',',1)[0] for r in rows]
    if dates!=sorted(set(dates)) or dates[0]<START or dates[-1]>END: raise ValueError('out-of-range or duplicate quotes: '+symbol)
    for r in rows: prices(r)


def fetch():
    source={}
    for s in NAMES:
        raw=subprocess.check_output(['curl','-fsSL','--compressed','--connect-timeout','8','--max-time','40','--retry','1',query(s)])
        doc=json.loads(raw); stock=doc.get('data') or {}
        if doc.get('rc')!=0 or (stock.get('code'),stock.get('market'),stock.get('decimal'))!=(s[2:],int(s[:2]=='sh'),2):
            raise ValueError('wrong returned instrument: '+s)
        rows=stock['klines'];validate(s,rows);source[s]=rows
    return source


def snapshot(download=False):
    if download and not SNAP.exists():
        rows=fetch();SNAP.parent.mkdir(parents=True,exist_ok=True)
        stage=SNAP.with_suffix('.part');stage.write_text(json.dumps(rows,sort_keys=True,separators=(',',':'))+'\n');stage.replace(SNAP)
    rows=json.loads(SNAP.read_bytes())
    if set(rows)!=set(NAMES): raise ValueError('unexpected supplement universe')
    for s,ls in rows.items(): validate(s,ls)
    return rows


def disclosures(config,download=False):
    for name,src in config['issuer_disclosures'].items():
        path=SNAP.parent/name
        if download and not path.exists():
            stage=path.with_suffix('.part');subprocess.run(['curl','-fsSL','--max-time','40','--retry','1','-o',str(stage),src['url']],check=True)
            if sha(stage)!=src['sha256']: raise ValueError('changed issuer notice: '+name)
            stage.replace(path)
        if sha(path)!=src['sha256'] or not path.read_bytes().startswith(b'%PDF'): raise ValueError('bad issuer notice: '+name)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--fetch',action='store_true');a=ap.parse_args()
    cfg=json.loads((ROOT/'configs/history-repair-v1.json').read_bytes());rows=snapshot(a.fetch)
    if sha(SNAP)!=cfg['quote_sha256']: raise ValueError('quote vintage changed: do not reuse old results')
    disclosures(cfg,a.fetch);print(sha(SNAP));print({s:len(v) for s,v in rows.items()})
